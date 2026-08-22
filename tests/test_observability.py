import io
import json
import threading

import pytest

from ebs_agentic_harness import (
    Agent,
    ConsoleStreamObserver,
    JSONLinesTelemetryObserver,
    Message,
    Orchestrator,
    Provider,
    RecordingObserver,
    ToolAgent,
    ToolCall,
    ToolSpec,
    Workflow,
    WorkflowError,
    WorkflowObserver,
    emit_progress,
    emit_token,
)
from ebs_agentic_harness.observability import ObserverGroup


class UppercaseAgent(Agent):
    def run(self, task):
        return str(task).upper()


class FailingAgent(Agent):
    def run(self, task):
        raise RuntimeError("boom")


class StreamingAgent(Agent):
    """An agent that reports tokens as it produces them."""

    def run(self, task):
        for token in str(task):
            emit_token(token)
        return str(task)


class ScriptedProvider(Provider):
    def __init__(self, replies):
        super().__init__(model="scripted")
        self.replies = list(replies)

    def complete(self, messages, *, system=None, tools=None):
        return self.replies.pop(0)


def linear_workflow():
    return (
        Workflow(name="demo")
        .add(UppercaseAgent(name="a"))
        .add(UppercaseAgent(name="b"), depends_on="a")
    )


def test_observer_sees_the_whole_lifecycle_in_order():
    observer = RecordingObserver()

    result = Orchestrator(observers=[observer]).run(linear_workflow(), initial_input="hola")

    assert observer.names == [
        "workflow_start",
        "wave_start",
        "node_start",
        "node_finish",
        "wave_start",
        "node_start",
        "node_finish",
        "workflow_finish",
    ]
    assert observer.of("workflow_start")[0] == {"workflow": "demo", "input": "hola"}
    assert [w["wave"] for w in observer.of("wave_start")] == [0, 1]
    assert [w["nodes"] for w in observer.of("wave_start")] == [["a"], ["b"]]
    assert observer.of("node_start")[1]["input"] == "HOLA"
    assert observer.of("workflow_finish")[0]["result"] is result


def test_a_skipped_node_still_emits_a_start_and_a_finish():
    workflow = (
        Workflow()
        .add(UppercaseAgent(name="a"))
        .add(UppercaseAgent(name="b"), depends_on="a", condition=lambda outputs, initial: False)
    )
    observer = RecordingObserver()

    Orchestrator(observers=[observer]).run(workflow, initial_input="hola")

    starts = {s["node"]: s["input"] for s in observer.of("node_start")}
    finishes = {f["node"]: f["result"] for f in observer.of("node_finish")}
    assert starts["b"] is None
    assert finishes["b"].skipped is True
    assert finishes["b"].reason == "condition"


def test_workflow_finish_is_emitted_even_when_a_node_blows_up():
    workflow = Workflow().add(FailingAgent(name="a"))
    observer = RecordingObserver()

    with pytest.raises(WorkflowError):
        Orchestrator(observers=[observer]).run(workflow, initial_input="hola")

    assert observer.names[-1] == "workflow_finish"
    assert "a" in observer.of("workflow_finish")[0]["result"].failures
    assert observer.of("node_finish")[0]["result"].reason == "error"


def test_a_broken_observer_never_breaks_the_graph():
    class BrokenObserver(WorkflowObserver):
        def on_node_start(self, node_name, input_value):
            raise ValueError("observador roto")

    group = ObserverGroup([BrokenObserver(), RecordingObserver()])

    result = Orchestrator(observers=group).run(linear_workflow(), initial_input="hola")

    assert result.outputs["b"] == "HOLA"
    assert [event for event, _ in group.errors] == ["on_node_start", "on_node_start"]


def test_observer_errors_are_capped_so_a_broken_observer_cannot_grow_forever():
    class AlwaysBroken(WorkflowObserver):
        def on_node_start(self, node_name, input_value):
            raise ValueError("roto")

    group = ObserverGroup([AlwaysBroken()])
    group.max_errors = 2

    for _ in range(10):
        group.emit("on_node_start", "n", None)

    assert len(group.errors) == 2


def test_tool_calls_are_reported_with_the_node_that_made_them():
    provider = ScriptedProvider(
        [
            Message(role="assistant", tool_calls=(ToolCall(id="1", name="add", arguments={"a": 1}),)),
            Message(role="assistant", content="listo"),
        ]
    )
    agent = ToolAgent(
        provider,
        tools={"add": lambda a: a + 1},
        specs=[ToolSpec(name="add", description="suma", input_schema={"type": "object"})],
        name="calc",
    )
    observer = RecordingObserver()

    Orchestrator(observers=[observer]).run(Workflow().add(agent), initial_input="1+1")

    assert observer.of("tool_call") == [{"node": "calc", "tool": "add", "arguments": {"a": 1}}]


def test_tokens_are_reported_from_inside_the_node_that_emits_them():
    observer = RecordingObserver()

    Orchestrator(observers=[observer]).run(
        Workflow().add(StreamingAgent(name="stream")), initial_input="hey"
    )

    assert [t["token"] for t in observer.of("token")] == ["h", "e", "y"]
    assert {t["node"] for t in observer.of("token")} == {"stream"}


def test_emitting_outside_a_running_node_is_a_no_op():
    emit_token("suelto")  # no orchestrator, no observers, no crash


def test_events_from_a_concurrent_wave_are_all_recorded():
    workflow = Workflow()
    for index in range(8):
        workflow.add(UppercaseAgent(name=f"n{index}"))
    observer = RecordingObserver()

    Orchestrator(max_workers=8, observers=[observer]).run(workflow, initial_input="hola")

    assert len(observer.of("node_start")) == 8
    assert len(observer.of("node_finish")) == 8
    assert len(observer.of("wave_start")) == 1


def test_observer_hooks_fire_from_the_worker_thread_running_the_node():
    seen_threads = {}

    class ThreadObserver(WorkflowObserver):
        def on_node_start(self, node_name, input_value):
            seen_threads[node_name] = threading.current_thread().name

    class ThreadNamingAgent(Agent):
        def run(self, task):
            return threading.current_thread().name

    workflow = Workflow().add(ThreadNamingAgent(name="worker"))

    result = Orchestrator(observers=[ThreadObserver()]).run(workflow)

    assert seen_threads["worker"] == result.outputs["worker"]


def test_jsonl_observer_writes_one_parseable_record_per_event(tmp_path):
    log = tmp_path / "logs" / "run.jsonl"
    observer = JSONLinesTelemetryObserver(log, clock=lambda: 1234.5)

    Orchestrator(observers=[observer]).run(linear_workflow(), initial_input="hola")

    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [r["event"] for r in records] == [
        "workflow_start",
        "wave_start",
        "node_start",
        "node_finish",
        "wave_start",
        "node_start",
        "node_finish",
        "workflow_finish",
    ]
    assert all(r["ts"] == 1234.5 for r in records)
    assert records[-1] == {
        "ts": 1234.5,
        "event": "workflow_finish",
        "ok": ["a", "b"],
        "skipped": [],
        "failed": [],
        "usage": None,  # plain agents: no model call, nothing to bill
    }


def test_jsonl_observer_stringifies_what_json_cannot_represent(tmp_path):
    class ObjectAgent(Agent):
        def run(self, task):
            return object()

    log = tmp_path / "run.jsonl"

    Orchestrator(observers=[JSONLinesTelemetryObserver(log)]).run(
        Workflow().add(ObjectAgent(name="obj"))
    )

    records = (json.loads(line) for line in log.read_text(encoding="utf-8").splitlines())
    finish = next(r for r in records if r["event"] == "node_finish")
    assert finish["status"] == "ok"
    assert "object object" in finish["output"]


def test_console_observer_renders_ascii_progress():
    stream = io.StringIO()

    Orchestrator(observers=[ConsoleStreamObserver(stream)]).run(
        linear_workflow(), initial_input="hola"
    )

    output = stream.getvalue()
    assert output.isascii()
    assert "> workflow demo" in output
    assert "-- wave 0: a" in output
    assert "[ok  ] b" in output
    assert "< done: 2 ok, 0 skipped, 0 failed" in output


def test_console_observer_closes_a_token_stream_before_the_next_line():
    stream = io.StringIO()

    Orchestrator(observers=[ConsoleStreamObserver(stream)]).run(
        Workflow().add(StreamingAgent(name="stream")), initial_input="hey"
    )

    lines = stream.getvalue().splitlines()
    assert "hey" in lines
    assert any(line.startswith("   [ok  ] stream") for line in lines)


def test_workflows_run_exactly_as_before_when_no_observer_is_configured():
    result = Orchestrator().run(linear_workflow(), initial_input="hola")

    assert result.outputs == {"a": "HOLA", "b": "HOLA"}


def test_progress_from_inside_a_node_is_reported_with_the_node_name():
    class IterativeAgent(Agent):
        def run(self, task):
            for index in range(3):
                emit_progress("iteration", {"n": index})
            return task

    observer = RecordingObserver()

    Orchestrator(observers=[observer]).run(
        Workflow().add(IterativeAgent(name="loop")), initial_input="x"
    )

    assert observer.of("progress") == [
        {"node": "loop", "kind": "iteration", "detail": {"n": 0}},
        {"node": "loop", "kind": "iteration", "detail": {"n": 1}},
        {"node": "loop", "kind": "iteration", "detail": {"n": 2}},
    ]


def test_progress_without_detail_and_outside_a_node_are_both_harmless():
    emit_progress("suelto")  # no orchestrator, no crash

    class BareAgent(Agent):
        def run(self, task):
            emit_progress("tick")
            return task

    observer = RecordingObserver()

    Orchestrator(observers=[observer]).run(Workflow().add(BareAgent(name="bare")))

    assert observer.of("progress") == [{"node": "bare", "kind": "tick", "detail": {}}]


def test_console_and_jsonl_observers_render_progress(tmp_path):
    class IterativeAgent(Agent):
        def run(self, task):
            emit_progress("healing_attempt", {"attempt": 1, "passed": False})
            return task

    stream = io.StringIO()
    log = tmp_path / "run.jsonl"

    Orchestrator(observers=[ConsoleStreamObserver(stream), JSONLinesTelemetryObserver(log)]).run(
        Workflow().add(IterativeAgent(name="sanador")), initial_input="x"
    )

    assert "   [step] sanador healing_attempt: attempt=1, passed=False" in stream.getvalue()
    records = (json.loads(line) for line in log.read_text(encoding="utf-8").splitlines())
    progress = next(r for r in records if r["event"] == "progress")
    assert progress["kind"] == "healing_attempt"
    assert progress["detail"] == {"attempt": 1, "passed": False}
