"""Token accounting and stop-reason handling.

Modelled on what the frameworks that do this well converged on: usage attached
to each reply (LangChain), aggregated per run with a per-call breakdown (OpenAI
Agents SDK, CrewAI), and Anthropic's rule that a truncated tool call must never
be executed.
"""

import json

import pytest

from ebs_agentic_harness import (
    Agent,
    JSONLinesTelemetryObserver,
    Message,
    ModelAgent,
    Orchestrator,
    Provider,
    RecordingObserver,
    ToolAgent,
    ToolCall,
    ToolSpec,
    TruncatedToolCallError,
    Usage,
    Workflow,
    emit_usage,
)


class ScriptedProvider(Provider):
    """Returns canned replies and bills for each one, like a real adapter does."""

    def __init__(self, replies):
        super().__init__(model="scripted")
        self.replies = list(replies)
        self.calls = 0

    def complete(self, messages, *, system=None, tools=None):
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        if reply.usage is not None:
            emit_usage(reply.usage)
        return reply


def reply(content="ok", *, input_tokens=10, output_tokens=5, stop_reason="end_turn", tool_calls=()):
    return Message(
        role="assistant",
        content=content,
        tool_calls=tool_calls,
        stop_reason=stop_reason,
        usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
    )


def test_usage_adds_up_and_counts_the_calls():
    total = Usage(input_tokens=10, output_tokens=5) + Usage(input_tokens=3, output_tokens=2)

    assert total == Usage(input_tokens=13, output_tokens=7, requests=2)
    assert total.total_tokens == 20


def test_sum_of_usages_starts_from_zero():
    assert sum([Usage(input_tokens=1, output_tokens=1)], 0) == Usage(
        input_tokens=1, output_tokens=1, requests=1
    )


def test_emit_usage_outside_a_running_node_is_a_no_op():
    emit_usage(Usage(input_tokens=1, output_tokens=1))  # must not raise


def test_a_node_reports_what_its_model_call_cost():
    agent = ModelAgent(ScriptedProvider([reply(input_tokens=100, output_tokens=20)]), name="uno")

    result = Orchestrator().run(Workflow().add(agent), initial_input="hola")

    assert result.usage == Usage(input_tokens=100, output_tokens=20, requests=1)
    assert result.usage_by_node == {"uno": Usage(input_tokens=100, output_tokens=20, requests=1)}


def test_a_looping_node_is_billed_for_every_call_not_just_the_last():
    provider = ScriptedProvider(
        [
            reply(
                "",
                tool_calls=(ToolCall(id="c1", name="sumar", arguments={"a": 1, "b": 2}),),
                stop_reason="tool_use",
            ),
            reply("son 3"),
        ]
    )
    agent = ToolAgent(
        provider,
        tools={"sumar": lambda a, b: a + b},
        specs=[ToolSpec(name="sumar", description="suma", input_schema={"type": "object"})],
        name="calculadora",
    )

    result = Orchestrator().run(Workflow().add(agent), initial_input="1+2")

    assert provider.calls == 2
    assert result.usage == Usage(input_tokens=20, output_tokens=10, requests=2)


def test_a_workflow_totals_every_node():
    primero = ModelAgent(ScriptedProvider([reply(input_tokens=10, output_tokens=1)]), name="a")
    segundo = ModelAgent(ScriptedProvider([reply(input_tokens=30, output_tokens=4)]), name="b")

    result = Orchestrator().run(
        Workflow().add(primero).add(segundo, depends_on="a"), initial_input="hola"
    )

    assert result.usage == Usage(input_tokens=40, output_tokens=5, requests=2)
    assert sorted(result.usage_by_node) == ["a", "b"]


def test_a_failing_node_still_reports_the_tokens_it_burned():
    class ExplodingAgent(Agent):
        def __init__(self):
            super().__init__(name="explota")

        def run(self, task):
            emit_usage(Usage(input_tokens=500, output_tokens=200))
            raise RuntimeError("boom")

    result = Orchestrator(on_error="skip").run(Workflow().add(ExplodingAgent()))

    assert "explota" in result.failures
    assert result.usage == Usage(input_tokens=500, output_tokens=200, requests=1)


def test_a_workflow_without_model_calls_reports_no_usage():
    class PlainAgent(Agent):
        def run(self, task):
            return "sin modelo"

    result = Orchestrator().run(Workflow().add(PlainAgent()))

    assert result.usage is None
    assert result.usage_by_node == {}


def test_observers_are_told_about_each_call_and_the_node_total():
    observer = RecordingObserver()
    agent = ModelAgent(ScriptedProvider([reply(input_tokens=7, output_tokens=3)]), name="uno")

    result = Orchestrator(observers=[observer]).run(Workflow().add(agent), initial_input="hola")

    assert observer.of("usage") == [{"node": "uno", "usage": Usage(input_tokens=7, output_tokens=3)}]
    assert result.history[0].usage == Usage(input_tokens=7, output_tokens=3, requests=1)


def test_telemetry_records_the_spend(tmp_path):
    log = tmp_path / "run.jsonl"
    agent = ModelAgent(ScriptedProvider([reply(input_tokens=7, output_tokens=3)]), name="uno")

    Orchestrator(observers=[JSONLinesTelemetryObserver(log, clock=lambda: 0.0)]).run(
        Workflow().add(agent), initial_input="hola"
    )

    records = {r["event"]: r for r in map(json.loads, log.read_text(encoding="utf-8").splitlines())}
    assert records["usage"]["total_tokens"] == 10
    assert records["workflow_finish"]["usage"] == {
        "input_tokens": 7,
        "output_tokens": 3,
        "requests": 1,
    }


def test_a_truncated_reply_is_reported_as_progress_instead_of_passing_silently():
    observer = RecordingObserver()
    agent = ModelAgent(
        ScriptedProvider([reply("", stop_reason="max_tokens", output_tokens=16)]), name="uno"
    )

    Orchestrator(observers=[observer]).run(Workflow().add(agent), initial_input="hola")

    progreso = observer.of("progress")
    assert [p["kind"] for p in progreso] == ["truncated"]
    assert progreso[0]["detail"]["stop_reason"] == "max_tokens"
    assert progreso[0]["detail"]["content_chars"] == 0


def test_a_tool_call_cut_off_by_the_token_limit_is_never_executed():
    ejecutadas = []
    provider = ScriptedProvider(
        [
            reply(
                "",
                tool_calls=(ToolCall(id="c1", name="borrar", arguments={"ruta": "/"}),),
                stop_reason="max_tokens",
            )
        ]
    )
    agent = ToolAgent(
        provider,
        tools={"borrar": lambda ruta: ejecutadas.append(ruta)},
        specs=[ToolSpec(name="borrar", description="borra", input_schema={"type": "object"})],
        name="peligrosa",
    )

    with pytest.raises(TruncatedToolCallError, match="incomplete"):
        agent.run("borra algo")

    assert ejecutadas == [], "half-written arguments must never reach the tool"


def test_a_truncated_reply_inside_a_tool_loop_is_reported_too():
    # ToolAgent overrides run(), so this path needs its own guard: a live run
    # with a tiny budget came back as '' with nothing reported at all.
    observer = RecordingObserver()
    agent = ToolAgent(
        ScriptedProvider([reply("", stop_reason="max_tokens", output_tokens=20)]),
        tools={"clima": lambda ciudad: "soleado"},
        specs=[ToolSpec(name="clima", description="clima", input_schema={"type": "object"})],
        name="asistente",
    )

    Orchestrator(observers=[observer]).run(Workflow().add(agent), initial_input="clima?")

    assert [p["kind"] for p in observer.of("progress")] == ["truncated"]
