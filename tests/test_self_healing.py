import sys

import pytest

from ebs_agentic_harness import (
    Agent,
    AgentOutput,
    Artifact,
    Conversation,
    Message,
    Orchestrator,
    RecordingObserver,
    SelfHealingAgent,
    SelfHealingError,
    SelfHealingOutput,
    TestExecutionResult,
    TestRunnerTool,
    Workflow,
    WorkflowError,
)
from ebs_agentic_harness.self_healing import TIMEOUT_EXIT_CODE, default_feedback


class ScriptedRunner(TestRunnerTool):
    """A TestRunnerTool with the verdicts decided up front, no subprocess."""

    def __init__(self, cwd, results):
        super().__init__(cwd)
        self.results = list(results)
        self.commands = []

    def run_tests(self, command):
        self.commands.append(list(command))
        return self.results.pop(0)


def passed(stdout="1 passed"):
    return TestExecutionResult(
        passed=True, exit_code=0, stdout=stdout, stderr="", duration_seconds=0.01
    )


def failed(stdout="E   assert 1 == 2", stderr=""):
    return TestExecutionResult(
        passed=False, exit_code=1, stdout=stdout, stderr=stderr, duration_seconds=0.01
    )


class ScriptedGenerator(Agent):
    """Emits the next scripted file content each time it is asked."""

    def __init__(self, contents, name="gen", path="calc.py"):
        super().__init__(name=name)
        self.contents = list(contents)
        self.path = path
        self.tasks = []

    def run(self, task):
        self.tasks.append(task)
        content = self.contents.pop(0)
        return AgentOutput(
            value=content, artifacts=(Artifact(path=self.path, content=content),)
        )


# --- TestRunnerTool (real subprocesses) ---------------------------------------


def test_runner_reports_a_passing_command(tmp_path):
    runner = TestRunnerTool(tmp_path)

    result = runner.run_tests([sys.executable, "-c", "print('todo bien')"])

    assert result.passed is True
    assert result.exit_code == 0
    assert "todo bien" in result.stdout
    assert result.duration_seconds >= 0


def test_runner_captures_a_failing_command_instead_of_raising(tmp_path):
    runner = TestRunnerTool(tmp_path)

    result = runner.run_tests([sys.executable, "-c", "raise SystemExit('roto')"])

    assert result.passed is False
    assert result.exit_code != 0
    assert "roto" in result.stderr


def test_runner_times_out_without_hanging_the_caller(tmp_path):
    runner = TestRunnerTool(tmp_path, timeout=0.5)

    result = runner.run_tests([sys.executable, "-c", "import time; time.sleep(10)"])

    assert result.passed is False
    assert result.timed_out
    assert result.exit_code == TIMEOUT_EXIT_CODE
    assert "timed out" in result.stderr


def test_runner_rejects_a_bare_string_command(tmp_path):
    runner = TestRunnerTool(tmp_path)

    with pytest.raises(ValueError, match="non-empty list"):
        runner.run_tests("pytest -q")


def test_runner_rejects_a_missing_sandbox_directory(tmp_path):
    runner = TestRunnerTool(tmp_path / "no-existe")

    with pytest.raises(NotADirectoryError):
        runner.run_tests([sys.executable, "-c", "pass"])


# --- SelfHealingAgent ---------------------------------------------------------


def test_converges_on_the_first_attempt_and_writes_the_artifact(tmp_path):
    generator = ScriptedGenerator(["def add(a, b): return a + b\n"])
    runner = ScriptedRunner(tmp_path, [passed()])
    agent = SelfHealingAgent(generator, runner, ["pytest", "-q"], name="healer")

    output = agent.run("escribe add()")

    assert isinstance(output, AgentOutput)
    assert len(generator.tasks) == 1
    assert runner.commands == [["pytest", "-q"]]
    assert (tmp_path / "calc.py").read_text(encoding="utf-8") == "def add(a, b): return a + b\n"
    assert output.artifacts[0].path == "calc.py"


def test_failing_suite_feeds_the_diagnosis_into_the_next_attempt(tmp_path):
    generator = ScriptedGenerator(["def add(a, b): return a - b\n", "def add(a, b): return a + b\n"])
    runner = ScriptedRunner(tmp_path, [failed(stdout="E   assert 5 == -1"), passed()])
    agent = SelfHealingAgent(generator, runner, ["pytest", "-q"], name="healer")

    output = agent.run("escribe add()")

    assert len(generator.tasks) == 2
    retry_task = generator.tasks[1]
    assert "escribe add()" in retry_task
    assert "E   assert 5 == -1" in retry_task
    assert "exit code 1" in retry_task
    # the sandbox holds the corrected file, not the first draft
    assert (tmp_path / "calc.py").read_text(encoding="utf-8") == "def add(a, b): return a + b\n"
    assert output.value == "def add(a, b): return a + b\n"


def test_exhausting_max_attempts_raises_with_the_full_diagnostic_history(tmp_path):
    generator = ScriptedGenerator(["v1\n", "v2\n", "v3\n"])
    runner = ScriptedRunner(tmp_path, [failed(), failed(), failed()])
    agent = SelfHealingAgent(generator, runner, ["pytest"], max_attempts=3, name="healer")

    with pytest.raises(SelfHealingError) as exc_info:
        agent.run("escribe algo")

    attempts = exc_info.value.attempts
    assert len(attempts) == 3
    assert [a.output for a in attempts] == ["v1\n", "v2\n", "v3\n"]
    assert all(a.test_result.passed is False for a in attempts)
    assert "3 attempts" in str(exc_info.value)


def test_rejects_a_max_attempts_below_one(tmp_path):
    with pytest.raises(ValueError):
        SelfHealingAgent(
            ScriptedGenerator(["x"]), ScriptedRunner(tmp_path, []), ["pytest"], max_attempts=0
        )


def test_a_generator_that_writes_files_itself_emits_no_artifacts_and_still_loops(tmp_path):
    class ToolLikeGenerator(Agent):
        def __init__(self):
            super().__init__(name="tools")
            self.calls = 0

        def run(self, task):
            self.calls += 1
            (tmp_path / "calc.py").write_text(f"# intento {self.calls}\n", encoding="utf-8")
            return "hecho"

    generator = ToolLikeGenerator()
    runner = ScriptedRunner(tmp_path, [failed(), passed()])
    agent = SelfHealingAgent(generator, runner, ["pytest"], name="healer")

    output = agent.run("arregla el modulo")

    assert generator.calls == 2
    assert output.artifacts == ()
    assert (tmp_path / "calc.py").read_text(encoding="utf-8") == "# intento 2\n"


def test_default_feedback_continues_the_conversation_when_there_is_one():
    convo = Conversation(
        messages=(
            Message(role="user", content="escribe add()"),
            Message(role="assistant", content="def add(a, b): return a - b"),
        ),
        system="eres un programador",
    )
    attempt_output = convo

    from ebs_agentic_harness.self_healing import HealingAttempt

    next_task = default_feedback(
        HealingAttempt(
            task="escribe add()",
            output=attempt_output,
            artifacts=(),
            test_result=failed(stdout="E   assert 5 == -1"),
        )
    )

    assert isinstance(next_task, Conversation)
    assert next_task.system == "eres un programador"
    assert len(next_task.messages) == 3
    assert "E   assert 5 == -1" in next_task.messages[-1].content
    assert next_task.messages[-1].role == "user"


def test_self_healing_agent_is_just_a_node_in_a_parent_workflow(tmp_path):
    generator = ScriptedGenerator(["ok\n"])
    runner = ScriptedRunner(tmp_path, [passed()])
    healer = SelfHealingAgent(generator, runner, ["pytest"], name="healer")
    workflow = Workflow(name="build").add(healer)

    result = Orchestrator().run(workflow, initial_input="escribe algo")

    assert result.history[0].artifacts[0].path == "calc.py"
    assert str(result.final) == "ok\n"


def test_runner_leaves_no_bytecode_cache_behind(tmp_path):
    (tmp_path / "mod.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tmp_path / "check.py").write_text("import mod\n", encoding="utf-8")
    runner = TestRunnerTool(tmp_path)

    runner.run_tests([sys.executable, "check.py"])

    assert not list(tmp_path.glob("__pycache__/*"))


def test_end_to_end_heals_a_real_failing_check_in_a_subprocess(tmp_path):
    # Also the regression test for the stale-.pyc trap: both versions of calc.py
    # are the same length and are written within the same second, so a cached
    # bytecode file would make attempt 2 re-run attempt 1's code and the loop
    # would never converge. See TestRunnerTool's docstring.
    (tmp_path / "check.py").write_text(
        "from calc import add\nassert add(2, 3) == 5, f'add(2,3) devolvio {add(2, 3)}'\n",
        encoding="utf-8",
    )
    generator = ScriptedGenerator(
        ["def add(a, b):\n    return a - b\n", "def add(a, b):\n    return a + b\n"]
    )
    runner = TestRunnerTool(tmp_path, timeout=30.0)
    agent = SelfHealingAgent(
        generator, runner, [sys.executable, "check.py"], max_attempts=3, name="healer"
    )

    output = agent.run("escribe add(a, b) en calc.py")

    assert len(generator.tasks) == 2
    assert "add(2,3) devolvio -1" in generator.tasks[1]
    assert output.value == "def add(a, b):\n    return a + b\n"


# --- registro de intentos en el camino exitoso -------------------------------


def test_success_returns_the_attempt_history(tmp_path):
    generator = ScriptedGenerator(["ok\n"])
    runner = ScriptedRunner(tmp_path, [passed(stdout="1 passed")])
    agent = SelfHealingAgent(generator, runner, ["pytest"], name="healer")

    output = agent.run("escribe algo")

    assert isinstance(output, SelfHealingOutput)
    assert len(output.attempts) == 1
    assert output.attempts[0].test_result.stdout == "1 passed"
    assert output.healed is False


def test_the_history_keeps_the_rounds_that_failed_before_converging(tmp_path):
    generator = ScriptedGenerator(["roto\n", "arreglado\n"])
    runner = ScriptedRunner(tmp_path, [failed(stdout="E   assert 1 == 2"), passed()])
    agent = SelfHealingAgent(generator, runner, ["pytest"], name="healer")

    output = agent.run("escribe algo")

    assert output.healed is True
    assert [a.output for a in output.attempts] == ["roto\n", "arreglado\n"]
    assert [a.test_result.passed for a in output.attempts] == [False, True]
    assert "E   assert 1 == 2" in output.attempts[0].test_result.stdout


def test_the_history_survives_the_trip_through_a_workflow(tmp_path):
    generator = ScriptedGenerator(["roto\n", "arreglado\n"])
    runner = ScriptedRunner(tmp_path, [failed(), passed()])
    healer = SelfHealingAgent(generator, runner, ["pytest"], name="sanador")

    result = Orchestrator().run(Workflow().add(healer), initial_input="escribe algo")

    assert len(result.outputs["sanador"].attempts) == 2
    assert result.history[0].artifacts[0].path == "calc.py"  # sigue siendo un AgentOutput


def test_every_attempt_is_reported_as_it_happens(tmp_path):
    generator = ScriptedGenerator(["roto\n", "arreglado\n"])
    runner = ScriptedRunner(tmp_path, [failed(), passed()])
    healer = SelfHealingAgent(generator, runner, ["pytest"], max_attempts=4, name="sanador")
    observer = RecordingObserver()

    Orchestrator(observers=[observer]).run(Workflow().add(healer), initial_input="x")

    steps = observer.of("progress")
    assert [s["node"] for s in steps] == ["sanador", "sanador"]
    assert [s["kind"] for s in steps] == ["healing_attempt", "healing_attempt"]
    assert [(s["detail"]["attempt"], s["detail"]["passed"]) for s in steps] == [(1, False), (2, True)]
    assert steps[0]["detail"]["of"] == 4
    assert steps[1]["detail"]["artifacts"] == ["calc.py"]


def test_attempts_are_reported_even_when_the_loop_never_converges(tmp_path):
    generator = ScriptedGenerator(["a\n", "b\n"])
    runner = ScriptedRunner(tmp_path, [failed(), failed()])
    healer = SelfHealingAgent(generator, runner, ["pytest"], max_attempts=2, name="sanador")
    observer = RecordingObserver()

    with pytest.raises(WorkflowError):
        Orchestrator(observers=[observer]).run(Workflow().add(healer), initial_input="x")

    assert len(observer.of("progress")) == 2
    assert all(s["detail"]["passed"] is False for s in observer.of("progress"))
