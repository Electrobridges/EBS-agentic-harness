from __future__ import annotations

import os
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .agent import Agent
from .artifacts import AgentOutput, Artifact, ArtifactHandler, LocalArtifactHandler, split_output
from .observability import emit_progress
from .providers.base import Conversation, Message

TIMEOUT_EXIT_CODE = -1
_MAX_DIAGNOSTIC_CHARS = 4000


@dataclass(frozen=True)
class TestExecutionResult:
    """The outcome of one validation command run against the sandbox."""

    # Not a pytest test class, despite the name: without this every test module
    # that imports it collects a PytestCollectionWarning.
    __test__ = False

    passed: bool
    exit_code: int
    stdout: str
    stderr: str
    duration_seconds: float

    @property
    def timed_out(self) -> bool:
        return self.exit_code == TIMEOUT_EXIT_CODE


class TestRunnerTool:
    """Runs a validation command in a subprocess, confined and time-bounded.

    Never `shell=True`: the command is a list of arguments, so nothing the
    model wrote can turn into shell syntax. `cwd` pins execution to the
    sandbox directory, and `timeout` bounds a suite that hangs (a generated
    `while True` in a test costs a timeout, not a stuck worker thread).

    A non-zero exit code is data, not an exception -- the failing output is
    precisely what the next healing attempt needs to read.

    PYTHONDONTWRITEBYTECODE is forced on (override it through env= if you must)
    because a healing loop rewrites the same module within milliseconds: the
    .pyc header stores the source mtime at one-second resolution and the size,
    so a same-second rewrite of the same length -- `return a - b` corrected to
    `return a + b` -- is indistinguishable from the cached one, and the next
    run silently re-tests the *previous* code. Never caching sidesteps it.
    """

    __test__ = False  # see TestExecutionResult

    def __init__(
        self,
        cwd: Path | str,
        timeout: float = 30.0,
        *,
        env: dict[str, str] | None = None,
    ) -> None:
        self.cwd = Path(cwd)
        self.timeout = timeout
        self.env = dict(env) if env else {}

    def run_tests(self, command: Sequence[str]) -> TestExecutionResult:
        if isinstance(command, str) or not command:
            raise ValueError(
                f"command must be a non-empty list of arguments, got {command!r} "
                "(a bare string would need a shell, which this runner never uses)"
            )
        if not self.cwd.is_dir():
            raise NotADirectoryError(f"sandbox directory does not exist: {self.cwd}")

        argv = [str(part) for part in command]
        started = time.monotonic()
        try:
            completed = subprocess.run(  # argv list, never shell=True
                argv,
                cwd=self.cwd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout,
                check=False,
                env=self._environment(),
            )
        except subprocess.TimeoutExpired as exc:
            return TestExecutionResult(
                passed=False,
                exit_code=TIMEOUT_EXIT_CODE,
                stdout=_as_text(exc.stdout),
                stderr=f"command timed out after {self.timeout}s: {' '.join(argv)}",
                duration_seconds=time.monotonic() - started,
            )
        return TestExecutionResult(
            passed=completed.returncode == 0,
            exit_code=completed.returncode,
            stdout=completed.stdout or "",
            stderr=completed.stderr or "",
            duration_seconds=time.monotonic() - started,
        )

    def _environment(self) -> dict[str, str]:
        return {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", **self.env}


def _as_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else value.decode("utf-8", errors="replace")


@dataclass(frozen=True)
class HealingAttempt:
    """One generate -> write -> test round, kept so the loop can explain itself."""

    task: Any  # what the generator was asked, this round
    output: Any  # what it returned, unwrapped
    artifacts: tuple[Artifact, ...]
    test_result: TestExecutionResult


@dataclass(frozen=True)
class SelfHealingOutput(AgentOutput):
    """What SelfHealingAgent returns once the suite passes.

    An AgentOutput -- so the Orchestrator persists its artifacts and downstream
    nodes read its value exactly like any other node's -- plus the round-by-round
    history in `.attempts`. Without it, "converged" and "converged on the third
    try, after these two failures" would look identical from the outside: the
    diagnostics only survived the failure path (SelfHealingError.attempts), which
    is the one case where nobody needs them to keep working.
    """

    attempts: tuple[HealingAttempt, ...] = ()

    @property
    def healed(self) -> bool:
        """True when at least one round failed before the suite went green."""
        return len(self.attempts) > 1


class SelfHealingError(RuntimeError):
    """Raised when the tests still fail after max_attempts.

    .attempts holds every HealingAttempt, so the caller can read the whole
    diagnostic history -- what was asked, what came back, and how it failed
    each round -- instead of just the last traceback.
    """

    def __init__(self, message: str, attempts: tuple[HealingAttempt, ...]) -> None:
        super().__init__(message)
        self.attempts = attempts


def _tail(text: str) -> str:
    text = text.strip()
    if len(text) <= _MAX_DIAGNOSTIC_CHARS:
        return text
    return "...[recortado]\n" + text[-_MAX_DIAGNOSTIC_CHARS:]


def default_feedback(attempt: HealingAttempt) -> Any:
    """Turn a failed run into the next request to the generator.

    Both streams go back to the model: pytest writes its tracebacks to stdout
    and only its own crashes to stderr, so sending stderr alone would usually
    send nothing useful at all.

    When the generator emits a Conversation, the diagnosis is appended to it,
    which is what makes the retry a correction rather than a fresh attempt --
    the model still sees the original request and the code it just wrote.
    """
    result = attempt.test_result
    diagnosis = (
        f"La suite de pruebas falló (exit code {result.exit_code}).\n"
        f"--- stdout ---\n{_tail(result.stdout)}\n"
        f"--- stderr ---\n{_tail(result.stderr)}\n"
        "Corrige el/los archivos conservando la funcionalidad pedida y "
        "devuelve el contenido completo de cada archivo corregido."
    )
    if isinstance(attempt.output, Conversation):
        return attempt.output.with_message(Message(role="user", content=diagnosis))
    if isinstance(attempt.task, Conversation):
        return attempt.task.with_message(Message(role="user", content=diagnosis))
    return f"{attempt.task}\n\n{diagnosis}"


class SelfHealingAgent(Agent):
    """Generates code, runs the tests, and feeds the failures back until they pass.

    The three pieces already in the harness -- a generator Agent (a ModelAgent,
    a ToolAgent with file tools, anything), Artifacts for what it produced, and
    a bounded loop -- wired into the one shape code generation actually needs:
    the verdict comes from running the tests, not from the model claiming it is
    done.

    The generator's artifacts are written through artifact_handler (by default
    a LocalArtifactHandler over the runner's own sandbox directory, so the tree
    the tests import is the tree the model just described). A generator that
    writes files itself through tools emits no artifacts, and that is fine --
    the loop is driven by the test command, not by what came back.

    max_attempts is a hard bound for the same reason ToolAgent.max_iterations
    is: every round is another paid model call.
    """

    def __init__(
        self,
        generator_agent: Agent,
        test_runner: TestRunnerTool,
        test_command: Sequence[str],
        *,
        max_attempts: int = 4,
        artifact_handler: ArtifactHandler | None = None,
        feedback: Callable[[HealingAttempt], Any] | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name)
        if max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")
        self.generator_agent = generator_agent
        self.test_runner = test_runner
        self.test_command = list(test_command)
        self.max_attempts = max_attempts
        self.artifact_handler = artifact_handler or LocalArtifactHandler(test_runner.cwd)
        self.feedback = feedback or default_feedback

    def run(self, task: Any) -> SelfHealingOutput:
        attempts: list[HealingAttempt] = []
        current = task

        for round_number in range(1, self.max_attempts + 1):
            output = self.generator_agent.run(current)
            value, artifacts = split_output(output)
            for artifact in artifacts:
                self.artifact_handler.save(
                    artifact, workflow_name=self.name, node_name=self.generator_agent.name
                )

            test_result = self.test_runner.run_tests(self.test_command)
            attempt = HealingAttempt(
                task=current, output=value, artifacts=artifacts, test_result=test_result
            )
            attempts.append(attempt)
            # Reported per round, not just at the end: a node that runs the suite
            # four times is otherwise a single silent span, and the rounds are
            # exactly where the time and the model calls go.
            emit_progress(
                "healing_attempt",
                {
                    "attempt": round_number,
                    "of": self.max_attempts,
                    "passed": test_result.passed,
                    "exit_code": test_result.exit_code,
                    "duration_seconds": round(test_result.duration_seconds, 3),
                    "artifacts": [artifact.path for artifact in artifacts],
                },
            )
            if test_result.passed:
                return SelfHealingOutput(
                    value=value, artifacts=artifacts, attempts=tuple(attempts)
                )
            current = self.feedback(attempt)

        raise SelfHealingError(
            f"{self.name}: tests still failing after {self.max_attempts} attempts "
            f"(last exit code {attempts[-1].test_result.exit_code})",
            attempts=tuple(attempts),
        )
