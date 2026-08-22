from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import json
import sys
import threading
import time
from abc import ABC
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

if TYPE_CHECKING:  # avoids a circular import: orchestrator imports this module at runtime
    from .orchestrator import NodeResult, WorkflowResult
    from .providers.base import Usage

_MAX_VALUE_CHARS = 2000


class WorkflowObserver(ABC):
    """Callbacks fired as a Workflow executes, for live progress and telemetry.

    Every hook is a no-op by default, so a subclass overrides only what it
    cares about. Hooks fire from whichever thread is running that node -- the
    Orchestrator deliberately does not serialize dispatch, since a slow
    observer would then throttle the very wave it is reporting on; an observer
    that touches shared state locks its own state (see the two below).

    An exception raised by a hook is swallowed by the Orchestrator: telemetry
    that breaks is a lost line in a log, never a failed workflow.

    Every dispatched node emits exactly one on_node_start and one
    on_node_finish, skipped ones included (their start carries input_value
    None, since a skipped node's input is never resolved) -- so a consumer can
    treat the pair as a span without special-casing the skip path.
    """

    def on_workflow_start(self, workflow_name: str, initial_input: Any) -> None: ...

    def on_wave_start(self, wave_index: int, node_names: list[str]) -> None: ...

    def on_node_start(self, node_name: str, input_value: Any) -> None: ...

    def on_token(self, node_name: str, token: str) -> None: ...

    def on_tool_call(self, node_name: str, tool_name: str, arguments: dict) -> None: ...

    def on_progress(self, node_name: str, kind: str, detail: dict) -> None: ...

    def on_usage(self, node_name: str, usage: Usage) -> None: ...

    def on_node_finish(self, node_name: str, result: NodeResult) -> None: ...

    def on_workflow_finish(self, result: WorkflowResult) -> None: ...


class ObserverGroup:
    """Fans one event out to every observer, absorbing their failures.

    A hook that raises is recorded in `.errors` (capped, so a permanently
    broken observer can't grow the list without bound) rather than logged or
    re-raised -- swallowing it silently would make a misbehaving observer look
    like a workflow that never emitted anything.
    """

    max_errors = 50

    def __init__(self, observers: Iterable[WorkflowObserver] = ()) -> None:
        self.observers = list(observers)
        self.errors: list[tuple[str, BaseException]] = []

    def __bool__(self) -> bool:
        return bool(self.observers)

    def emit(self, event: str, *args: Any) -> None:
        for observer in self.observers:
            hook = getattr(observer, event, None)
            if hook is None:
                continue
            try:
                hook(*args)
            except Exception as exc:  # noqa: BLE001 -- telemetry must never break the graph
                if len(self.errors) < self.max_errors:
                    self.errors.append((event, exc))


class UsageAccumulator:
    """Sums what every model call inside one node reported.

    A node is rarely one call: a ToolAgent loops, a SelfHealingAgent retries
    until the suite passes. Aggregating per node (and per run) is what the
    frameworks that do this well converged on -- LangChain attaches usage to
    each message, the OpenAI Agents SDK totals a whole run plus a per-request
    breakdown -- so this keeps both: .total() and .entries.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.entries: list[Usage] = []

    def add(self, usage: Usage) -> None:
        with self._lock:
            self.entries.append(usage)

    def total(self) -> Usage | None:
        """The summed usage, or None when nothing reported any (no model call)."""
        with self._lock:
            entries = list(self.entries)
        return sum(entries) if entries else None


@dataclasses.dataclass
class _NodeScope:
    observers: ObserverGroup
    node_name: str
    usage: UsageAccumulator


# Set by the Orchestrator inside the worker thread that runs a node, so agent
# and provider code can report intra-node events (tool calls, streamed tokens,
# token usage) without on_token/on_tool_call/on_usage having to be threaded
# through Agent.run() or Provider.complete() signatures -- which would break
# every existing subclass.
_current_node: contextvars.ContextVar[_NodeScope | None] = contextvars.ContextVar(
    "ebs_current_node", default=None
)


@contextlib.contextmanager
def node_scope(
    observers: ObserverGroup, node_name: str, usage: UsageAccumulator | None = None
) -> Iterator[UsageAccumulator]:
    """Bind the emit_* functions to this node while it runs, yielding its usage.

    The caller may pass its own accumulator to keep reading it after the block
    exits -- which the Orchestrator does, because a node that failed still
    burned the tokens it burned, and that bill should not vanish with the
    exception.
    """
    accumulator = usage if usage is not None else UsageAccumulator()
    token = _current_node.set(_NodeScope(observers, node_name, accumulator))
    try:
        yield accumulator
    finally:
        _current_node.reset(token)


def emit_token(token: str) -> None:
    """Report one streamed token from inside a running node; no-op outside one.

    Nothing in the harness streams today (out of scope, deliberately) -- this
    is the hook a streaming-capable Provider calls to make its tokens visible
    without changing the synchronous `complete() -> Message` contract.
    """
    current = _current_node.get()
    if current is not None:
        current.observers.emit("on_token", current.node_name, token)


def emit_tool_call(tool_name: str, arguments: dict) -> None:
    """Report a tool invocation from inside a running node; no-op outside one."""
    current = _current_node.get()
    if current is not None:
        current.observers.emit("on_tool_call", current.node_name, tool_name, arguments)


def emit_progress(kind: str, detail: dict | None = None) -> None:
    """Report a step *inside* a node -- one iteration of a loop, one attempt.

    A node that iterates internally (SelfHealingAgent, LoopAgent, ToolAgent) is
    otherwise a single opaque on_node_start/on_node_finish pair, however many
    rounds and paid model calls happen in between. `kind` names the step
    ("healing_attempt") and `detail` carries whatever that step wants to
    report, which keeps WorkflowObserver from growing a hook per feature.
    """
    current = _current_node.get()
    if current is not None:
        current.observers.emit("on_progress", current.node_name, kind, detail or {})


def emit_usage(usage: Usage) -> None:
    """Report what one model call cost; no-op outside a running node.

    Called by the Providers themselves, so accounting does not depend on every
    Agent remembering to forward it -- and so a node that loops is billed for
    all of its calls, not just the last one.
    """
    current = _current_node.get()
    if current is not None:
        current.usage.add(usage)
        current.observers.emit("on_usage", current.node_name, usage)


def _status(result: NodeResult) -> str:
    if result.error is not None:
        return "error"
    return "skipped" if result.skipped else "ok"


def _usage_summary(usage: Usage | None) -> str:
    if usage is None:
        return ""
    calls = "call" if usage.requests == 1 else "calls"
    return f"{usage.total_tokens} tokens in {usage.requests} {calls}"


def _clip(value: Any) -> Any:
    if isinstance(value, str) and len(value) > _MAX_VALUE_CHARS:
        return value[:_MAX_VALUE_CHARS] + "...[clipped]"
    return value


class ConsoleStreamObserver(WorkflowObserver):
    """Renders wave-by-wave progress, node status and live tokens to a stream.

    ASCII-only on purpose: this is the observer most likely to run against a
    redirected Windows console, where a box-drawing character raises
    UnicodeEncodeError and would take the whole progress log down with it.
    """

    def __init__(
        self,
        stream: IO[str] | None = None,
        *,
        show_tokens: bool = True,
        show_inputs: bool = False,
    ) -> None:
        self.stream = stream if stream is not None else sys.stdout
        self.show_tokens = show_tokens
        self.show_inputs = show_inputs
        self._lock = threading.Lock()
        self._streaming = False

    def _write(self, text: str, *, line: bool = True) -> None:
        with self._lock:
            if line and self._streaming:
                self.stream.write("\n")
                self._streaming = False
            self.stream.write(f"{text}\n" if line else text)
            self._streaming = not line
            self.stream.flush()

    def on_workflow_start(self, workflow_name: str, initial_input: Any) -> None:
        self._write(f"> workflow {workflow_name}")

    def on_wave_start(self, wave_index: int, node_names: list[str]) -> None:
        self._write(f"-- wave {wave_index}: {', '.join(node_names)}")

    def on_node_start(self, node_name: str, input_value: Any) -> None:
        suffix = f" <- {_clip(input_value)!r}" if self.show_inputs else ""
        self._write(f"   [run ] {node_name}{suffix}")

    def on_token(self, node_name: str, token: str) -> None:
        if self.show_tokens:
            self._write(token, line=False)

    def on_tool_call(self, node_name: str, tool_name: str, arguments: dict) -> None:
        self._write(f"   [tool] {node_name} -> {tool_name}({arguments})")

    def on_progress(self, node_name: str, kind: str, detail: dict) -> None:
        rendered = ", ".join(f"{key}={_clip(value)}" for key, value in detail.items())
        self._write(f"   [step] {node_name} {kind}{': ' + rendered if rendered else ''}")

    def on_node_finish(self, node_name: str, result: NodeResult) -> None:
        status = _status(result)
        if status == "error":
            detail = f": {type(result.error).__name__}: {result.error}"
        elif status == "skipped":
            detail = f": {result.reason}"
        elif result.artifacts:
            detail = f": {len(result.artifacts)} artifact(s)"
        else:
            detail = ""
        if result.usage is not None:
            detail += f" [{_usage_summary(result.usage)}]"
        self._write(f"   [{status:4}] {node_name}{detail}")

    def on_workflow_finish(self, result: WorkflowResult) -> None:
        spend = _usage_summary(result.usage)
        self._write(
            f"< done: {len(result.outputs)} ok, "
            f"{sum(1 for r in result.history if r.skipped)} skipped, "
            f"{len(result.failures)} failed"
            f"{' | ' + spend if spend else ''}"
        )


class JSONLinesTelemetryObserver(WorkflowObserver):
    """Appends one JSON object per event to a .jsonl file, for audit and replay.

    Values JSON cannot represent are stringified rather than dropped, and long
    ones are clipped, so a node returning a megabyte of text produces a
    readable log line instead of a megabyte one.
    """

    def __init__(
        self,
        path: Path | str,
        *,
        clock: Callable[[], float] = time.time,
        encoding: str = "utf-8",
    ) -> None:
        self.path = Path(path)
        self.clock = clock
        self.encoding = encoding
        self._lock = threading.Lock()

    def _record(self, event: str, **fields: Any) -> None:
        payload = {"ts": self.clock(), "event": event, **fields}
        line = json.dumps(payload, ensure_ascii=False, default=self._fallback)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding=self.encoding, newline="\n") as handle:
                handle.write(f"{line}\n")

    @staticmethod
    def _fallback(value: Any) -> str:
        return str(_clip(str(value)))

    def on_workflow_start(self, workflow_name: str, initial_input: Any) -> None:
        self._record("workflow_start", workflow=workflow_name, input=_clip(initial_input))

    def on_wave_start(self, wave_index: int, node_names: list[str]) -> None:
        self._record("wave_start", wave=wave_index, nodes=list(node_names))

    def on_node_start(self, node_name: str, input_value: Any) -> None:
        self._record("node_start", node=node_name, input=_clip(input_value))

    def on_token(self, node_name: str, token: str) -> None:
        self._record("token", node=node_name, token=token)

    def on_tool_call(self, node_name: str, tool_name: str, arguments: dict) -> None:
        self._record("tool_call", node=node_name, tool=tool_name, arguments=arguments)

    def on_progress(self, node_name: str, kind: str, detail: dict) -> None:
        self._record("progress", node=node_name, kind=kind, detail=detail)

    def on_usage(self, node_name: str, usage: Usage) -> None:
        self._record(
            "usage",
            node=node_name,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            total_tokens=usage.total_tokens,
        )

    def on_node_finish(self, node_name: str, result: NodeResult) -> None:
        error = None if result.error is None else f"{type(result.error).__name__}: {result.error}"
        self._record(
            "node_finish",
            node=node_name,
            status=_status(result),
            reason=result.reason,
            output=_clip(result.output),
            artifacts=[artifact.path for artifact in result.artifacts],
            usage=None if result.usage is None else dataclasses.asdict(result.usage),
            error=error,
        )

    def on_workflow_finish(self, result: WorkflowResult) -> None:
        self._record(
            "workflow_finish",
            ok=sorted(result.outputs),
            skipped=sorted(r.node_name for r in result.history if r.skipped),
            failed=sorted(result.failures),
            usage=None if result.usage is None else dataclasses.asdict(result.usage),
        )


class RecordingObserver(WorkflowObserver):
    """Collects every event as a (name, fields) pair. For tests and debugging."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []
        self._lock = threading.Lock()

    def _add(self, event: str, **fields: Any) -> None:
        with self._lock:
            self.events.append((event, fields))

    @property
    def names(self) -> list[str]:
        with self._lock:
            return [name for name, _ in self.events]

    def of(self, event: str) -> list[dict[str, Any]]:
        with self._lock:
            return [fields for name, fields in self.events if name == event]

    def on_workflow_start(self, workflow_name: str, initial_input: Any) -> None:
        self._add("workflow_start", workflow=workflow_name, input=initial_input)

    def on_wave_start(self, wave_index: int, node_names: list[str]) -> None:
        self._add("wave_start", wave=wave_index, nodes=list(node_names))

    def on_node_start(self, node_name: str, input_value: Any) -> None:
        self._add("node_start", node=node_name, input=input_value)

    def on_token(self, node_name: str, token: str) -> None:
        self._add("token", node=node_name, token=token)

    def on_tool_call(self, node_name: str, tool_name: str, arguments: dict) -> None:
        self._add("tool_call", node=node_name, tool=tool_name, arguments=arguments)

    def on_progress(self, node_name: str, kind: str, detail: dict) -> None:
        self._add("progress", node=node_name, kind=kind, detail=detail)

    def on_usage(self, node_name: str, usage: Usage) -> None:
        self._add("usage", node=node_name, usage=usage)

    def on_node_finish(self, node_name: str, result: NodeResult) -> None:
        self._add("node_finish", node=node_name, result=result)

    def on_workflow_finish(self, result: WorkflowResult) -> None:
        self._add("workflow_finish", result=result)


def observers_from(observers: Sequence[WorkflowObserver] | ObserverGroup | None) -> ObserverGroup:
    """Normalize the Orchestrator's observers= argument to an ObserverGroup."""
    if observers is None:
        return ObserverGroup()
    if isinstance(observers, ObserverGroup):
        return observers
    return ObserverGroup(observers)
