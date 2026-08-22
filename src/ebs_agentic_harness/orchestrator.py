from __future__ import annotations

import concurrent.futures
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from .artifacts import Artifact, ArtifactHandler, save_all, split_output
from .observability import (
    ObserverGroup,
    UsageAccumulator,
    WorkflowObserver,
    node_scope,
    observers_from,
)
from .providers.base import Usage
from .workflow import Node, Workflow


@dataclass
class NodeResult:
    node_name: str
    output: Any = None
    # Artifacts the agent emitted (see AgentOutput). Defaults to an empty tuple,
    # so a node that returns a plain value is described exactly as before.
    artifacts: tuple[Artifact, ...] = ()
    # What the model calls inside this node cost, summed. None when the node
    # made none (a plain Agent, or a skipped node).
    usage: Usage | None = None
    skipped: bool = False
    error: BaseException | None = None
    reason: str | None = None  # "condition" | "upstream_skipped" | "upstream_failed" | "error"


@dataclass
class WorkflowResult:
    outputs: dict[str, Any] = field(default_factory=dict)
    history: list[NodeResult] = field(default_factory=list)
    terminal: tuple[str, ...] = ()  # leaf node names (nothing depends_on them); set by Orchestrator
    failures: dict[str, BaseException] = field(default_factory=dict)

    @property
    def final(self) -> Any:
        """The terminal node's output. Raises if the workflow has more than one leaf --
        use outputs[<name>] instead, since "the last one alphabetically" isn't a
        meaningful answer for a graph with multiple end points."""
        if len(self.terminal) != 1:
            raise ValueError(
                f"workflow has {len(self.terminal)} terminal nodes "
                f"({', '.join(self.terminal)}); use result.outputs[<name>] instead"
            )
        return self.outputs.get(self.terminal[0])

    @property
    def artifacts(self) -> dict[str, tuple[Artifact, ...]]:
        """Artifacts by node, for the nodes that produced any."""
        return {r.node_name: r.artifacts for r in self.history if r.artifacts}

    def all_artifacts(self) -> tuple[Artifact, ...]:
        """Every artifact the run produced, in node-completion order."""
        return tuple(artifact for r in self.history for artifact in r.artifacts)

    @property
    def usage(self) -> Usage | None:
        """What the whole run cost, or None if no node called a model.

        Failed nodes are counted: the tokens were spent whether or not the
        node produced anything usable.
        """
        totals = [r.usage for r in self.history if r.usage is not None]
        return sum(totals) if totals else None

    @property
    def usage_by_node(self) -> dict[str, Usage]:
        """Per-node spend, for the nodes that called a model."""
        return {r.node_name: r.usage for r in self.history if r.usage is not None}


class WorkflowError(RuntimeError):
    """Raised when a node fails and on_error="raise" (the Orchestrator default).

    .partial carries the WorkflowResult with whatever completed before the
    failure -- outputs already produced don't just vanish because a later
    node blew up.
    """

    def __init__(self, message: str, partial: WorkflowResult) -> None:
        super().__init__(message)
        self.partial = partial


class Orchestrator:
    """Executes a Workflow graph, running each wave of ready nodes concurrently.

    A node is "ready" once every node it depends_on has finished (run or
    skipped). All nodes ready at the same time run in a thread pool, since
    agents typically wait on network I/O (model provider calls).

    observers get told what is happening as it happens (from the worker thread
    that runs each node, so a wave reports progress rather than going dark
    until it completes); artifact_handler, if given, persists whatever
    artifacts each successful node emitted.
    """

    def __init__(
        self,
        *,
        max_workers: int | None = None,
        on_error: str = "raise",
        observers: Sequence[WorkflowObserver] | ObserverGroup | None = None,
        artifact_handler: ArtifactHandler | None = None,
    ) -> None:
        if on_error not in ("raise", "skip"):
            raise ValueError(f"on_error must be 'raise' or 'skip', got {on_error!r}")
        self.max_workers = max_workers
        self.on_error = on_error
        self.observers = observers_from(observers)
        self.artifact_handler = artifact_handler

    def run(self, workflow: Workflow, initial_input: Any = None) -> WorkflowResult:
        terminal = tuple(
            name
            for name in workflow.nodes
            if not any(name in other.depends_on for other in workflow.nodes.values())
        )
        result = WorkflowResult(terminal=terminal)
        skipped: set[str] = set()
        failed: set[str] = set()
        remaining = dict(workflow.nodes)
        self.observers.emit("on_workflow_start", workflow.name, initial_input)

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                wave_index = 0
                while remaining:
                    ready = [
                        node
                        for node in remaining.values()
                        if all(
                            dep in result.outputs or dep in skipped or dep in failed
                            for dep in node.depends_on
                        )
                    ]
                    if not ready:
                        stuck = ", ".join(remaining)
                        raise RuntimeError(
                            f"workflow cannot make progress; unresolved nodes: {stuck}"
                        )

                    self.observers.emit(
                        "on_wave_start", wave_index, sorted(node.name for node in ready)
                    )
                    wave_index += 1
                    outputs_snapshot = dict(result.outputs)
                    skipped_snapshot = frozenset(skipped)
                    failed_snapshot = frozenset(failed)
                    futures = {
                        pool.submit(
                            self._run_node,
                            node,
                            workflow.name,
                            outputs_snapshot,
                            initial_input,
                            skipped_snapshot,
                            failed_snapshot,
                        ): node
                        for node in ready
                    }

                    wave = sorted(
                        ((node.name, future.result()) for future, node in futures.items()),
                        key=lambda item: item[0],
                    )
                    for name, node_result in wave:
                        result.history.append(node_result)
                        del remaining[name]
                        if node_result.error is not None:
                            result.failures[name] = node_result.error
                            failed.add(name)
                        elif node_result.skipped:
                            skipped.add(name)
                        else:
                            result.outputs[name] = node_result.output

                    if result.failures and self.on_error == "raise":
                        name, exc = next(iter(result.failures.items()))
                        raise WorkflowError(
                            f"node {name!r} failed: {exc}", partial=result
                        ) from exc
        finally:
            # Fires on the failure paths too: an observer that only ever hears
            # about clean runs is useless exactly when it is needed.
            self.observers.emit("on_workflow_finish", result)

        return result

    def _run_node(
        self,
        node: Node,
        workflow_name: str,
        outputs: dict[str, Any],
        initial_input: Any,
        skipped: frozenset[str],
        failed: frozenset[str],
    ) -> NodeResult:
        skip_reason = self._skip_reason(node, outputs, initial_input, skipped, failed)
        if skip_reason is not None:
            self.observers.emit("on_node_start", node.name, None)
            return self._finish(NodeResult(node_name=node.name, skipped=True, reason=skip_reason))

        step_input = self._resolve_input(node, outputs, initial_input)
        self.observers.emit("on_node_start", node.name, step_input)

        # Owned out here so a node that raises still reports what it burned:
        # a failure is exactly when someone wants to know what it cost.
        spend = UsageAccumulator()
        try:
            with node_scope(self.observers, node.name, spend):
                output = node.agent.run(step_input)
                # outputs[name] keeps whatever the agent returned, wrapper included,
                # so a downstream input_map can still reach .artifacts; NodeResult
                # just projects them out for handlers and observers.
                artifacts = split_output(output)[1]
                if artifacts and self.artifact_handler is not None:
                    save_all(
                        self.artifact_handler,
                        artifacts,
                        workflow_name=workflow_name,
                        node_name=node.name,
                    )
        except Exception as exc:  # noqa: BLE001 -- isolate any agent failure from the rest of the graph
            return self._finish(
                NodeResult(node_name=node.name, error=exc, reason="error", usage=spend.total())
            )
        return self._finish(
            NodeResult(
                node_name=node.name, output=output, artifacts=artifacts, usage=spend.total()
            )
        )

    def _finish(self, result: NodeResult) -> NodeResult:
        self.observers.emit("on_node_finish", result.node_name, result)
        return result

    @staticmethod
    def _skip_reason(
        node: Node,
        outputs: dict[str, Any],
        initial_input: Any,
        skipped: frozenset[str],
        failed: frozenset[str],
    ) -> str | None:
        if any(dep in failed for dep in node.depends_on):
            return "upstream_failed"
        if any(dep in skipped for dep in node.depends_on):
            return "upstream_skipped"
        if node.condition is not None and not node.condition(outputs, initial_input):
            return "condition"
        return None

    @staticmethod
    def _resolve_input(node: Node, outputs: dict[str, Any], initial_input: Any) -> Any:
        if node.input_map is not None:
            return node.input_map(outputs, initial_input)
        if not node.depends_on:
            return initial_input
        if len(node.depends_on) == 1:
            return outputs[node.depends_on[0]]
        return {dep: outputs[dep] for dep in node.depends_on}
