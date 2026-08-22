from __future__ import annotations

import concurrent.futures
from dataclasses import dataclass, field
from typing import Any

from .workflow import Node, Workflow


@dataclass
class NodeResult:
    node_name: str
    output: Any = None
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
    """

    def __init__(self, *, max_workers: int | None = None, on_error: str = "raise") -> None:
        if on_error not in ("raise", "skip"):
            raise ValueError(f"on_error must be 'raise' or 'skip', got {on_error!r}")
        self.max_workers = max_workers
        self.on_error = on_error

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

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as pool:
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
                    raise RuntimeError(f"workflow cannot make progress; unresolved nodes: {stuck}")

                outputs_snapshot = dict(result.outputs)
                skipped_snapshot = frozenset(skipped)
                failed_snapshot = frozenset(failed)
                futures = {
                    pool.submit(
                        self._run_node,
                        node,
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
                    raise WorkflowError(f"node {name!r} failed: {exc}", partial=result) from exc

        return result

    @staticmethod
    def _run_node(
        node: Node,
        outputs: dict[str, Any],
        initial_input: Any,
        skipped: frozenset[str],
        failed: frozenset[str],
    ) -> NodeResult:
        if any(dep in failed for dep in node.depends_on):
            return NodeResult(node_name=node.name, skipped=True, reason="upstream_failed")
        if any(dep in skipped for dep in node.depends_on):
            return NodeResult(node_name=node.name, skipped=True, reason="upstream_skipped")
        if node.condition is not None and not node.condition(outputs, initial_input):
            return NodeResult(node_name=node.name, skipped=True, reason="condition")

        if node.input_map is not None:
            step_input = node.input_map(outputs, initial_input)
        elif not node.depends_on:
            step_input = initial_input
        elif len(node.depends_on) == 1:
            step_input = outputs[node.depends_on[0]]
        else:
            step_input = {dep: outputs[dep] for dep in node.depends_on}

        try:
            output = node.agent.run(step_input)
        except Exception as exc:  # noqa: BLE001 -- isolate any agent failure from the rest of the graph
            return NodeResult(node_name=node.name, error=exc, reason="error")
        return NodeResult(node_name=node.name, output=output)
