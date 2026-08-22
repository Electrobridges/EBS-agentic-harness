from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .agent import Agent
from .orchestrator import Orchestrator
from .workflow import Workflow


class LoopAgent(Agent):
    """Wraps a sub-Workflow and re-runs it until `until` is satisfied.

    Real cycles in the graph would require cycle detection in add(), a
    per-iteration state model, checkpointing, and new "ready" rules in the
    wave planner -- redesigning the Orchestrator. A LoopAgent gets the same
    generator<->critic pattern with none of that: since it's an Agent, it's
    a single node in whatever graph it's dropped into, so the DAG invariant
    survives untouched.
    """

    def __init__(
        self,
        workflow: Workflow,
        *,
        until: Callable[[dict[str, Any], Any], bool],
        max_iterations: int = 5,
        feedback: Callable[[dict[str, Any], Any], Any] | None = None,
        name: str | None = None,
        orchestrator: Orchestrator | None = None,
    ) -> None:
        super().__init__(name=name)
        self.workflow = workflow
        self.until = until
        self.max_iterations = max_iterations
        self.feedback = feedback
        self.orchestrator = orchestrator or Orchestrator()

    def run(self, task: Any) -> dict[str, Any]:
        current = task
        for _ in range(self.max_iterations):
            result = self.orchestrator.run(self.workflow, current)
            if self.until(result.outputs, current):
                return result.outputs
            current = self.feedback(result.outputs, current) if self.feedback else result.outputs
        raise RuntimeError(f"{self.name}: did not converge in {self.max_iterations} iterations")
