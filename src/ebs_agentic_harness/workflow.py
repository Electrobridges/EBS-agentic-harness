from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .agent import Agent


@dataclass
class Node:
    """A single agent invocation within a Workflow graph.

    depends_on names the upstream nodes whose outputs this node consumes:
    - no dependencies: the node receives the workflow's initial_input.
    - one dependency: the node receives that node's output directly.
    - multiple dependencies: the node receives {node_name: output, ...}.
    input_map, when given, overrides that default; it receives
    (outputs_so_far, initial_input) and returns this node's input.
    condition, when given, receives the same arguments; returning False
    skips this node (and, transitively, anything depending on it).
    """

    agent: Agent
    depends_on: tuple[str, ...] = ()
    input_map: Callable[[dict[str, Any], Any], Any] | None = None
    condition: Callable[[dict[str, Any], Any], bool] | None = None

    @property
    def name(self) -> str:
        return self.agent.name


@dataclass
class Workflow:
    """A directed acyclic graph of agent nodes.

    Because a node may only depend on names already present in the graph,
    every Workflow is a DAG by construction — no cycle check is needed.

    name is purely descriptive: it labels the run for observers and artifact
    handlers, which report on and store per workflow, not per node.
    """

    nodes: dict[str, Node] = field(default_factory=dict)
    name: str = "workflow"

    def add(
        self,
        agent: Agent,
        *,
        depends_on: str | list[str] | tuple[str, ...] | None = None,
        input_map: Callable[[dict[str, Any], Any], Any] | None = None,
        condition: Callable[[dict[str, Any], Any], bool] | None = None,
    ) -> Workflow:
        if agent.name in self.nodes:
            raise ValueError(f"duplicate node name: {agent.name!r}")

        if depends_on is None:
            deps: tuple[str, ...] = ()
        elif isinstance(depends_on, str):
            deps = (depends_on,)
        else:
            deps = tuple(depends_on)

        for dep in deps:
            if dep not in self.nodes:
                raise ValueError(f"node {agent.name!r} depends on unknown node {dep!r}")

        self.nodes[agent.name] = Node(
            agent=agent, depends_on=deps, input_map=input_map, condition=condition
        )
        return self
