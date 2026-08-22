from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class Agent(ABC):
    """A single unit of work that can be run as a step in a Workflow."""

    def __init__(self, name: str | None = None) -> None:
        self.name = name or self.__class__.__name__

    @abstractmethod
    def run(self, task: Any) -> Any:
        """Execute the agent against a task and return its result."""
        raise NotImplementedError
