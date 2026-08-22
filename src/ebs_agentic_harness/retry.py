from __future__ import annotations

import time
from typing import Any

from .agent import Agent


class Retrying(Agent):
    """Wraps another Agent and retries its run() with exponential backoff.

    For Agents that aren't LLM-backed (an internal API call, a database query)
    and so don't benefit from the SDK-level retries built into the Anthropic/
    OpenAI/MiniMax Providers (see ModelAgent) -- opt-in, doesn't touch
    Workflow or Orchestrator. Preserves the wrapped agent's name, so it drops
    into a graph exactly where the unwrapped agent would have.
    """

    def __init__(
        self,
        agent: Agent,
        *,
        attempts: int = 3,
        backoff: float = 1.0,
        retry_on: tuple[type[BaseException], ...] = (Exception,),
    ) -> None:
        super().__init__(name=agent.name)
        if attempts < 1:
            raise ValueError(f"attempts must be >= 1, got {attempts}")
        self.agent = agent
        self.attempts = attempts
        self.backoff = backoff
        self.retry_on = retry_on

    def run(self, task: Any) -> Any:
        for attempt in range(self.attempts):
            try:
                return self.agent.run(task)
            except self.retry_on:
                if attempt == self.attempts - 1:
                    raise
                time.sleep(self.backoff * (2**attempt))
