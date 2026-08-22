from __future__ import annotations

from typing import Any

from .agent import Agent
from .providers.base import Conversation, Message, Provider


def _as_conversation(task: Any, *, default_system: str | None) -> Conversation:
    if isinstance(task, Conversation):
        return task
    if isinstance(task, list) and all(isinstance(item, Message) for item in task):
        return Conversation(messages=tuple(task), system=default_system)
    if isinstance(task, Message):
        return Conversation(messages=(task,), system=default_system)
    return Conversation(messages=(Message(role="user", content=str(task)),), system=default_system)


class ModelAgent(Agent):
    """An Agent whose run() delegates to an LLM Provider.

    This is the bridge between the provider-agnostic Workflow graph and any
    concrete vendor SDK: a ModelAgent backed by AnthropicProvider and one
    backed by MiniMaxProvider are interchangeable graph nodes.

    task can be a plain value (wrapped as a single user Message, same as
    before), a Message, a list[Message], or a full Conversation -- in which
    case it's used as-is, including its own system prompt. emit="text"
    (default) returns the reply text, matching prior behavior exactly;
    emit="conversation" returns the Conversation with the reply appended, so
    a downstream node (any provider) can continue the same exchange.
    """

    def __init__(
        self,
        provider: Provider,
        *,
        system: str | None = None,
        name: str | None = None,
        emit: str = "text",
    ) -> None:
        super().__init__(name=name)
        if emit not in ("text", "conversation"):
            raise ValueError(f"emit must be 'text' or 'conversation', got {emit!r}")
        self.provider = provider
        self.system = system
        self.emit = emit

    def run(self, task: Any) -> str | Conversation:
        convo = _as_conversation(task, default_system=self.system)
        reply = self.provider.complete(list(convo.messages), system=convo.system)
        if self.emit == "conversation":
            return convo.with_message(reply)
        return reply.content
