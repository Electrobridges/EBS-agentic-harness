from __future__ import annotations

from typing import Any

from .agent import Agent
from .artifacts import split_output
from .observability import emit_progress
from .providers.base import Conversation, Message, Provider


def _as_conversation(task: Any, *, default_system: str | None) -> Conversation:
    # An upstream node that emitted artifacts hands down an AgentOutput; the
    # model only ever wants the value, not the file catalogue wrapped around it.
    task = split_output(task)[0]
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

    def _report_truncation(self, reply: Message) -> None:
        """Announce a reply the token budget cut off; no-op when it wasn't.

        Reported rather than raised: a truncated answer is often still usable,
        and raising would change what every existing workflow returns. But it
        must not be *invisible* -- a reasoning model that spends its whole
        budget on <think> returns an empty string that looks like a working
        call with nothing to say.

        Lives here rather than inline in run() because ToolAgent overrides
        run(): inlined, every reply on the tool-loop path went unreported,
        which is precisely the silent-empty-answer case this exists for.
        """
        if not reply.truncated:
            return
        emit_progress(
            "truncated",
            {
                "stop_reason": reply.stop_reason,
                "content_chars": len(reply.content),
                "output_tokens": None if reply.usage is None else reply.usage.output_tokens,
            },
        )

    def run(self, task: Any) -> str | Conversation:
        convo = _as_conversation(task, default_system=self.system)
        reply = self.provider.complete(list(convo.messages), system=convo.system)
        self._report_truncation(reply)
        if self.emit == "conversation":
            return convo.with_message(reply)
        return reply.content
