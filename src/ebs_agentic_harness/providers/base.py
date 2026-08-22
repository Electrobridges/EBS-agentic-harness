from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Literal


@dataclass(frozen=True)
class ToolSpec:
    """A tool definition a Provider can offer to the model, vendor-neutral."""

    name: str
    description: str
    input_schema: dict


@dataclass(frozen=True)
class ToolCall:
    """A single tool invocation the model asked for."""

    id: str
    name: str
    arguments: dict  # already parsed to a dict, never a raw JSON string


@dataclass(frozen=True)
class ToolResult:
    """The outcome of running one ToolCall, to send back to the model."""

    call_id: str
    content: str
    is_error: bool = False


@dataclass(frozen=True)
class Message:
    role: Literal["user", "assistant"]
    content: str = ""
    # New fields default empty so existing Message(role=..., content=...) construction
    # is unaffected. tool_calls: an assistant message requesting tool invocations.
    # tool_results: a "user" message carrying the outcomes of those invocations back
    # to the model -- this follows Anthropic's convention (tool results as blocks in
    # a user-role message) since it's the more general of the two vendor shapes; the
    # OpenAI/MiniMax adapter expands it into the one-message-per-result shape they need.
    tool_calls: tuple[ToolCall, ...] = ()
    tool_results: tuple[ToolResult, ...] = ()


@dataclass(frozen=True)
class Conversation:
    """A vendor-neutral message history that can flow along a Workflow edge.

    Because it's neutral, a Conversation started by a node backed by one
    provider can be handed whole to a node backed by a different one, which
    continues it -- the multi-vendor promise applied to history, not just
    the latest message.
    """

    messages: tuple[Message, ...] = ()
    system: str | None = None

    def with_message(self, message: Message) -> Conversation:
        return replace(self, messages=(*self.messages, message))


class Provider(ABC):
    """A uniform interface over one vendor's chat/completion API.

    Each concrete Provider hides that vendor's SDK, auth, and request/response
    shape behind complete(), so a Workflow can mix agents backed by different
    companies (Anthropic, OpenAI, MiniMax, ...) without the orchestrator or
    other agents caring which one any given node uses.
    """

    def __init__(self, model: str) -> None:
        self.model = model

    @abstractmethod
    def complete(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        tools: list[ToolSpec] | None = None,
    ) -> Message:
        """Send messages to the provider and return the assistant's reply.

        tools is None unless the caller (ToolAgent) actually configured tools --
        ModelAgent never passes it, so a third-party Provider subclass written
        against the pre-tool-use signature keeps working in any workflow that
        doesn't use tools.
        """
        raise NotImplementedError
