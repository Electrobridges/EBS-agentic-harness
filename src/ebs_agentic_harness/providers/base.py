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


# Neutral stop reasons, following Anthropic's vocabulary because it is the more
# explicit of the two wire formats. OpenAI's finish_reason values map onto it.
# Anthropic's own guidance is to branch on this *before* trusting the content:
# https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons
STOP_REASONS = ("end_turn", "max_tokens", "tool_use", "stop_sequence", "content_filter")


@dataclass(frozen=True)
class Usage:
    """Token accounting for one or more model calls.

    Vendors report the same three numbers under different names (OpenAI:
    prompt/completion_tokens, Anthropic: input/output_tokens), so the adapters
    normalize into this. Kept addable because the interesting number is almost
    never one call: it is a node that looped, or a whole workflow.

    requests counts the calls behind the numbers -- four cheap retries and one
    expensive call are not the same bill, and averaging hides that.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    requests: int = 1

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: Usage) -> Usage:
        if not isinstance(other, Usage):
            return NotImplemented
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            requests=self.requests + other.requests,
        )

    def __radd__(self, other: Usage | int) -> Usage:
        # sum() starts from 0, and summing a node's calls (or a run's nodes) is
        # exactly what callers want to do with these.
        if other == 0:
            return self
        return self.__add__(other)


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
    # Why the model stopped, normalized to STOP_REASONS, and what the call cost.
    # Both default to None so a Provider written before they existed -- or a
    # vendor that reports neither -- keeps building Messages exactly as before.
    stop_reason: str | None = None
    usage: Usage | None = None

    @property
    def truncated(self) -> bool:
        """True when the model was cut off mid-answer by the token budget."""
        return self.stop_reason == "max_tokens"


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
