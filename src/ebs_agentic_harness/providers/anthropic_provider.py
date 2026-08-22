from __future__ import annotations

import os

from ..observability import emit_usage
from .base import Message, Provider, ToolCall, ToolSpec, Usage

try:
    import anthropic
except ImportError:
    anthropic = None


def _to_anthropic_messages(messages: list[Message]) -> list[dict]:
    result = []
    for message in messages:
        if message.tool_results:
            result.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": tr.call_id,
                            "content": tr.content,
                            **({"is_error": True} if tr.is_error else {}),
                        }
                        for tr in message.tool_results
                    ],
                }
            )
            continue

        if message.tool_calls:
            blocks: list[dict] = []
            if message.content:
                blocks.append({"type": "text", "text": message.content})
            blocks.extend(
                {"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments}
                for call in message.tool_calls
            )
            result.append({"role": message.role, "content": blocks})
            continue

        result.append({"role": message.role, "content": message.content})
    return result


def _usage_from_anthropic(response) -> Usage | None:
    raw = getattr(response, "usage", None)
    if raw is None:
        return None
    return Usage(
        input_tokens=getattr(raw, "input_tokens", 0) or 0,
        output_tokens=getattr(raw, "output_tokens", 0) or 0,
    )


def _from_anthropic_response(response) -> Message:
    text = "".join(block.text for block in response.content if block.type == "text")
    tool_calls = tuple(
        ToolCall(id=block.id, name=block.name, arguments=block.input)
        for block in response.content
        if block.type == "tool_use"
    )
    # Anthropic's stop_reason vocabulary is the neutral one, so it passes straight
    # through; the OpenAI adapter is the side that has to translate.
    return Message(
        role="assistant",
        content=text,
        tool_calls=tool_calls,
        stop_reason=getattr(response, "stop_reason", None),
        usage=_usage_from_anthropic(response),
    )


class AnthropicProvider(Provider):
    """Wraps Anthropic's Messages API (https://docs.anthropic.com/en/api/messages)."""

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        max_tokens: int = 1024,
        max_retries: int = 3,
        timeout: float | None = 60.0,
    ) -> None:
        super().__init__(model)
        if anthropic is None:
            raise ImportError(
                "AnthropicProvider requires the 'anthropic' package: "
                "pip install -e '.[anthropic]'"
            )
        self._client = anthropic.Anthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"),
            max_retries=max_retries,
            timeout=timeout,
        )
        self.max_tokens = max_tokens

    def complete(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        tools: list[ToolSpec] | None = None,
    ) -> Message:
        kwargs: dict = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": _to_anthropic_messages(messages),
        }
        if system is not None:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.input_schema}
                for t in tools
            ]

        response = self._client.messages.create(**kwargs)
        reply = _from_anthropic_response(response)
        if reply.usage is not None:
            emit_usage(reply.usage)
        return reply
