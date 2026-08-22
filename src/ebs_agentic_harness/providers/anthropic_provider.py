from __future__ import annotations

import os

from .base import Message, Provider, ToolCall, ToolSpec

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


def _from_anthropic_response(response) -> Message:
    text = "".join(block.text for block in response.content if block.type == "text")
    tool_calls = tuple(
        ToolCall(id=block.id, name=block.name, arguments=block.input)
        for block in response.content
        if block.type == "tool_use"
    )
    return Message(role="assistant", content=text, tool_calls=tool_calls)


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
        return _from_anthropic_response(response)
