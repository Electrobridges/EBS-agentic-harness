from __future__ import annotations

import json
import os

from .base import Message, Provider, ToolCall, ToolSpec

try:
    import openai
except ImportError:
    openai = None


def to_openai_messages(messages: list[Message], *, system: str | None) -> list[dict]:
    """Translate neutral Messages to the OpenAI Chat Completions shape.

    Shared by OpenAIProvider and MiniMaxProvider (MiniMax reuses the OpenAI
    SDK's request/response shape). A Message carrying tool_results expands
    into one {"role": "tool", ...} entry per result -- OpenAI needs a
    separate message per result, unlike Anthropic's single block-carrying
    message.
    """
    chat_messages = []
    if system is not None:
        chat_messages.append({"role": "system", "content": system})

    for message in messages:
        if message.tool_results:
            for result in message.tool_results:
                chat_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": result.call_id,
                        "content": result.content,
                    }
                )
            continue

        entry: dict = {"role": message.role, "content": message.content}
        if message.tool_calls:
            entry["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                }
                for call in message.tool_calls
            ]
        chat_messages.append(entry)

    return chat_messages


def to_openai_tools(tools: list[ToolSpec] | None) -> list[dict] | None:
    if not tools:
        return None
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.input_schema,
            },
        }
        for tool in tools
    ]


def from_openai_message(message) -> Message:
    """Parse an OpenAI/MiniMax response message into a neutral Message.

    Uses getattr for tool_calls since minimal test doubles (and some
    OpenAI-compatible vendors) may omit the attribute entirely rather than
    setting it to None.
    """
    raw_tool_calls = getattr(message, "tool_calls", None) or []
    tool_calls = tuple(
        ToolCall(
            id=call.id,
            name=call.function.name,
            arguments=json.loads(call.function.arguments) if call.function.arguments else {},
        )
        for call in raw_tool_calls
    )
    return Message(role="assistant", content=message.content or "", tool_calls=tool_calls)


class OpenAICompatibleProvider(Provider):
    """Base for vendors that expose an OpenAI-compatible chat completions API.

    A subclass sets three class attributes to plug the `openai` SDK into its
    own endpoint -- everything else (message/tool translation, max_tokens,
    retries/timeout) is shared here:
      - default_base_url: the vendor's OpenAI-compatible endpoint.
      - api_key_env_var: the env var name that vendor's own docs use.
      - pip_extra: this project's pyproject.toml extra that pulls in `openai`.
    """

    default_base_url: str
    api_key_env_var: str
    pip_extra: str

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        max_tokens: int | None = None,
        max_retries: int = 3,
        timeout: float | None = 60.0,
    ) -> None:
        super().__init__(model)
        if openai is None:
            raise ImportError(
                f"{type(self).__name__} requires the 'openai' package: "
                f"pip install -e '.[{self.pip_extra}]'"
            )
        self._client = openai.OpenAI(
            api_key=api_key or os.environ.get(self.api_key_env_var),
            base_url=base_url or self.default_base_url,
            max_retries=max_retries,
            timeout=timeout,
        )
        self.max_tokens = max_tokens

    def _request_kwargs(
        self,
        messages: list[Message],
        system: str | None,
        tools: list[ToolSpec] | None,
    ) -> dict:
        kwargs: dict = {"model": self.model, "messages": to_openai_messages(messages, system=system)}
        if self.max_tokens is not None:
            kwargs["max_tokens"] = self.max_tokens
        openai_tools = to_openai_tools(tools)
        if openai_tools:
            kwargs["tools"] = openai_tools
        return kwargs

    def complete(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        tools: list[ToolSpec] | None = None,
    ) -> Message:
        response = self._client.chat.completions.create(
            **self._request_kwargs(messages, system, tools)
        )
        return from_openai_message(response.choices[0].message)
