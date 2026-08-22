from __future__ import annotations

import json

from .base import Message, ToolCall, ToolSpec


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
