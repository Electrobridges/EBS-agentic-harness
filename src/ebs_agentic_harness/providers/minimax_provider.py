from __future__ import annotations

import os
import re
from dataclasses import replace

from ._openai_compat import from_openai_message, to_openai_messages, to_openai_tools
from .base import Message, Provider, ToolSpec

try:
    import openai
except ImportError:
    openai = None

DEFAULT_BASE_URL = "https://api.minimax.io/v1"

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


class MiniMaxProvider(Provider):
    """Wraps MiniMax's chat completions endpoint.

    MiniMax has no first-party Python SDK; its own docs instruct pointing the
    `openai` SDK at MiniMax's OpenAI-compatible base URL instead
    (https://platform.minimax.io). Use base_url to switch to the mainland
    China endpoint (https://api.minimaxi.com/v1) if needed.

    Reasoning models like MiniMax-M3 inline their chain-of-thought in the
    response content as a `<think>...</think>` block rather than exposing it
    as a separate field -- set include_reasoning=True to keep that block
    (e.g. to inspect the model's reasoning); it's stripped by default so
    downstream agents only see the final answer.
    """

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        include_reasoning: bool = False,
        max_tokens: int | None = None,
        max_retries: int = 3,
        timeout: float | None = 60.0,
    ) -> None:
        super().__init__(model)
        if openai is None:
            raise ImportError(
                "MiniMaxProvider requires the 'openai' package: pip install -e '.[minimax]'"
            )
        self._client = openai.OpenAI(
            api_key=api_key or os.environ.get("MINIMAX_API_KEY"),
            base_url=base_url,
            max_retries=max_retries,
            timeout=timeout,
        )
        self.include_reasoning = include_reasoning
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
            "messages": to_openai_messages(messages, system=system),
        }
        if self.max_tokens is not None:
            kwargs["max_tokens"] = self.max_tokens
        openai_tools = to_openai_tools(tools)
        if openai_tools:
            kwargs["tools"] = openai_tools

        response = self._client.chat.completions.create(**kwargs)
        reply = from_openai_message(response.choices[0].message)
        if not self.include_reasoning:
            # Strip only the reasoning text; leave any tool_calls untouched.
            reply = replace(reply, content=_THINK_BLOCK_RE.sub("", reply.content).strip())
        return reply
