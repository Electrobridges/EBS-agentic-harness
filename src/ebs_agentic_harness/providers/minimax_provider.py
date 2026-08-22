from __future__ import annotations

import re
from dataclasses import replace

from ._openai_compat import OpenAICompatibleProvider
from .base import Message, ToolSpec

DEFAULT_BASE_URL = "https://api.minimax.io/v1"

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


class MiniMaxProvider(OpenAICompatibleProvider):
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

    default_base_url = DEFAULT_BASE_URL
    api_key_env_var = "MINIMAX_API_KEY"
    pip_extra = "minimax"

    def __init__(self, model: str, *, include_reasoning: bool = False, **kwargs) -> None:
        super().__init__(model, **kwargs)
        self.include_reasoning = include_reasoning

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
        reply = self._reply_from(response)
        if not self.include_reasoning:
            # Strip only the reasoning text; leave tool_calls, stop_reason and
            # usage untouched -- a reply stripped down to "" because the whole
            # budget went to <think> is only diagnosable from stop_reason.
            reply = replace(reply, content=_THINK_BLOCK_RE.sub("", reply.content).strip())
        return reply
