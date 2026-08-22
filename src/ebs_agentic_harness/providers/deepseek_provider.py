from __future__ import annotations

from dataclasses import replace

from ._openai_compat import OpenAICompatibleProvider, from_openai_message
from .base import Message, ToolSpec


class DeepSeekProvider(OpenAICompatibleProvider):
    """Wraps DeepSeek's chat completions endpoint (OpenAI-compatible).

    The `deepseek-reasoner` model exposes its chain-of-thought as a separate
    `reasoning_content` field on the response message, unlike MiniMax (which
    inlines it as a `<think>...</think>` block in `content`) -- so this
    provider reads a distinct field rather than regex-stripping text.
    include_reasoning=False (the default) means downstream agents only see
    the final answer; set it True to prepend the reasoning (wrapped in a
    `<think>` block, for a consistent shape with MiniMaxProvider) if you
    want to inspect it.
    """

    default_base_url = "https://api.deepseek.com/v1"
    api_key_env_var = "DEEPSEEK_API_KEY"
    pip_extra = "deepseek"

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
        message = response.choices[0].message
        reply = from_openai_message(message)
        if self.include_reasoning:
            reasoning = getattr(message, "reasoning_content", None)
            if reasoning:
                reply = replace(reply, content=f"<think>{reasoning}</think>\n\n{reply.content}")
        return reply
