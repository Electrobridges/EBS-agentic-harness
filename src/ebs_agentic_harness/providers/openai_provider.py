from __future__ import annotations

import os

from ._openai_compat import from_openai_message, to_openai_messages, to_openai_tools
from .base import Message, Provider, ToolSpec

try:
    import openai
except ImportError:
    openai = None


class OpenAIProvider(Provider):
    """Wraps OpenAI's Chat Completions API

    (https://platform.openai.com/docs/api-reference/chat).
    """

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        max_retries: int = 3,
        timeout: float | None = 60.0,
    ) -> None:
        super().__init__(model)
        if openai is None:
            raise ImportError(
                "OpenAIProvider requires the 'openai' package: pip install -e '.[openai]'"
            )
        self._client = openai.OpenAI(
            api_key=api_key or os.environ.get("OPENAI_API_KEY"),
            max_retries=max_retries,
            timeout=timeout,
        )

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
        openai_tools = to_openai_tools(tools)
        if openai_tools:
            kwargs["tools"] = openai_tools

        response = self._client.chat.completions.create(**kwargs)
        return from_openai_message(response.choices[0].message)
