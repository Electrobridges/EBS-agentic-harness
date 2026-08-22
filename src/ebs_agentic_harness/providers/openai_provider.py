from __future__ import annotations

from ._openai_compat import OpenAICompatibleProvider


class OpenAIProvider(OpenAICompatibleProvider):
    """Wraps OpenAI's Chat Completions API
    (https://platform.openai.com/docs/api-reference/chat).
    """

    default_base_url = "https://api.openai.com/v1"
    api_key_env_var = "OPENAI_API_KEY"
    pip_extra = "openai"
