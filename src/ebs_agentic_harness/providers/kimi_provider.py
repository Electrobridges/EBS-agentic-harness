from __future__ import annotations

from ._openai_compat import OpenAICompatibleProvider


class KimiProvider(OpenAICompatibleProvider):
    """Wraps Moonshot AI's Kimi models via their OpenAI-compatible endpoint.

    Moonshot AI is the company; Kimi is the product/model line, which is
    what most users know it by -- hence the class name. Their own docs use
    MOONSHOT_API_KEY. Use base_url to switch to the mainland China endpoint
    (https://api.moonshot.cn/v1) if needed.
    """

    default_base_url = "https://api.moonshot.ai/v1"
    api_key_env_var = "MOONSHOT_API_KEY"
    pip_extra = "kimi"
