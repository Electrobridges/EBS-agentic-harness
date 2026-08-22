from __future__ import annotations

from ._openai_compat import OpenAICompatibleProvider


class QwenProvider(OpenAICompatibleProvider):
    """Wraps Alibaba Cloud's Qwen models via DashScope's OpenAI-compatible
    ("compatible-mode") endpoint.

    Alibaba Cloud's DashScope is the platform; Qwen is the model line, which
    is what most users know it by -- hence the class name. Their own docs
    use DASHSCOPE_API_KEY. The default base_url is DashScope's international
    endpoint; pass base_url= to point at a region-specific one instead.
    """

    default_base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    api_key_env_var = "DASHSCOPE_API_KEY"
    pip_extra = "qwen"
