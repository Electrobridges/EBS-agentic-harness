from __future__ import annotations

from ._openai_compat import OpenAICompatibleProvider


class GroqProvider(OpenAICompatibleProvider):
    """Wraps Groq's OpenAI-compatible endpoint.

    Groq isn't a model vendor itself -- it's fast inference hardware (LPUs)
    hosting open models (Llama, Mixtral, Kimi, ...), which is its main draw
    as a node in a Workflow: same interchangeable-node story as every other
    provider here, just with a speed tradeoff instead of a vendor one.
    """

    default_base_url = "https://api.groq.com/openai/v1"
    api_key_env_var = "GROQ_API_KEY"
    pip_extra = "groq"
