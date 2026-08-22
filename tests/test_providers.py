import os
from types import SimpleNamespace

import anthropic
import openai
import pytest

from ebs_agentic_harness import Message
from ebs_agentic_harness.providers import (
    AnthropicProvider,
    DeepSeekProvider,
    GroqProvider,
    KimiProvider,
    MiniMaxProvider,
    OpenAIProvider,
    QwenProvider,
    ToolCall,
    ToolResult,
    ToolSpec,
    Usage,
)
from ebs_agentic_harness.providers._env import load_env_file


def test_anthropic_provider_passes_max_retries_and_timeout_to_client(monkeypatch):
    captured = {}
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kwargs: captured.update(kwargs))

    AnthropicProvider(model="claude-sonnet-5", api_key="k", max_retries=5, timeout=12.0)

    assert captured["max_retries"] == 5
    assert captured["timeout"] == 12.0


def test_openai_provider_passes_max_retries_and_timeout_to_client(monkeypatch):
    captured = {}
    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: captured.update(kwargs))

    OpenAIProvider(model="gpt-5", api_key="k", max_retries=5, timeout=12.0)

    assert captured["max_retries"] == 5
    assert captured["timeout"] == 12.0


def test_minimax_provider_passes_max_retries_and_timeout_to_client(monkeypatch):
    captured = {}
    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: captured.update(kwargs))

    MiniMaxProvider(model="MiniMax-M3", api_key="k", max_retries=5, timeout=12.0)

    assert captured["max_retries"] == 5
    assert captured["timeout"] == 12.0


def test_anthropic_provider_sends_expected_request_and_parses_response(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    provider = AnthropicProvider(model="claude-sonnet-5")
    captured = {}

    def fake_create(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="hola")])

    monkeypatch.setattr(provider._client.messages, "create", fake_create)

    reply = provider.complete([Message(role="user", content="hi")], system="be brief")

    assert reply.content == "hola"
    assert captured == {
        "model": "claude-sonnet-5",
        "max_tokens": 1024,
        "system": "be brief",
        "messages": [{"role": "user", "content": "hi"}],
    }


def test_anthropic_provider_omits_system_when_not_given(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    provider = AnthropicProvider(model="claude-sonnet-5")
    captured = {}

    def fake_create(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(content=[])

    monkeypatch.setattr(provider._client.messages, "create", fake_create)

    provider.complete([Message(role="user", content="hi")])

    assert "system" not in captured


def test_anthropic_provider_sends_tools_in_anthropic_shape(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    provider = AnthropicProvider(model="claude-sonnet-5")
    captured = {}

    def fake_create(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="ok")])

    monkeypatch.setattr(provider._client.messages, "create", fake_create)
    spec = ToolSpec(
        name="get_weather",
        description="Get the weather",
        input_schema={"type": "object", "properties": {"city": {"type": "string"}}},
    )

    provider.complete([Message(role="user", content="hi")], tools=[spec])

    assert captured["tools"] == [
        {"name": "get_weather", "description": "Get the weather", "input_schema": spec.input_schema}
    ]


def test_anthropic_provider_parses_tool_use_blocks_into_tool_calls(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    provider = AnthropicProvider(model="claude-sonnet-5")

    def fake_create(**kwargs):
        return SimpleNamespace(
            content=[
                SimpleNamespace(type="text", text="dejame revisar"),
                SimpleNamespace(type="tool_use", id="call_1", name="get_weather", input={"city": "Lima"}),
            ]
        )

    monkeypatch.setattr(provider._client.messages, "create", fake_create)

    reply = provider.complete([Message(role="user", content="clima en Lima?")])

    assert reply.content == "dejame revisar"
    assert reply.tool_calls == (ToolCall(id="call_1", name="get_weather", arguments={"city": "Lima"}),)


def test_anthropic_provider_sends_tool_results_as_user_message_blocks(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    provider = AnthropicProvider(model="claude-sonnet-5")
    captured = {}

    def fake_create(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="ok")])

    monkeypatch.setattr(provider._client.messages, "create", fake_create)

    messages = [
        Message(role="user", content="clima en Lima?"),
        Message(
            role="assistant",
            tool_calls=(ToolCall(id="call_1", name="get_weather", arguments={"city": "Lima"}),),
        ),
        Message(role="user", tool_results=(ToolResult(call_id="call_1", content="22C, soleado"),)),
    ]

    provider.complete(messages)

    assert captured["messages"][1] == {
        "role": "assistant",
        "content": [
            {"type": "tool_use", "id": "call_1", "name": "get_weather", "input": {"city": "Lima"}}
        ],
    }
    assert captured["messages"][2] == {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "22C, soleado"}],
    }


def _fake_openai_response(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def test_openai_provider_sends_expected_request_and_parses_response(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    provider = OpenAIProvider(model="gpt-5")
    captured = {}

    def fake_create(**kwargs):
        captured.update(kwargs)
        return _fake_openai_response("hola")

    monkeypatch.setattr(provider._client.chat.completions, "create", fake_create)

    reply = provider.complete([Message(role="user", content="hi")], system="be brief")

    assert reply.content == "hola"
    assert captured == {
        "model": "gpt-5",
        "messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hi"},
        ],
    }


def test_openai_provider_handles_null_content_from_tool_calls(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    provider = OpenAIProvider(model="gpt-5")
    monkeypatch.setattr(
        provider._client.chat.completions,
        "create",
        lambda **kwargs: _fake_openai_response(None),
    )

    reply = provider.complete([Message(role="user", content="hi")])

    assert reply.content == ""


def test_openai_provider_sends_tools_in_openai_function_shape(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    provider = OpenAIProvider(model="gpt-5")
    captured = {}
    monkeypatch.setattr(
        provider._client.chat.completions,
        "create",
        lambda **kwargs: captured.update(kwargs) or _fake_openai_response("ok"),
    )
    spec = ToolSpec(name="get_weather", description="Get the weather", input_schema={"type": "object"})

    provider.complete([Message(role="user", content="hi")], tools=[spec])

    assert captured["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather",
                "parameters": {"type": "object"},
            },
        }
    ]


def test_openai_provider_parses_tool_calls_and_json_arguments(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    provider = OpenAIProvider(model="gpt-5")
    fake_call = SimpleNamespace(
        id="call_1", function=SimpleNamespace(name="get_weather", arguments='{"city": "Lima"}')
    )
    fake_message = SimpleNamespace(content=None, tool_calls=[fake_call])
    monkeypatch.setattr(
        provider._client.chat.completions,
        "create",
        lambda **kwargs: SimpleNamespace(choices=[SimpleNamespace(message=fake_message)]),
    )

    reply = provider.complete([Message(role="user", content="clima en Lima?")])

    assert reply.content == ""
    assert reply.tool_calls == (ToolCall(id="call_1", name="get_weather", arguments={"city": "Lima"}),)


def test_openai_provider_sends_tool_results_as_one_tool_message_per_result(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    provider = OpenAIProvider(model="gpt-5")
    captured = {}
    monkeypatch.setattr(
        provider._client.chat.completions,
        "create",
        lambda **kwargs: captured.update(kwargs) or _fake_openai_response("ok"),
    )

    messages = [
        Message(role="user", content="clima en Lima?"),
        Message(
            role="assistant",
            tool_calls=(ToolCall(id="call_1", name="get_weather", arguments={"city": "Lima"}),),
        ),
        Message(role="user", tool_results=(ToolResult(call_id="call_1", content="22C"),)),
    ]

    provider.complete(messages)

    assert captured["messages"][1] == {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Lima"}'},
            }
        ],
    }
    assert captured["messages"][2] == {"role": "tool", "tool_call_id": "call_1", "content": "22C"}


def test_minimax_provider_targets_minimax_base_url_via_openai_sdk(monkeypatch):
    monkeypatch.setenv("MINIMAX_API_KEY", "test-key")
    provider = MiniMaxProvider(model="MiniMax-M3")

    assert str(provider._client.base_url).startswith("https://api.minimax.io")

    captured = {}

    def fake_create(**kwargs):
        captured.update(kwargs)
        return _fake_openai_response("hola")

    monkeypatch.setattr(provider._client.chat.completions, "create", fake_create)

    reply = provider.complete([Message(role="user", content="hi")])

    assert reply.content == "hola"
    assert captured == {"model": "MiniMax-M3", "messages": [{"role": "user", "content": "hi"}]}


def test_minimax_provider_strips_think_block_by_default(monkeypatch):
    monkeypatch.setenv("MINIMAX_API_KEY", "test-key")
    provider = MiniMaxProvider(model="MiniMax-M3")
    monkeypatch.setattr(
        provider._client.chat.completions,
        "create",
        lambda **kwargs: _fake_openai_response("<think>algo de razonamiento</think>\n\nhola"),
    )

    reply = provider.complete([Message(role="user", content="hi")])

    assert reply.content == "hola"


def test_minimax_provider_keeps_think_block_when_include_reasoning(monkeypatch):
    monkeypatch.setenv("MINIMAX_API_KEY", "test-key")
    provider = MiniMaxProvider(model="MiniMax-M3", include_reasoning=True)
    raw = "<think>algo de razonamiento</think>\n\nhola"
    monkeypatch.setattr(
        provider._client.chat.completions,
        "create",
        lambda **kwargs: _fake_openai_response(raw),
    )

    reply = provider.complete([Message(role="user", content="hi")])

    assert reply.content == raw


def test_minimax_provider_strips_think_but_preserves_tool_calls(monkeypatch):
    monkeypatch.setenv("MINIMAX_API_KEY", "test-key")
    provider = MiniMaxProvider(model="MiniMax-M3")
    fake_call = SimpleNamespace(
        id="call_1", function=SimpleNamespace(name="get_weather", arguments='{"city": "Lima"}')
    )
    fake_message = SimpleNamespace(content="<think>pensando...</think>\n\nok", tool_calls=[fake_call])
    monkeypatch.setattr(
        provider._client.chat.completions,
        "create",
        lambda **kwargs: SimpleNamespace(choices=[SimpleNamespace(message=fake_message)]),
    )

    reply = provider.complete([Message(role="user", content="clima en Lima?")])

    assert reply.content == "ok"
    assert reply.tool_calls == (ToolCall(id="call_1", name="get_weather", arguments={"city": "Lima"}),)


def test_minimax_provider_handles_null_content_from_tool_calls(monkeypatch):
    monkeypatch.setenv("MINIMAX_API_KEY", "test-key")
    provider = MiniMaxProvider(model="MiniMax-M3")
    monkeypatch.setattr(
        provider._client.chat.completions,
        "create",
        lambda **kwargs: _fake_openai_response(None),
    )

    reply = provider.complete([Message(role="user", content="hi")])

    assert reply.content == ""


def test_minimax_provider_passes_max_tokens_when_given(monkeypatch):
    monkeypatch.setenv("MINIMAX_API_KEY", "test-key")
    provider = MiniMaxProvider(model="MiniMax-M3", max_tokens=8000)
    captured = {}
    monkeypatch.setattr(
        provider._client.chat.completions,
        "create",
        lambda **kwargs: captured.update(kwargs) or _fake_openai_response("hola"),
    )

    provider.complete([Message(role="user", content="hi")])

    assert captured["max_tokens"] == 8000


def test_kimi_provider_targets_moonshot_base_url_and_reads_its_env_var(monkeypatch):
    monkeypatch.setenv("MOONSHOT_API_KEY", "test-key")
    provider = KimiProvider(model="kimi-k2")

    assert str(provider._client.base_url).startswith("https://api.moonshot.ai")

    captured = {}
    monkeypatch.setattr(
        provider._client.chat.completions,
        "create",
        lambda **kwargs: captured.update(kwargs) or _fake_openai_response("hola"),
    )

    reply = provider.complete([Message(role="user", content="hi")])

    assert reply.content == "hola"
    assert captured == {"model": "kimi-k2", "messages": [{"role": "user", "content": "hi"}]}


def test_qwen_provider_targets_dashscope_base_url_and_reads_its_env_var(monkeypatch):
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    provider = QwenProvider(model="qwen-plus")

    assert str(provider._client.base_url).startswith("https://dashscope.aliyuncs.com")

    monkeypatch.setattr(
        provider._client.chat.completions,
        "create",
        lambda **kwargs: _fake_openai_response("hola"),
    )

    reply = provider.complete([Message(role="user", content="hi")])

    assert reply.content == "hola"


def test_groq_provider_targets_groq_base_url_and_reads_its_env_var(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    provider = GroqProvider(model="llama-3.3-70b-versatile")

    assert str(provider._client.base_url).startswith("https://api.groq.com")

    monkeypatch.setattr(
        provider._client.chat.completions,
        "create",
        lambda **kwargs: _fake_openai_response("hola"),
    )

    reply = provider.complete([Message(role="user", content="hi")])

    assert reply.content == "hola"


def test_deepseek_provider_targets_deepseek_base_url_and_reads_its_env_var(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    provider = DeepSeekProvider(model="deepseek-chat")

    assert str(provider._client.base_url).startswith("https://api.deepseek.com")

    monkeypatch.setattr(
        provider._client.chat.completions,
        "create",
        lambda **kwargs: _fake_openai_response("hola"),
    )

    reply = provider.complete([Message(role="user", content="hi")])

    assert reply.content == "hola"


def test_deepseek_provider_hides_reasoning_content_by_default(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    provider = DeepSeekProvider(model="deepseek-reasoner")
    fake_message = SimpleNamespace(content="la respuesta final", reasoning_content="pensando paso a paso...")
    monkeypatch.setattr(
        provider._client.chat.completions,
        "create",
        lambda **kwargs: SimpleNamespace(choices=[SimpleNamespace(message=fake_message)]),
    )

    reply = provider.complete([Message(role="user", content="hi")])

    assert reply.content == "la respuesta final"


def test_deepseek_provider_prepends_reasoning_content_when_include_reasoning(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    provider = DeepSeekProvider(model="deepseek-reasoner", include_reasoning=True)
    fake_message = SimpleNamespace(content="la respuesta final", reasoning_content="pensando paso a paso...")
    monkeypatch.setattr(
        provider._client.chat.completions,
        "create",
        lambda **kwargs: SimpleNamespace(choices=[SimpleNamespace(message=fake_message)]),
    )

    reply = provider.complete([Message(role="user", content="hi")])

    assert reply.content == "<think>pensando paso a paso...</think>\n\nla respuesta final"


def test_load_env_file_populates_os_environ_from_dotenv(monkeypatch, tmp_path):
    pytest.importorskip("dotenv")
    monkeypatch.delenv("MINIMAX_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("MINIMAX_API_KEY=from-dotenv\n")

    load_env_file()

    assert os.environ["MINIMAX_API_KEY"] == "from-dotenv"


def test_load_env_file_does_not_override_existing_os_environ(monkeypatch, tmp_path):
    pytest.importorskip("dotenv")
    monkeypatch.setenv("MINIMAX_API_KEY", "from-os-env")
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("MINIMAX_API_KEY=from-dotenv\n")

    load_env_file()

    assert os.environ["MINIMAX_API_KEY"] == "from-os-env"


def test_openai_provider_reports_usage_and_normalizes_finish_reason(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    provider = OpenAIProvider(model="gpt-5")
    monkeypatch.setattr(
        provider._client.chat.completions,
        "create",
        lambda **kwargs: SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="a medias"), finish_reason="length")],
            usage=SimpleNamespace(prompt_tokens=120, completion_tokens=8),
        ),
    )

    reply = provider.complete([Message(role="user", content="hi")])

    assert reply.usage == Usage(input_tokens=120, output_tokens=8)
    assert reply.usage.total_tokens == 128
    assert reply.stop_reason == "max_tokens"
    assert reply.truncated


def test_openai_provider_leaves_usage_none_when_the_vendor_reports_none(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    provider = OpenAIProvider(model="gpt-5")
    monkeypatch.setattr(
        provider._client.chat.completions, "create", lambda **kwargs: _fake_openai_response("hola")
    )

    reply = provider.complete([Message(role="user", content="hi")])

    assert reply.usage is None
    assert reply.stop_reason is None
    assert not reply.truncated


def test_anthropic_provider_reports_usage_and_stop_reason(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    provider = AnthropicProvider(model="claude-sonnet-5")
    monkeypatch.setattr(
        provider._client.messages,
        "create",
        lambda **kwargs: SimpleNamespace(
            content=[SimpleNamespace(type="text", text="hola")],
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=40, output_tokens=5),
        ),
    )

    reply = provider.complete([Message(role="user", content="hi")])

    assert reply.usage == Usage(input_tokens=40, output_tokens=5)
    assert reply.stop_reason == "end_turn"


def test_minimax_keeps_usage_and_stop_reason_after_stripping_the_think_block(monkeypatch):
    # The reply that started this: the whole budget went to <think>, the strip
    # left "", and without stop_reason an empty answer looks like a fine call.
    monkeypatch.setenv("MINIMAX_API_KEY", "test-key")
    provider = MiniMaxProvider(model="MiniMax-M3")
    monkeypatch.setattr(
        provider._client.chat.completions,
        "create",
        lambda **kwargs: SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="<think>razonando y razonando</think>"),
                    finish_reason="length",
                )
            ],
            usage=SimpleNamespace(prompt_tokens=30, completion_tokens=16),
        ),
    )

    reply = provider.complete([Message(role="user", content="hi")])

    assert reply.content == ""
    assert reply.truncated, "an empty answer must still carry why it is empty"
    assert reply.usage == Usage(input_tokens=30, output_tokens=16)
