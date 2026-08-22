import pytest

from ebs_agentic_harness import (
    Conversation,
    Message,
    Provider,
    ToolAgent,
    ToolCall,
    ToolResult,
    ToolSpec,
)


class ScriptedProvider(Provider):
    """Returns one scripted reply per call to complete(), in order."""

    def __init__(self, replies):
        super().__init__(model="scripted")
        self.replies = list(replies)
        self.calls = []

    def complete(self, messages, *, system=None, tools=None):
        self.calls.append({"messages": list(messages), "system": system, "tools": tools})
        return self.replies.pop(0)


def test_tool_agent_round_trip_executes_tool_and_sends_result_back():
    tool_call = ToolCall(id="call_1", name="add", arguments={"a": 2, "b": 3})
    provider = ScriptedProvider(
        [
            Message(role="assistant", tool_calls=(tool_call,)),
            Message(role="assistant", content="el resultado es 5"),
        ]
    )
    agent = ToolAgent(
        provider,
        tools={"add": lambda a, b: a + b},
        specs=[ToolSpec(name="add", description="suma dos numeros", input_schema={"type": "object"})],
        name="calculator",
    )

    result = agent.run("cuanto es 2 + 3?")

    assert result == "el resultado es 5"
    assert len(provider.calls) == 2
    second_call_messages = provider.calls[1]["messages"]
    assert second_call_messages[-1].tool_results == (ToolResult(call_id="call_1", content="5"),)
    assert provider.calls[0]["tools"] == provider.calls[1]["tools"]


def test_tool_agent_captures_tool_exception_as_error_result_and_continues():
    tool_call = ToolCall(id="call_1", name="divide", arguments={"a": 1, "b": 0})

    def boom(a, b):
        raise ZeroDivisionError("division by zero")

    provider = ScriptedProvider(
        [
            Message(role="assistant", tool_calls=(tool_call,)),
            Message(role="assistant", content="no se puede dividir por cero"),
        ]
    )
    agent = ToolAgent(
        provider,
        tools={"divide": boom},
        specs=[ToolSpec(name="divide", description="divide dos numeros", input_schema={"type": "object"})],
        name="calculator",
    )

    result = agent.run("cuanto es 1 / 0?")

    assert result == "no se puede dividir por cero"
    error_result = provider.calls[1]["messages"][-1].tool_results[0]
    assert error_result.is_error is True
    assert "division by zero" in error_result.content


def test_tool_agent_reports_a_clear_error_for_an_unknown_tool_name():
    tool_call = ToolCall(id="call_1", name="not_registered", arguments={})
    provider = ScriptedProvider(
        [
            Message(role="assistant", tool_calls=(tool_call,)),
            Message(role="assistant", content="listo"),
        ]
    )
    agent = ToolAgent(provider, tools={}, specs=[], name="agent")

    agent.run("hazlo")

    error_result = provider.calls[1]["messages"][-1].tool_results[0]
    assert error_result.is_error is True
    assert "not_registered" in error_result.content


def test_tool_agent_raises_after_exhausting_max_iterations():
    tool_call = ToolCall(id="call_1", name="noop", arguments={})
    provider = ScriptedProvider(
        [Message(role="assistant", tool_calls=(tool_call,)) for _ in range(5)]
    )
    agent = ToolAgent(
        provider,
        tools={"noop": lambda: "ok"},
        specs=[ToolSpec(name="noop", description="no-op", input_schema={"type": "object"})],
        name="looper",
        max_iterations=3,
    )

    with pytest.raises(RuntimeError, match="exhausted"):
        agent.run("hazlo")

    assert len(provider.calls) == 3


def test_tool_agent_emit_conversation_returns_full_history():
    tool_call = ToolCall(id="call_1", name="add", arguments={"a": 1, "b": 1})
    provider = ScriptedProvider(
        [
            Message(role="assistant", tool_calls=(tool_call,)),
            Message(role="assistant", content="2"),
        ]
    )
    agent = ToolAgent(
        provider,
        tools={"add": lambda a, b: a + b},
        specs=[ToolSpec(name="add", description="suma", input_schema={"type": "object"})],
        name="calculator",
        emit="conversation",
    )

    convo = agent.run("1+1?")

    assert isinstance(convo, Conversation)
    assert convo.messages[-1].content == "2"
