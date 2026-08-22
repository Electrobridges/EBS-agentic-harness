import pytest

from ebs_agentic_harness import Conversation, Message, ModelAgent, Provider


class FakeProvider(Provider):
    def complete(self, messages, *, system=None):
        prefix = f"[{system}] " if system else ""
        return Message(role="assistant", content=f"{prefix}echo:{messages[-1].content}")


def test_model_agent_delegates_to_provider():
    agent = ModelAgent(FakeProvider(model="fake"), name="echo")

    assert agent.run("hola") == "echo:hola"


def test_model_agent_passes_system_prompt_through():
    agent = ModelAgent(FakeProvider(model="fake"), system="be brief", name="echo")

    assert agent.run("hola") == "[be brief] echo:hola"


def test_emit_text_matches_prior_behavior_for_plain_string_input():
    agent = ModelAgent(FakeProvider(model="fake"), name="echo", emit="text")

    result = agent.run("hola")

    assert result == "echo:hola"
    assert isinstance(result, str)


def test_emit_conversation_appends_the_assistant_turn():
    agent = ModelAgent(
        FakeProvider(model="fake"), system="be brief", name="echo", emit="conversation"
    )

    convo = agent.run("hola")

    assert isinstance(convo, Conversation)
    assert convo.system == "be brief"
    assert [m.content for m in convo.messages] == ["hola", "[be brief] echo:hola"]
    assert convo.messages[-1].role == "assistant"


def test_full_conversation_input_is_sent_whole_to_the_provider():
    captured = {}

    class CapturingProvider(Provider):
        def complete(self, messages, *, system=None):
            captured["messages"] = list(messages)
            captured["system"] = system
            return Message(role="assistant", content="ok")

    convo = Conversation(
        messages=(
            Message(role="user", content="uno"),
            Message(role="assistant", content="dos"),
            Message(role="user", content="tres"),
        ),
        system="contexto propio",
    )
    agent = ModelAgent(CapturingProvider(model="fake"), system="ignorado", name="echo")

    agent.run(convo)

    assert [m.content for m in captured["messages"]] == ["uno", "dos", "tres"]
    assert captured["system"] == "contexto propio"


def test_chaining_two_model_agents_from_different_providers_preserves_history():
    class OtherFakeProvider(Provider):
        def complete(self, messages, *, system=None):
            return Message(role="assistant", content=f"translated:{messages[-1].content}")

    claude_like = ModelAgent(
        FakeProvider(model="fake-a"), system="resume", name="a", emit="conversation"
    )
    minimax_like = ModelAgent(OtherFakeProvider(model="fake-b"), name="b", emit="conversation")

    convo_after_a = claude_like.run("hola")
    convo_after_b = minimax_like.run(convo_after_a)

    assert [m.content for m in convo_after_b.messages] == [
        "hola",
        "[resume] echo:hola",
        "translated:[resume] echo:hola",
    ]
    assert convo_after_b.system == "resume"


def test_invalid_emit_value_rejected():
    with pytest.raises(ValueError):
        ModelAgent(FakeProvider(model="fake"), emit="json")
