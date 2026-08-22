import pytest

from ebs_agentic_harness import Agent, LoopAgent, Orchestrator, Workflow


class CountingAgent(Agent):
    """Returns an incrementing counter each call, regardless of input."""

    def __init__(self, name="counter"):
        super().__init__(name=name)
        self.calls = 0

    def run(self, task):
        self.calls += 1
        return self.calls


def test_loop_agent_converges_on_second_iteration():
    inner = Workflow().add(CountingAgent(name="counter"))
    loop = LoopAgent(
        inner,
        until=lambda outputs, current: outputs["counter"] >= 2,
        max_iterations=5,
        name="loop",
    )

    result = loop.run("go")

    assert result["counter"] == 2


def test_loop_agent_raises_when_it_never_converges():
    inner = Workflow().add(CountingAgent(name="counter"))
    loop = LoopAgent(
        inner,
        until=lambda outputs, current: False,
        max_iterations=3,
        name="loop",
    )

    with pytest.raises(RuntimeError, match="did not converge"):
        loop.run("go")


def test_loop_agent_feedback_transforms_input_between_iterations():
    seen_inputs = []

    class RecordingAgent(Agent):
        def run(self, task):
            seen_inputs.append(task)
            return task

    inner = Workflow().add(RecordingAgent(name="echo"))
    loop = LoopAgent(
        inner,
        until=lambda outputs, current: outputs["echo"] >= 3,
        feedback=lambda outputs, current: outputs["echo"] + 1,
        max_iterations=5,
        name="loop",
    )

    result = loop.run(1)

    assert seen_inputs == [1, 2, 3]
    assert result["echo"] == 3


def test_loop_agent_nested_in_a_parent_workflow_behaves_as_a_normal_node():
    inner = Workflow().add(CountingAgent(name="counter"))
    loop = LoopAgent(
        inner,
        until=lambda outputs, current: outputs["counter"] >= 2,
        max_iterations=5,
        name="loop_node",
    )
    parent = Workflow().add(loop)

    result = Orchestrator().run(parent, initial_input="go")

    assert result.outputs["loop_node"] == {"counter": 2}
