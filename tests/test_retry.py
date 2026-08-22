import pytest

from ebs_agentic_harness import Agent, Orchestrator, Retrying, Workflow


class FlakyAgent(Agent):
    def __init__(self, fail_times, name="flaky"):
        super().__init__(name=name)
        self.fail_times = fail_times
        self.calls = 0

    def run(self, task):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError(f"boom {self.calls}")
        return f"ok after {self.calls} calls: {task}"


def test_retrying_succeeds_after_transient_failures():
    agent = Retrying(FlakyAgent(fail_times=2), attempts=3, backoff=0)

    result = agent.run("hi")

    assert result == "ok after 3 calls: hi"


def test_retrying_raises_last_exception_after_exhausting_attempts():
    agent = Retrying(FlakyAgent(fail_times=5), attempts=3, backoff=0)

    with pytest.raises(RuntimeError, match="boom 3"):
        agent.run("hi")


def test_retrying_preserves_wrapped_agent_name():
    inner = FlakyAgent(fail_times=0, name="my_node")
    agent = Retrying(inner, attempts=3, backoff=0)

    assert agent.name == "my_node"


def test_retrying_only_retries_specified_exception_types():
    class Picky(Agent):
        def __init__(self):
            super().__init__(name="picky")
            self.calls = 0

        def run(self, task):
            self.calls += 1
            raise ValueError("not retryable")

    inner = Picky()
    agent = Retrying(inner, attempts=3, backoff=0, retry_on=(ConnectionError,))

    with pytest.raises(ValueError):
        agent.run("hi")
    assert inner.calls == 1


def test_retrying_drops_into_a_workflow_as_a_normal_node():
    inner = FlakyAgent(fail_times=1, name="flaky_node")
    workflow = Workflow().add(Retrying(inner, attempts=3, backoff=0))

    result = Orchestrator().run(workflow, initial_input="hi")

    assert result.outputs["flaky_node"] == "ok after 2 calls: hi"


def test_retrying_rejects_an_attempts_count_below_one():
    with pytest.raises(ValueError, match="attempts must be >= 1"):
        Retrying(FlakyAgent(fail_times=0), attempts=0)
