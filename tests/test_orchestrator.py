import pytest

from ebs_agentic_harness import Agent, Orchestrator, Workflow
from ebs_agentic_harness.orchestrator import WorkflowError


class UppercaseAgent(Agent):
    def run(self, task):
        return str(task).upper()


class ExclaimAgent(Agent):
    def run(self, task):
        return f"{task}!"


class JoinAgent(Agent):
    def run(self, task):
        return " + ".join(str(task[key]) for key in sorted(task))


class FailingAgent(Agent):
    def run(self, task):
        raise RuntimeError("boom")


def test_linear_chain_threads_output_between_nodes():
    workflow = Workflow().add(UppercaseAgent(name="shout")).add(
        ExclaimAgent(name="emphasize"), depends_on="shout"
    )

    result = Orchestrator().run(workflow, initial_input="hello")

    assert result.outputs["shout"] == "HELLO"
    assert result.outputs["emphasize"] == "HELLO!"
    assert result.final == "HELLO!"


def test_nodes_without_dependencies_use_workflow_input():
    workflow = Workflow().add(UppercaseAgent(name="a")).add(UppercaseAgent(name="b"))

    result = Orchestrator().run(workflow, initial_input="hi")

    assert result.outputs["a"] == "HI"
    assert result.outputs["b"] == "HI"


def test_fan_out_and_fan_in_merges_multiple_dependencies():
    workflow = (
        Workflow()
        .add(UppercaseAgent(name="upper"))
        .add(ExclaimAgent(name="loud"), depends_on="upper")
        .add(ExclaimAgent(name="quiet"), depends_on="upper")
        .add(JoinAgent(name="joined"), depends_on=["loud", "quiet"])
    )

    result = Orchestrator().run(workflow, initial_input="hi")

    assert result.outputs["joined"] == "HI! + HI!"


def test_condition_skips_node_and_its_dependents():
    workflow = (
        Workflow()
        .add(UppercaseAgent(name="upper"))
        .add(
            ExclaimAgent(name="maybe"),
            depends_on="upper",
            condition=lambda outputs, initial_input: False,
        )
        .add(ExclaimAgent(name="joined"), depends_on="maybe")
    )

    result = Orchestrator().run(workflow, initial_input="hi")

    skipped_names = {r.node_name for r in result.history if r.skipped}
    assert skipped_names == {"maybe", "joined"}
    assert "maybe" not in result.outputs
    assert "joined" not in result.outputs


def test_final_raises_when_workflow_has_multiple_terminal_nodes():
    workflow = (
        Workflow()
        .add(UppercaseAgent(name="upper"))
        .add(ExclaimAgent(name="loud"), depends_on="upper")
        .add(ExclaimAgent(name="quiet"), depends_on="upper")
    )

    result = Orchestrator().run(workflow, initial_input="hi")

    with pytest.raises(ValueError):
        _ = result.final


def test_final_returns_none_when_the_single_terminal_node_was_skipped():
    workflow = (
        Workflow()
        .add(UppercaseAgent(name="upper"))
        .add(
            ExclaimAgent(name="maybe"),
            depends_on="upper",
            condition=lambda outputs, initial_input: False,
        )
    )

    result = Orchestrator().run(workflow, initial_input="hi")

    assert result.final is None


def test_skip_reasons_distinguish_condition_from_upstream_skip():
    workflow = (
        Workflow()
        .add(UppercaseAgent(name="upper"))
        .add(
            ExclaimAgent(name="maybe"),
            depends_on="upper",
            condition=lambda outputs, initial_input: False,
        )
        .add(ExclaimAgent(name="joined"), depends_on="maybe")
    )

    result = Orchestrator().run(workflow, initial_input="hi")

    by_name = {r.node_name: r for r in result.history}
    assert by_name["maybe"].reason == "condition"
    assert by_name["joined"].reason == "upstream_skipped"


def test_on_error_raise_wraps_failure_and_keeps_partial_results():
    workflow = Workflow().add(UppercaseAgent(name="a")).add(FailingAgent(name="b"), depends_on="a")

    with pytest.raises(WorkflowError) as exc_info:
        Orchestrator().run(workflow, initial_input="hi")

    assert exc_info.value.partial.outputs["a"] == "HI"
    assert "b" in exc_info.value.partial.failures
    assert isinstance(exc_info.value.partial.failures["b"], RuntimeError)


def test_on_error_skip_lets_the_rest_of_the_graph_finish_and_reports_failures():
    workflow = (
        Workflow()
        .add(UppercaseAgent(name="a"))
        .add(FailingAgent(name="b"), depends_on="a")
        .add(UppercaseAgent(name="c"))
    )

    result = Orchestrator(on_error="skip").run(workflow, initial_input="hi")

    assert result.outputs["a"] == "HI"
    assert result.outputs["c"] == "HI"
    assert "b" not in result.outputs
    assert isinstance(result.failures["b"], RuntimeError)


def test_dependent_of_a_failed_node_is_skipped_with_upstream_failed_reason():
    workflow = (
        Workflow()
        .add(UppercaseAgent(name="a"))
        .add(FailingAgent(name="b"), depends_on="a")
        .add(ExclaimAgent(name="c"), depends_on="b")
    )

    result = Orchestrator(on_error="skip").run(workflow, initial_input="hi")

    c_result = next(r for r in result.history if r.node_name == "c")
    assert c_result.skipped
    assert c_result.reason == "upstream_failed"


def test_invalid_on_error_value_rejected():
    with pytest.raises(ValueError):
        Orchestrator(on_error="ignore")


def test_duplicate_node_name_rejected():
    workflow = Workflow().add(UppercaseAgent(name="dup"))

    with pytest.raises(ValueError):
        workflow.add(UppercaseAgent(name="dup"))


def test_unknown_dependency_rejected():
    workflow = Workflow()

    with pytest.raises(ValueError):
        workflow.add(UppercaseAgent(name="a"), depends_on="missing")
