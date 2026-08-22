import pytest

from ebs_agentic_harness import (
    Agent,
    AgentOutput,
    Artifact,
    LocalArtifactHandler,
    Message,
    ModelAgent,
    Orchestrator,
    Provider,
    Workflow,
)


class CodeAgent(Agent):
    """Emits a source file alongside a textual answer."""

    def __init__(self, name="gen", path="src/app.py", content="print('hola')\n"):
        super().__init__(name=name)
        self.path = path
        self.content = content

    def run(self, task):
        return AgentOutput(
            value=f"escrito {self.path}",
            artifacts=(
                Artifact(
                    path=self.path,
                    content=self.content,
                    media_type="text/x-python",
                    description=str(task),
                ),
            ),
        )


class PlainAgent(Agent):
    def run(self, task):
        return f"{task}!"


class EchoProvider(Provider):
    def complete(self, messages, *, system=None, tools=None):
        return Message(role="assistant", content=f"echo:{messages[-1].content}")


def test_artifacts_reach_node_result_and_workflow_result():
    workflow = Workflow().add(CodeAgent(name="gen"))

    result = Orchestrator().run(workflow, initial_input="haz un hola mundo")

    node_result = result.history[0]
    assert [a.path for a in node_result.artifacts] == ["src/app.py"]
    assert result.artifacts == {"gen": node_result.artifacts}
    assert len(result.all_artifacts()) == 1


def test_a_node_without_artifacts_is_described_exactly_as_before():
    workflow = Workflow().add(PlainAgent(name="plain"))

    result = Orchestrator().run(workflow, initial_input="hola")

    assert result.outputs["plain"] == "hola!"
    assert result.history[0].artifacts == ()
    assert result.artifacts == {}


def test_output_keeps_the_wrapper_so_downstream_input_map_can_read_artifacts():
    workflow = (
        Workflow()
        .add(CodeAgent(name="gen"))
        .add(
            PlainAgent(name="review"),
            depends_on="gen",
            input_map=lambda outputs, initial: outputs["gen"].artifacts[0].content.strip(),
        )
    )

    result = Orchestrator().run(workflow, initial_input="haz algo")

    assert isinstance(result.outputs["gen"], AgentOutput)
    assert result.outputs["review"] == "print('hola')!"


def test_str_of_agent_output_is_the_value_so_plain_agents_still_work():
    workflow = Workflow().add(CodeAgent(name="gen")).add(PlainAgent(name="shout"), depends_on="gen")

    result = Orchestrator().run(workflow, initial_input="x")

    assert result.outputs["shout"] == "escrito src/app.py!"


def test_model_agent_unwraps_an_upstream_agent_output():
    agent = ModelAgent(EchoProvider(model="fake"), name="model")

    reply = agent.run(AgentOutput(value="hola", artifacts=(Artifact(path="a.txt", content="x"),)))

    assert reply == "echo:hola"


def test_agent_output_normalizes_artifacts_to_a_tuple():
    single = AgentOutput(value=1, artifacts=Artifact(path="a.txt", content="x"))
    listed = AgentOutput(value=1, artifacts=[Artifact(path="a.txt", content="x")])

    assert isinstance(single.artifacts, tuple)
    assert isinstance(listed.artifacts, tuple)
    assert str(AgentOutput(value=None)) == ""


def test_artifact_rejects_an_empty_path():
    with pytest.raises(ValueError):
        Artifact(path="   ", content="x")


def test_local_handler_writes_utf8_and_creates_parent_directories(tmp_path):
    handler = LocalArtifactHandler(tmp_path)

    target = handler.save(
        Artifact(path="src/pkg/mód.py", content="ñandú = 'áéí'\n"),
        workflow_name="wf",
        node_name="gen",
    )

    assert target == tmp_path / "src" / "pkg" / "mód.py"
    assert target.read_text(encoding="utf-8") == "ñandú = 'áéí'\n"
    # LF preserved, so generated code is byte-identical on Windows too
    assert b"\r\n" not in target.read_bytes()


def test_local_handler_writes_binary_content(tmp_path):
    handler = LocalArtifactHandler(tmp_path)

    target = handler.save(
        Artifact(path="out.bin", content=b"\x00\x01\x02", media_type="application/octet-stream"),
        workflow_name="wf",
        node_name="gen",
    )

    assert target.read_bytes() == b"\x00\x01\x02"


@pytest.mark.parametrize("path", ["../escape.py", "a/../../escape.py", "/etc/passwd"])
def test_local_handler_rejects_paths_that_escape_the_base_directory(tmp_path, path):
    handler = LocalArtifactHandler(tmp_path)

    with pytest.raises(ValueError, match="escape"):
        handler.save(Artifact(path=path, content="x"), workflow_name="wf", node_name="gen")


def test_local_handler_can_namespace_per_node(tmp_path):
    handler = LocalArtifactHandler(tmp_path, subdir_per_node=True)

    target = handler.save(Artifact(path="app.py", content="x"), workflow_name="wf", node_name="gen")

    assert target == tmp_path / "gen" / "app.py"


def test_orchestrator_persists_artifacts_when_given_a_handler(tmp_path):
    workflow = Workflow(name="build").add(CodeAgent(name="gen"))
    orchestrator = Orchestrator(artifact_handler=LocalArtifactHandler(tmp_path))

    orchestrator.run(workflow, initial_input="hola")

    assert (tmp_path / "src" / "app.py").read_text(encoding="utf-8") == "print('hola')\n"


def test_orchestrator_writes_nothing_without_a_handler(tmp_path):
    workflow = Workflow().add(CodeAgent(name="gen"))

    Orchestrator().run(workflow, initial_input="hola")

    assert list(tmp_path.iterdir()) == []


def test_a_failing_handler_is_isolated_like_any_other_node_failure(tmp_path):
    workflow = (
        Workflow()
        .add(CodeAgent(name="gen", path="../escape.py"))
        .add(PlainAgent(name="other"))
    )
    orchestrator = Orchestrator(on_error="skip", artifact_handler=LocalArtifactHandler(tmp_path))

    result = orchestrator.run(workflow, initial_input="hola")

    assert isinstance(result.failures["gen"], ValueError)
    assert result.outputs["other"] == "hola!"
