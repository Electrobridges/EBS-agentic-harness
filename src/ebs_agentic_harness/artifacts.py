from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Artifact:
    """A file-shaped output an Agent produced, catalogued instead of stringified.

    An agent that generates source code, a Markdown report or a JSON payload
    has, until now, had one channel for it: the text in `NodeResult.output`.
    An Artifact keeps the payload addressable (`path`), typed (`media_type`)
    and described, so it can be persisted by an ArtifactHandler and consumed
    by a downstream node deliberately, rather than being pasted into the next
    node's prompt just because that was the only place to put it.
    """

    path: str
    content: str | bytes
    media_type: str = "text/plain"
    description: str | None = None

    def __post_init__(self) -> None:
        if not self.path or not self.path.strip():
            raise ValueError("Artifact.path must be a non-empty relative path")


@dataclass(frozen=True)
class AgentOutput:
    """What an Agent returns when it emits artifacts alongside its value.

    Returning this from `run()` is entirely opt-in: an agent that returns a
    plain value behaves exactly as before. The Orchestrator projects the
    artifacts onto `NodeResult.artifacts` (and persists them, if it was given
    an ArtifactHandler) while leaving the whole AgentOutput in
    `result.outputs[name]` -- so an `input_map` downstream can still reach
    `.artifacts`, which it could not if the wrapper were unwrapped there.

    `__str__` delegates to the value, so an agent that does `f"{task}!"` on an
    upstream AgentOutput sees the value and not a dataclass repr; ModelAgent
    unwraps it explicitly for the same reason.
    """

    value: Any = None
    artifacts: tuple[Artifact, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.artifacts, Artifact):
            object.__setattr__(self, "artifacts", (self.artifacts,))
        elif not isinstance(self.artifacts, tuple):
            object.__setattr__(self, "artifacts", tuple(self.artifacts))

    def __str__(self) -> str:
        return "" if self.value is None else str(self.value)


def split_output(output: Any) -> tuple[Any, tuple[Artifact, ...]]:
    """Separate an agent's return value from the artifacts it carried, if any."""
    if isinstance(output, AgentOutput):
        return output.value, output.artifacts
    return output, ()


class ArtifactHandler(ABC):
    """Where artifacts go once produced.

    Kept behind an interface so the Orchestrator never imports a storage
    backend: the default handler writes to the local filesystem, but an S3 or
    database handler drops in without touching the graph core, and a workflow
    with no handler configured does no I/O at all.
    """

    @abstractmethod
    def save(self, artifact: Artifact, *, workflow_name: str, node_name: str) -> Path:
        """Persist one artifact and return where it landed."""
        raise NotImplementedError


class LocalArtifactHandler(ArtifactHandler):
    """Writes artifacts under a base directory on the local filesystem.

    Flat by default (`base_dir / artifact.path`), because the main consumer is
    a code sandbox: a generated `src/app.py` importing `src/lib.py` only
    resolves if the tree the model described is the tree on disk. Set
    subdir_per_node=True when several nodes emit the same paths and would
    otherwise overwrite each other; `workflow_name`/`node_name` are passed to
    save() either way, so a custom handler can namespace however it likes.

    Paths are validated against escaping base_dir -- artifact paths are
    usually model-generated, and `"../../.ssh/authorized_keys"` is a plausible
    thing for a confused (or steered) model to emit.
    """

    def __init__(
        self,
        base_dir: Path | str,
        *,
        subdir_per_node: bool = False,
        encoding: str = "utf-8",
    ) -> None:
        self.base_dir = Path(base_dir)
        self.subdir_per_node = subdir_per_node
        self.encoding = encoding

    def save(self, artifact: Artifact, *, workflow_name: str, node_name: str) -> Path:
        root = self.base_dir / node_name if self.subdir_per_node else self.base_dir
        target = self._target(root, artifact.path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(artifact.content, bytes):
            target.write_bytes(artifact.content)
        else:
            # newline="\n" keeps generated code byte-identical across platforms
            # instead of letting Windows rewrite every "\n" as CRLF.
            target.write_text(artifact.content, encoding=self.encoding, newline="\n")
        return target

    @staticmethod
    def _target(root: Path, path: str) -> Path:
        candidate = Path(path)
        if candidate.is_absolute() or candidate.drive or ".." in candidate.parts:
            raise ValueError(
                f"artifact path must be relative and must not escape base_dir: {path!r}"
            )
        resolved_root = root.resolve()
        target = (resolved_root / candidate).resolve()
        if target != resolved_root and resolved_root not in target.parents:
            raise ValueError(f"artifact path escapes base_dir: {path!r}")
        return target


def save_all(
    handler: ArtifactHandler,
    artifacts: Sequence[Artifact],
    *,
    workflow_name: str,
    node_name: str,
) -> tuple[Path, ...]:
    """Persist a batch of artifacts, returning the paths in the same order."""
    return tuple(
        handler.save(artifact, workflow_name=workflow_name, node_name=node_name)
        for artifact in artifacts
    )
