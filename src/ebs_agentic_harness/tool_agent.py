from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from .model_agent import ModelAgent, _as_conversation
from .observability import emit_tool_call
from .providers.base import Conversation, Message, Provider, ToolCall, ToolResult, ToolSpec


class TruncatedToolCallError(RuntimeError):
    """The model ran out of tokens while writing a tool call.

    Anthropic's own guidance on stop reasons is explicit about this case: a
    max_tokens stop on a tool-use turn leaves the arguments half written, so
    the call must not be executed -- the JSON that parsed may still be missing
    the fields that made it safe.
    https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons
    """


class ToolAgent(ModelAgent):
    """A ModelAgent that executes the tools the model asks for, in a loop.

    Each iteration sends the conversation (offering `specs`) to the provider.
    A reply with no tool_calls is the final answer. Otherwise every requested
    tool is run via the matching callable in `tools`; the result -- or the
    exception, captured as an error ToolResult so the model can see what
    went wrong and try again instead of crashing the node -- is appended to
    the conversation before looping.

    max_iterations is mandatory to keep, not optional to raise casually: a
    model that keeps calling the same tool would otherwise loop forever,
    billing an API call every time.
    """

    def __init__(
        self,
        provider: Provider,
        tools: dict[str, Callable[..., Any]],
        specs: Sequence[ToolSpec],
        *,
        max_iterations: int = 8,
        **kwargs: Any,
    ) -> None:
        super().__init__(provider, **kwargs)
        self.tools = tools
        self.specs = list(specs)
        self.max_iterations = max_iterations

    def run(self, task: Any) -> str | Conversation:
        convo = _as_conversation(task, default_system=self.system)
        for _ in range(self.max_iterations):
            reply = self.provider.complete(
                list(convo.messages), system=convo.system, tools=self.specs
            )
            convo = convo.with_message(reply)
            self._report_truncation(reply)
            if reply.tool_calls and reply.truncated:
                names = ", ".join(call.name for call in reply.tool_calls)
                raise TruncatedToolCallError(
                    f"{self.name}: the model hit its token limit while writing tool "
                    f"call(s) {names}; the arguments are incomplete, so nothing was "
                    "executed. Raise the provider's max_tokens."
                )
            if not reply.tool_calls:
                return convo if self.emit == "conversation" else reply.content
            convo = convo.with_message(self._execute(reply.tool_calls))
        raise RuntimeError(
            f"{self.name}: exhausted {self.max_iterations} iterations without a final answer"
        )

    def _execute(self, tool_calls: tuple[ToolCall, ...]) -> Message:
        results = []
        for call in tool_calls:
            # No-op unless this node is running under an Orchestrator with
            # observers, which is what keeps the signature free of them.
            emit_tool_call(call.name, call.arguments)
            try:
                if call.name not in self.tools:
                    raise ValueError(f"no such tool: {call.name!r}")
                output = self.tools[call.name](**call.arguments)
                results.append(ToolResult(call_id=call.id, content=str(output)))
            except Exception as exc:  # noqa: BLE001 -- feed failures back to the model, don't crash the node
                results.append(ToolResult(call_id=call.id, content=str(exc), is_error=True))
        return Message(role="user", tool_results=tuple(results))
