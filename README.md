<p align="center">
  <img src="docs/img/logo.png" width="112" alt="EBS Agentic Harness logo">
</p>

<h1 align="center">EBS Agentic Harness</h1>

Multi-agent, multi-provider workflow orchestration framework for ElectroBridges
Solutions (EBS). The point of the project: an agent backed by one company's
model (say, Claude) can sit in the same `Workflow` as, and feed input to, an
agent backed by a completely different company's model (say, MiniMax) --
and vice versa. The `Workflow`/`Orchestrator` don't know or care which vendor
backs any given node.

Define agents as a graph of nodes (`Workflow`), then execute it with
`Orchestrator`, which resolves each node's input from the nodes it
`depends_on` and runs every wave of ready nodes concurrently.

Agents backed by a real LLM provider are built from two pieces:
`Provider` (`providers/`) wraps one vendor's SDK/API behind a common
`complete()` method, and `ModelAgent` adapts any `Provider` into a graph node.
See `examples/multi_provider_workflow.py` for a working Claude -> MiniMax
pipeline.

Beyond plain text between nodes, the harness also carries file-shaped outputs
(`Artifact` + `LocalArtifactHandler`), verifies generated code by actually
running its test suite and feeding failures back to the model
(`SelfHealingAgent` + `TestRunnerTool`), and reports what each wave is doing
while it runs (`WorkflowObserver`, with console and JSONL implementations).
`examples/self_healing_codegen.py` uses all three together.

Every model call is also accounted for: each reply carries its `Usage`
(`input_tokens`/`output_tokens`) and a normalized `stop_reason`, which the
`Orchestrator` aggregates into `WorkflowResult.usage` and `.usage_by_node` --
including the nodes that failed, since those tokens were spent too. A reply the
token budget cut off says so instead of coming back mysteriously empty, and a
tool call truncated mid-write is never executed.

Research behind the provider/graph design choices lives in `docs/`.

## Install

```
git clone <this-repo-url>
cd EBS-agentic-harness
python -m venv .venv
.venv\Scripts\activate      # macOS/Linux: source .venv/bin/activate

pip install -e ".[dev]"                 # core + dev tooling (pytest, ruff)
pip install -e ".[anthropic,minimax]"   # add a specific provider's real SDK
                                         # other providers: openai, kimi, deepseek, qwen, groq
```

Provider API keys can be set as environment variables, or dropped in a `.env`
file (copy `.env.example` to `.env` and fill it in) which is loaded
automatically the first time a provider is used.

## Test

```
pytest
```

## Lint

```
ruff check .
```

## License

MIT -- see [LICENSE](LICENSE).
