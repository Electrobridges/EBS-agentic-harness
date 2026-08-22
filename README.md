# EBS Agentic Harness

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
