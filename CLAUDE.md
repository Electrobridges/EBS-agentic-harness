# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

EBS Agentic Harness — a multi-agent, multi-provider workflow orchestration framework for ElectroBridges Solutions (EBS). The core design goal: a `Workflow` can mix agents backed by different LLM vendors (Claude, GPT, MiniMax, ...) as interchangeable nodes, so one company's agent can feed input to and receive input from another company's agent in the same graph. `docs/` records the research behind the architecture decisions (why a custom graph engine instead of LangGraph, why "Graphify" the code-knowledge-graph tool is unrelated despite the name, and the concrete API shape of each provider adapter) and [`docs/plan-implementacion-brechas.md`](docs/plan-implementacion-brechas.md) is the phased plan (now implemented) that closed the gaps described below: resilience (retries/timeouts/error isolation), multi-turn `Conversation`, tool use, and the `LoopAgent` iteration pattern.

## Commands

```
pip install -e ".[dev]"                 # install package + dev deps (pytest, ruff, anthropic, openai) into the active venv
pip install -e ".[anthropic,openai,minimax]"  # add real provider SDKs individually
pytest                                  # run all tests
pytest tests/test_orchestrator.py::test_fan_out_and_fan_in_merges_multiple_dependencies  # run a single test
ruff check .                            # lint
ruff check . --fix                      # lint, auto-fixing what's fixable
```

A `.venv` is expected at the repo root (created via `python -m venv .venv`); activate it or invoke tools via `.venv/Scripts/python -m ...` on Windows.

Provider adapter tests (`tests/test_providers.py`) never hit the network: they monkeypatch the underlying vendor SDK's `.create()` call and assert on what request it was given, so `pytest` needs no real API keys.

## Architecture

Everything lives under `src/ebs_agentic_harness/`.

### Graph core (provider-agnostic)

- **`Agent`** (`agent.py`) — abstract base class for a single unit of work. Subclasses implement `run(task) -> result`. This is the only extension point task-specific logic needs; a graph node is any `Agent`, real-LLM-backed or not.
- **`Workflow`** (`workflow.py`) — a directed acyclic graph of named `Node`s, built via `Workflow().add(agent, depends_on=..., input_map=..., condition=...)`. Because a node may only `depends_on` names already present in the graph, every `Workflow` is a DAG by construction — there is no separate cycle-detection pass, and none is ever added (see `LoopAgent` below for how iteration is supported without breaking this). `Workflow` holds no execution logic; it just describes shape.
- **`Orchestrator`** (`orchestrator.py`) — executes a `Workflow`. It repeatedly finds the "ready" nodes (every dependency already run, skipped, or failed) and runs each ready wave concurrently in a `ThreadPoolExecutor` (agents are typically I/O-bound on a model API call), then moves to the next wave. Input resolution for a node, unless overridden by `input_map`, is: no deps → `initial_input`; one dep → that node's output directly; multiple deps → `{dep_name: output}`. `condition(outputs, initial_input)` returning `False` skips a node, and skip propagates to anything depending on it. Returns a `WorkflowResult` with `outputs` (by node name), an ordered `history` (sorted by name within each wave, for deterministic tests despite concurrent execution), `terminal` (the leaf node names), and `failures` (`dict[name, exception]`).
  - **`WorkflowResult.final`** returns the sole terminal node's output; it raises `ValueError` if the graph has more than one leaf (there is no meaningful "last" node in a fan-out) — use `outputs[<name>]` for those.
  - **Error isolation** — `_run_node` catches any exception from `agent.run()` and records it on the `NodeResult` (`.error`, `.reason` — `"condition"` | `"upstream_skipped"` | `"upstream_failed"` | `"error"`) instead of letting a thread's exception silently propagate. `Orchestrator(on_error=...)`: `"raise"` (default) still stops the workflow, but now raises `WorkflowError` carrying `.partial` — the `WorkflowResult` with everything that completed before the failure, so a late failure doesn't erase already-paid-for work; `"skip"` treats the failed node like a `condition=False` node (propagates as a skip to dependents) and lets the rest of the graph finish, reporting every failure in `result.failures`.
  - A node's own retries/timeouts belong one layer down, in the `Provider` (see below) for LLM calls, or via `Retrying` for non-LLM agents — the `Orchestrator` itself does not retry.

### Cross-cutting agents (opt-in, don't touch the graph core)

- **`retry.py`** — `Retrying(agent, attempts=3, backoff=1.0, retry_on=(Exception,))` wraps any `Agent` and retries its `run()` with exponential backoff, preserving the wrapped agent's `.name` so it drops into a `Workflow` exactly where the unwrapped agent would. For non-LLM agents (an internal API call, a DB query) that don't benefit from the SDK-level retries below.
- **`loop_agent.py`** — `LoopAgent(workflow, until=..., feedback=None, max_iterations=5)` wraps a *sub-`Workflow`* and re-runs it (via its own `Orchestrator`) until `until(outputs, current)` is `True`, transforming the input between rounds with `feedback(outputs, current)` if given. Because it's an `Agent`, it's a single node in whatever graph it's dropped into — this is how a generator↔critic loop is expressed *without* adding real cycles to `Workflow`/`Orchestrator`.

### Provider layer (vendor-specific, opt-in)

- **`providers/base.py`** — the neutral vocabulary every adapter translates to/from, so nothing above this layer knows which vendor it's talking to: `Provider` ABC (`complete(messages, system=None, tools=None) -> Message`; `tools` is only ever passed by `ToolAgent`, so a third-party `Provider` written before tool use existed keeps working in any workflow that doesn't use tools), `Message` (`role`, `content`, plus `tool_calls`/`tool_results` — both default empty so old `Message(role=..., content=...)` construction is untouched), `ToolSpec`/`ToolCall`/`ToolResult`, and `Conversation` (`messages`, `system`, `.with_message()`) — a vendor-neutral history that can flow along a `Workflow` edge, so a conversation started by a Claude-backed node can be handed whole to a MiniMax-backed node to continue.
- **`providers/anthropic_provider.py`, `openai_provider.py`, `minimax_provider.py`** — real adapters. Each does a lazy `try/import` of its vendor SDK at module level (`anthropic` / `openai`) so importing `ebs_agentic_harness` never fails even if no provider SDK is installed; instantiating the provider class without the SDK installed raises `ImportError` with the extra to install. Each accepts `max_retries`/`timeout`, passed straight to the vendor SDK's client constructor (`anthropic.Anthropic`/`openai.OpenAI` already implement retry-with-backoff and respect `Retry-After` — no retry loop is written here). MiniMax has no first-party SDK — its own docs direct users to the `openai` SDK pointed at MiniMax's OpenAI-compatible `base_url` (`https://api.minimax.io/v1`), which is exactly what `MiniMaxProvider` does; it also accepts `max_tokens` and `include_reasoning` (`MiniMax-M3` inlines its chain-of-thought as a `<think>...</think>` block in `content` rather than a separate field — stripped by default, kept when `include_reasoning=True`, and the strip always leaves `tool_calls` untouched).
  - `providers/_openai_compat.py` — the OpenAI/MiniMax request/response translation (`to_openai_messages`, `to_openai_tools`, `from_openai_message`), shared by both adapters since MiniMax reuses OpenAI's wire format. Anthropic's shape (content-block messages) is different enough that its translation lives inline in `anthropic_provider.py` instead.
- **`model_agent.py`** — `ModelAgent(provider, system=None, name=None, emit="text")` adapts any `Provider` into an `Agent`, so it can be dropped into a `Workflow` as a node. This is the bridge: a `ModelAgent(AnthropicProvider(...))` node and a `ModelAgent(MiniMaxProvider(...))` node are structurally identical to the `Orchestrator`. `task` can be a plain value (wrapped as a single user `Message`, matching pre-`Conversation` behavior exactly), a `Message`, a `list[Message]`, or a full `Conversation` (used as-is, including its own `system` — the receiving node's own `system=` is only a *default for a new conversation*, not an override). `emit="text"` (default) returns the reply string; `emit="conversation"` returns the `Conversation` with the reply appended, so a downstream node — any provider — can continue the exchange. State never lives on the `ModelAgent` instance itself (principle: agents are stateless, the graph edges carry state), which is what keeps concurrent execution within a wave safe.
- **`tool_agent.py`** — `ToolAgent(provider, tools: dict[str, Callable], specs: list[ToolSpec], max_iterations=8)` (subclasses `ModelAgent`) runs the request/execute loop: send the conversation with `tools` offered → if the reply has no `tool_calls`, that's the final answer → otherwise run each requested tool (a raised exception becomes a `ToolResult(is_error=True)` fed back to the model instead of crashing the node) and loop. `max_iterations` is mandatory, not optional, to bound the cost of a model that won't stop calling tools.
- **`providers/_env.py`** — `load_env_file()`, called once at `providers/__init__.py` import time, loads a `.env` file into `os.environ` via `python-dotenv` if that package is installed (the `dotenv` extra), and is a silent no-op otherwise — same lazy try/import pattern as the vendor SDKs. It never overrides a variable the OS environment already set. Every provider still reads its key with `os.environ.get("<VENDOR>_API_KEY")`, so this only changes where that value can come from. `.env.example` at the repo root lists the vars each provider looks for; copy it to `.env` (gitignored) to use it.

Adding a new vendor means adding one `providers/<vendor>_provider.py` implementing `Provider.complete` (translating to/from `Message`/`ToolSpec`/`ToolCall`/`ToolResult`), plus a matching optional-dependency extra in `pyproject.toml` — nothing in `workflow.py`/`orchestrator.py`/`model_agent.py` changes.

**Not implemented, deliberately** (see "Fuera del alcance" in the plan doc): token/cost accounting, streaming, `async`/`await`, persistence/checkpointing, and exposing nodes as A2A endpoints. None of these are needed until a concrete workflow requires them.

`src/` uses a src-layout package (`ebs_agentic_harness`), installed editable via `pyproject.toml` (hatchling backend). Per-provider extras (`anthropic`, `openai`, `minimax`, `providers`) keep the core dependency-free; only `dev` pulls in provider SDKs (needed for the mocked adapter tests).
