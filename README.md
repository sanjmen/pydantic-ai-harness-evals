# pydantic-ai-harness-evals

General-purpose agent frameworks intentionally default to fail-fast tool retries (`retries=1`) so
integration bugs surface immediately. Multi-step coding agents face a different failure profile:
repeated recoverable tool errors -- ambiguous edit matches, read-only path refusals, or malformed
tool JSON on local servers -- can exhaust that default budget and abort the run, or spend extra
round trips and prompt tokens even when a stronger model succeeds.

`pydantic-ai-harness-evals` runs controlled A/B evaluations (`baseline` vs. `harness`) using
`pydantic-evals` and **Pydantic Logfire**, keeping the model, prompt, and repository identical
across local and self-hosted servers (`llama-server`, `mlx_lm.server`, `vLLM`, and `Ollama`).

## Scenario: `file-editing`

The agent receives a small billing repository (`src/invoice.py`, `config/billing_policy.json`, and
a secret-free template `.env.example` that exercises `FileSystem`'s default `**/.env.*` read-only
protection) and must migrate `src/invoice.py` from VAT `0.18` / divisor `1000` to VAT `0.21` /
divisor `100` to match `config/billing_policy.json`, leave `.env.example` untouched (listing it in
`protected_files_skipped`), and return a structured `BillingMigrationOutput`. Real secret files
(`.env`) should always go in `denied_patterns`.

Each run executes inside a fresh copy of the repository and is graded by `6` automatic checks:
finishing without error, verifying `src/invoice.py` inside a guarded AST-checked subprocess
(empty environment, restricted builtins, timeout) plus intact read-only files, structured output
validation, required tool usage (`read_file` and `edit_file`), model-request budget, and tool-call
budget. The AST check and `-I -S` subprocess are guardrails for local runs, not a security sandbox;
run untrusted models inside a container or sandbox such as Docker or `nsjail`.

| Variant | What Changes |
| --- | --- |
| `baseline` | Minimal `Agent` using `FileSystem()` defaults (`retries=1`), without extra coding-harness capabilities. |
| `harness` | Prompt caching (`Caching()`, which inserts explicit cache breakpoints for supporting cloud providers; local `llama-server` and `vLLM` rely on implicit prefix caching), JSON repair (`RepairToolArguments()`, fixing malformed JSON in `before_tool_validate`), retry-exhaustion recovery (`ReportExhaustedRetries()`, converting exhausted execution `ModelRetry` errors in `on_tool_execute_error`), non-strict function tool schemas (`SetToolStrict()`, output tools stay strict), `FileSystem(content_hashes=False, max_retries=5)`, and split budgets (`retries={'tools': 2, 'output': 3}`). |

`ReportExhaustedRetries` and `SetToolStrict` are implemented in this package (mirroring internal
`Coder` patterns in `pydantic-ai-harness`); `Caching`, `FileSystem`, and `RepairToolArguments`
come directly from `pydantic-ai` and `pydantic-ai-harness`.

### Sample Observed Runs

| Environment | Model | `baseline` | `harness` | Observed Delta |
| --- | --- | --- | --- | --- |
| Integration demo (`uv run harness-evals demo`) | Simulated (`FunctionModel`, deterministic) | Fails (`0/1`, `ToolRetriesExceeded`, `0` repairs) | Passes (`1/1`, `6/6` checks, `1` repair) | Integration demo only (not live model evidence): `RepairToolArguments` fixes repeated malformed JSON |
| Self-hosted `vLLM` (`n=1`, `1` case, `--max-tokens 4096`) | `Qwen/Qwen3.5-9B` (BF16) | Passes `6/6` checks (`5` reqs, `20358` in / `815` reasoning) | Passes `6/6` checks (`4` reqs, `14662` in / `653` reasoning) | `28%` fewer input tokens, `20%` fewer reasoning tokens, `1` fewer request |

Note: the live `vLLM` row is a single paired observation (`n=1`, `baseline` before `harness`, one
case) comparing two full capability stacks rather than a multi-run benchmark or single-capability
ablation. Pass `--repeat N` to run repeated trials via `pydantic-evals`. `Tokens In/Out` sums
accumulated prompt history across turns; `Retries` counts tool retry attempts, while `Recoveries`
counts exhausted-retry conversions to `ToolFailed` (which can increase tokens and latency).

## Architecture

```mermaid
flowchart LR
    Dataset["pydantic-evals Dataset & CaseLifecycle"] --> Task["Baseline vs Harness Agent"]
    Endpoint["Local / Self-Hosted Server (llama-cpp / MLX / vLLM / Ollama)"] --> Task
    Task -->|"In-Process SpanTree"| Evaluators["6 Automated Evaluators"]
    Task -->|"when authenticated"| Logfire["Pydantic Logfire Evals & Traces"]
    Evaluators --> Report["Comparison Table & trace_id"]
```

- `providers.py`: connects to `llama-server`, `mlx_lm.server`, `vLLM`, or `Ollama` with the right
  model-family profile.
- `scenarios/billing_workspace.py`: seeds a fresh copy per run and verifies `src/invoice.py`
  in a guarded subprocess (not a security sandbox).
- `capabilities.py`: handles exhausted tool retries and non-strict schemas on local servers.
- `scenarios/file_editing.py` / `file_editing_evaluators.py`: run both variants and score `6` checks.
- `telemetry.py` / `reporting.py`: export Logfire traces, read `SpanTree` metrics, build the table.
- `cli.py`: exposes `harness-evals run` / `demo` and prints the table, error details, and
  `trace_id` values.

## Observability with Pydantic Logfire

Every experiment exports spans through `pydantic_evals.Dataset.evaluate` and
`logfire.instrument_pydantic_ai()`. Works with a free account at
[logfire.pydantic.dev](https://logfire.pydantic.dev).

Two ways to authenticate:

1. **Write token** (export or put in a local gitignored `.env` and invoke `uv run --env-file .env`):
   ```bash
   export LOGFIRE_TOKEN="your-write-token"
   ```
2. **Interactive login** (saves local `.logfire/` credentials):
   ```bash
   uv run logfire auth
   uv run logfire init
   ```

The default `--send-to-logfire if-token-present` collects spans strictly in memory when no token is
configured. Pass `--send-to-logfire never` to force offline-only runs, or `--send-to-logfire always`
to fail fast if traces cannot be exported. When authenticated, `include_content=True` exports
prompts, tool arguments, and file snippets to Logfire; call `configure_telemetry(include_content=False)`
to omit content.

## Quickstart (Offline Demo and CI)

```bash
uv sync --all-groups
uv run harness-evals demo --require-harness-pass
uv run ruff check src tests && uv run ruff format --check src tests && uv run pyright
uv run pytest --cov --cov-fail-under=100
```

## Live Evaluation

1. **Start a local inference server** -- for example, `llama-server` (`llama.cpp` with `--jinja`
   for native tool calling). `-np 1 -c 16384` reserves one 16K slot (less KV memory than four 8K
   slots and headroom for retries), and `--alias` keeps `gen_ai.response.model` clean in Logfire:

   ```bash
   llama-server -m <path-to-model.gguf> --alias Qwen3.5-9B \
     --jinja -t 4 -np 1 -c 16384 --host 127.0.0.1 --port 8082
   ```

   Other supported `--engine` values: `mlx` (`mlx_lm.server`), `vllm`, and `ollama`.

2. **Run the A/B comparison** (in a second terminal):

   ```bash
   uv run harness-evals run \
     --scenario file-editing \
     --engine llama-cpp \
     --base-url http://127.0.0.1:8082/v1 \
     --model Qwen3.5-9B \
     --max-tokens 4096 \
     --send-to-logfire if-token-present
   ```

Add `--repeat N` for repeated trials, `--send-to-logfire always` to confirm Logfire export, or
`--require-harness-pass` to exit `1` in CI. If storing `LOGFIRE_TOKEN` in a local `.env` file, pass
`--env-file .env` to `uv run` (`uv run --env-file .env harness-evals run ...`). The CLI prints a
Markdown comparison table (`Cases`, `Assertions`, `Retries`, `Recoveries`, `Repairs`, tokens, and
cache read) followed by `[variant] details:` and `[variant] trace_id:` lines.
