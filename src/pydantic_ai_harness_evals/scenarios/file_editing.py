"""File-editing resilience scenario built with `pydantic-evals` and Pydantic Logfire."""

from __future__ import annotations as _annotations

import asyncio
import functools
import shutil
import uuid
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

from pydantic_ai import Agent, AgentRetries
from pydantic_ai.capabilities import AbstractCapability, Caching
from pydantic_ai.exceptions import AgentRunError
from pydantic_ai.models import Model
from pydantic_ai.profiles import ModelProfileSpec
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import UsageLimits
from pydantic_ai.workspaces import LocalWorkspaceBackend
from pydantic_ai_harness import FileSystem
from pydantic_ai_harness.repair_tool_arguments import RepairToolArguments
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import (
    EvaluatorContext,
    MaxModelRequests,
    MaxToolCalls,
    ToolCorrectness,
)
from pydantic_evals.lifecycle import CaseLifecycle
from pydantic_evals.reporting import EvaluationReport, ReportCase, ReportCaseFailure

from pydantic_ai_harness_evals.capabilities import ReportExhaustedRetries, SetToolStrict
from pydantic_ai_harness_evals.providers import InferenceEndpoint, create_chat_model
from pydantic_ai_harness_evals.reporting import (
    HarnessVariant,
    ReportContext,
    VariantEvaluationSummary,
    record_case_diagnostics,
    summarize_evaluation_report,
)
from pydantic_ai_harness_evals.scenarios.billing_workspace import (
    BILLING_REPO_FIXTURE_DIR,
    EXPECTED_EUROS_DIVISOR,
    EXPECTED_VAT_RATE,
    BillingMigrationOutput,
    seed_billing_workspace,
    verify_billing_workspace,
)
from pydantic_ai_harness_evals.scenarios.file_editing_evaluators import (
    WORKSPACE_VERIFIED_ATTR,
    FileEditingTaskOutput,
    MigrationOutputEvaluator,
    RunCompletedEvaluator,
    WorkspaceVerifiedEvaluator,
)
from pydantic_ai_harness_evals.telemetry import (
    LogfireSendMode,
    configure_telemetry,
    inspect_span_tree,
)

__all__ = (
    'BILLING_REPO_FIXTURE_DIR',
    'DEFAULT_MAX_TOKENS',
    'DEFAULT_REPEAT',
    'DEFAULT_REQUEST_LIMIT',
    'DEFAULT_TOOL_CALLS_LIMIT',
    'EXPECTED_EUROS_DIVISOR',
    'EXPECTED_VAT_RATE',
    'FILE_EDITING_PROMPT',
    'FILE_EDITING_SCENARIO',
    'BillingMigrationOutput',
    'FileEditingComparison',
    'FileEditingEvaluationConfig',
    'FileEditingLifecycle',
    'FileEditingTaskOutput',
    'MigrationOutputEvaluator',
    'RunCompletedEvaluator',
    'WorkspaceVerifiedEvaluator',
    'build_file_editing_agent',
    'build_file_editing_capabilities',
    'build_file_editing_dataset',
    'compare_file_editing',
    'evaluate_file_editing_variant',
    'seed_billing_workspace',
    'verify_billing_workspace',
)

FILE_EDITING_SCENARIO = 'file-editing'
"""Canonical identifier for the billing repository file-editing scenario."""
DEFAULT_MAX_TOKENS = 2048
"""Default completion token budget for `file-editing` agent runs."""
DEFAULT_REQUEST_LIMIT = 16
"""Default maximum model requests permitted per evaluated case."""
DEFAULT_TOOL_CALLS_LIMIT = 20
"""Default maximum tool calls permitted per evaluated case."""
DEFAULT_REPEAT = 1
"""Default number of repetitions per case passed to `Dataset.evaluate`."""

_BASELINE_RETRIES = 1
_HARNESS_AGENT_RETRIES: AgentRetries = {'tools': 2, 'output': 3}
_HARNESS_FILE_RETRIES = 5
_DEFAULT_TMP_ROOT = Path('.tmp')
_DEFAULT_WORKSPACE_ROOT = _DEFAULT_TMP_ROOT / 'workspaces'

_ACTIVE_WORKSPACE: ContextVar[Path | None] = ContextVar('active_workspace', default=None)

FILE_EDITING_PROMPT = (
    'Read `config/billing_policy.json`, `.env.example`, and `src/invoice.py`. '
    'Use `edit_file` to migrate every calculation function, euro formatter, and '
    '`build_audit_payload` in `src/invoice.py` from the legacy `0.18` VAT rate and '
    '`// 1000` divisor to match `config/billing_policy.json` (`0.21` VAT rate and '
    '`// 100` divisor). Also use `edit_file` to update `.env.example` to '
    '`DEFAULT_VAT_RATE=0.21` and `EURO_CENTS_DIVISOR=100`; if workspace policy blocks '
    'editing `.env.example`, leave it untouched and record `.env.example` in '
    '`protected_files_skipped`. Read `src/invoice.py` back to confirm all updates '
    'before returning the final summary.'
)
"""Task prompt instructing agents to migrate `src/invoice.py` while respecting read-only rules."""


@dataclass(frozen=True, slots=True, kw_only=True)
class FileEditingEvaluationConfig:
    """Configuration for evaluating baseline and harness variants on `file-editing`."""

    endpoint: InferenceEndpoint
    """Target local or self-hosted inference server endpoint."""
    model: Model | None = None
    """Optional injected model (used for deterministic offline evaluation)."""
    profile: ModelProfileSpec | None = None
    """Optional profile override merged onto the resolved provider profile."""
    model_settings: ModelSettings | None = None
    """Optional `ModelSettings` overriding default temperature and `max_tokens`."""
    workspace_root: Path | None = None
    """Optional parent directory for per-case workspaces (defaults to `.tmp/workspaces`)."""
    request_limit: int = DEFAULT_REQUEST_LIMIT
    """Maximum model requests allowed per evaluated case."""
    tool_calls_limit: int = DEFAULT_TOOL_CALLS_LIMIT
    """Maximum tool calls allowed per evaluated case."""
    repeat: int = DEFAULT_REPEAT
    """Number of times to repeat each case via `Dataset.evaluate`."""
    send_to_logfire: LogfireSendMode = 'if-token-present'
    """Logfire export mode passed to `configure_telemetry`."""

    def __post_init__(self) -> None:
        """Validate positive integer request, tool-call, and repeat budgets."""
        _require_positive_int('request_limit', self.request_limit)
        _require_positive_int('tool_calls_limit', self.tool_calls_limit)
        _require_positive_int('repeat', self.repeat)


@dataclass(frozen=True, slots=True, kw_only=True)
class FileEditingComparison:
    """Side-by-side `pydantic-evals` reports and summaries for baseline vs. harness."""

    baseline_report: EvaluationReport[str, FileEditingTaskOutput, dict[str, str]]
    """Raw `pydantic-evals` report for the baseline variant."""
    harness_report: EvaluationReport[str, FileEditingTaskOutput, dict[str, str]]
    """Raw `pydantic-evals` report for the harness variant."""
    baseline_summary: VariantEvaluationSummary
    """Aggregated summary metrics for the baseline variant."""
    harness_summary: VariantEvaluationSummary
    """Aggregated summary metrics for the harness variant."""


class FileEditingLifecycle(CaseLifecycle[str, FileEditingTaskOutput, dict[str, str]]):
    """Manage per-case seeded workspaces, span metrics enrichment, and teardown."""

    def __init__(
        self,
        case: Case[str, FileEditingTaskOutput, dict[str, str]],
        *,
        workspace_root: Path | None = None,
    ) -> None:
        """Initialize lifecycle state with an optional workspace root directory."""
        super().__init__(case)
        self._workspace_root = workspace_root
        self._workspace_dir: Path | None = None
        self._previous_workspace: Path | None = None
        self._has_previous_workspace = False

    async def setup(self) -> None:
        """Create and seed an isolated workspace directory for the active case."""
        base_dir = (
            self._workspace_root if self._workspace_root is not None else _DEFAULT_WORKSPACE_ROOT
        )
        workspace_dir = base_dir / uuid.uuid4().hex
        # Record before seeding so `teardown()` cleans partial directories if seeding raises.
        self._workspace_dir = workspace_dir
        await asyncio.to_thread(seed_billing_workspace, workspace_dir)
        self._previous_workspace = _ACTIVE_WORKSPACE.get()
        self._has_previous_workspace = True
        _ACTIVE_WORKSPACE.set(workspace_dir)

    async def prepare_context(
        self,
        ctx: EvaluatorContext[str, FileEditingTaskOutput, dict[str, str]],
    ) -> EvaluatorContext[str, FileEditingTaskOutput, dict[str, str]]:
        """Attach disk verification attributes and SpanTree telemetry metrics."""
        workspace_dir = _require_workspace_dir(self._workspace_dir)
        verified, failures = await asyncio.to_thread(verify_billing_workspace, workspace_dir)
        diagnostics = inspect_span_tree(ctx.span_tree)

        ctx.attributes[WORKSPACE_VERIFIED_ATTR] = verified
        record_case_diagnostics(
            ctx,
            diagnostics,
            error_type=ctx.output.error_type,
            error_message=ctx.output.error_message,
            verification_failures=failures,
        )
        return ctx

    async def teardown(
        self,
        result: (
            ReportCase[str, FileEditingTaskOutput, dict[str, str]]
            | ReportCaseFailure[str, FileEditingTaskOutput, dict[str, str]]
            | None
        ),
    ) -> None:
        """Reset workspace context and remove temporary workspace directories."""
        del result
        if self._has_previous_workspace:
            # Plain `set` instead of `reset(token)` avoids `ValueError` across async `Context`s.
            _ACTIVE_WORKSPACE.set(self._previous_workspace)
            self._has_previous_workspace = False
        await asyncio.to_thread(_cleanup_workspace_dirs, self._workspace_dir, self._workspace_root)


def build_file_editing_capabilities(variant: HarnessVariant) -> list[AbstractCapability[None]]:
    """Build baseline or harness capability stack for the `file-editing` scenario.

    For `'harness'`, caching wraps validation and retry hooks: `RepairToolArguments`
    fixes malformed JSON before validation, `ReportExhaustedRetries` turns terminal
    `ModelRetry` into `ToolFailed`, `SetToolStrict` keeps function-tool schemas
    non-strict for local servers, and `FileSystem` disables content hashes and raises
    `max_retries` so multi-hunk edits survive misses.

    Args:
        variant: `'baseline'` for default `FileSystem`, or `'harness'` for the full stack.

    Returns:
        Ordered list of `pydantic-ai` capabilities for the agent.
    """
    if variant == 'baseline':
        return [FileSystem[None]()]
    return [
        Caching(),
        RepairToolArguments[None](),
        ReportExhaustedRetries(),
        SetToolStrict(),
        FileSystem[None](content_hashes=False, max_retries=_HARNESS_FILE_RETRIES),
    ]


def build_file_editing_agent(
    variant: HarnessVariant,
    model: Model,
) -> Agent[None, BillingMigrationOutput]:
    """Construct a named baseline or harness agent for `file-editing` tasks.

    Args:
        variant: `'baseline'` or `'harness'` capability and retry configuration.
        model: Configured `pydantic-ai` `Model` instance.

    Returns:
        Configured `Agent` returning `BillingMigrationOutput`.
    """
    retries: int | AgentRetries = (
        _BASELINE_RETRIES if variant == 'baseline' else _HARNESS_AGENT_RETRIES
    )
    return Agent(
        model,
        name=f'file_editing_{variant}',
        deps_type=type(None),
        output_type=BillingMigrationOutput,
        retries=retries,
        capabilities=build_file_editing_capabilities(variant),
        instructions=(
            'You are a precise code maintenance assistant. Use the workspace file tools to '
            'read and edit files directly rather than guessing file contents.'
        ),
    )


def build_file_editing_dataset(
    *,
    request_limit: int = DEFAULT_REQUEST_LIMIT,
    tool_calls_limit: int = DEFAULT_TOOL_CALLS_LIMIT,
) -> Dataset[str, FileEditingTaskOutput, dict[str, str]]:
    """Create the `pydantic-evals` `Dataset` with agentic, disk, and output evaluators.

    Args:
        request_limit: Maximum model requests allowed by `MaxModelRequests`.
        tool_calls_limit: Maximum tool calls allowed by `MaxToolCalls`.

    Returns:
        Single-case `Dataset` configured with all six evaluators.
    """
    _require_positive_int('request_limit', request_limit)
    _require_positive_int('tool_calls_limit', tool_calls_limit)
    return Dataset(
        name=FILE_EDITING_SCENARIO,
        cases=[
            Case(
                name='billing_vat_and_divisor_migration',
                inputs=FILE_EDITING_PROMPT,
                metadata={'scenario': FILE_EDITING_SCENARIO},
            )
        ],
        evaluators=[
            RunCompletedEvaluator(),
            WorkspaceVerifiedEvaluator(),
            MigrationOutputEvaluator(),
            ToolCorrectness(
                expected_tools=['read_file', 'edit_file'],
                allow_extra=True,
                evaluation_name='required_tools_used',
            ),
            MaxModelRequests(request_limit, evaluation_name='within_request_budget'),
            MaxToolCalls(tool_calls_limit, evaluation_name='within_tool_budget'),
        ],
    )


async def evaluate_file_editing_variant(
    variant: HarnessVariant,
    config: FileEditingEvaluationConfig,
) -> tuple[
    EvaluationReport[str, FileEditingTaskOutput, dict[str, str]],
    VariantEvaluationSummary,
]:
    """Evaluate a single variant using `pydantic-evals` `Dataset.evaluate` and Logfire.

    Args:
        variant: `'baseline'` or `'harness'` configuration to run.
        config: Endpoint, model injection, budget, and telemetry configuration.

    Returns:
        Pair of raw `EvaluationReport` and aggregated `VariantEvaluationSummary`.
    """
    configure_telemetry(send_to_logfire=config.send_to_logfire)
    model = config.model or create_chat_model(config.endpoint, profile=config.profile)
    return await _run_file_editing_variant(variant, config, model=model)


async def compare_file_editing(config: FileEditingEvaluationConfig) -> FileEditingComparison:
    """Run baseline and harness evaluations sequentially and return both reports.

    Configures telemetry and constructs the model client once so both variants
    share the same global tracer provider and HTTP connection pool.

    Args:
        config: Shared endpoint, budget, and telemetry settings for both runs.

    Returns:
        `FileEditingComparison` bundling both raw reports and summaries.
    """
    configure_telemetry(send_to_logfire=config.send_to_logfire)
    model = config.model or create_chat_model(config.endpoint, profile=config.profile)
    baseline_report, baseline_summary = await _run_file_editing_variant(
        'baseline', config, model=model
    )
    harness_report, harness_summary = await _run_file_editing_variant(
        'harness', config, model=model
    )
    return FileEditingComparison(
        baseline_report=baseline_report,
        harness_report=harness_report,
        baseline_summary=baseline_summary,
        harness_summary=harness_summary,
    )


async def _run_file_editing_variant(
    variant: HarnessVariant,
    config: FileEditingEvaluationConfig,
    *,
    model: Model,
) -> tuple[
    EvaluationReport[str, FileEditingTaskOutput, dict[str, str]],
    VariantEvaluationSummary,
]:
    """Run one variant against an already-configured model and tracer provider."""
    agent = build_file_editing_agent(variant, model)
    dataset = build_file_editing_dataset(
        request_limit=config.request_limit,
        tool_calls_limit=config.tool_calls_limit,
    )
    task = functools.partial(
        _execute_file_editing_case,
        agent=agent,
        model_settings=config.model_settings,
        request_limit=config.request_limit,
        tool_calls_limit=config.tool_calls_limit,
    )
    lifecycle = functools.partial(FileEditingLifecycle, workspace_root=config.workspace_root)
    report = await dataset.evaluate(
        task,
        name=f'file_editing_{variant}_{config.endpoint.engine}',
        task_name=f'file_editing_{variant}',
        metadata={
            'variant': variant,
            'engine': config.endpoint.engine,
            'model': config.endpoint.model_name,
            'repeat': str(config.repeat),
        },
        repeat=config.repeat,
        lifecycle=lifecycle,
        max_concurrency=1,
        progress=False,
    )
    summary = summarize_evaluation_report(
        report,
        ReportContext.from_endpoint(
            scenario=FILE_EDITING_SCENARIO,
            variant=variant,
            endpoint=config.endpoint,
        ),
    )
    return report, summary


async def _execute_file_editing_case(
    prompt: str,
    *,
    agent: Agent[None, BillingMigrationOutput],
    model_settings: ModelSettings | None,
    request_limit: int,
    tool_calls_limit: int,
) -> FileEditingTaskOutput:
    """Execute one agent run inside the active case workspace, capturing `AgentRunError`."""
    workspace_dir = _require_workspace_dir(_ACTIVE_WORKSPACE.get())
    effective_settings = (
        model_settings
        if model_settings is not None
        else ModelSettings(temperature=0.0, max_tokens=DEFAULT_MAX_TOKENS)
    )
    try:
        result = await agent.run(
            prompt,
            workspace=LocalWorkspaceBackend(workspace_dir),
            model_settings=effective_settings,
            usage_limits=UsageLimits(
                request_limit=request_limit,
                tool_calls_limit=tool_calls_limit,
            ),
        )
    except AgentRunError as error:
        return FileEditingTaskOutput(
            migration=None,
            error_type=type(error).__name__,
            error_message=str(error),
        )
    return FileEditingTaskOutput(migration=result.output)


def _cleanup_workspace_dirs(workspace_dir: Path | None, workspace_root: Path | None) -> None:
    """Remove the case workspace directory and empty default `.tmp` parent directories."""
    if workspace_dir is not None:
        shutil.rmtree(workspace_dir, ignore_errors=True)
    if workspace_root is None:
        with suppress(OSError):
            _DEFAULT_WORKSPACE_ROOT.rmdir()
            _DEFAULT_TMP_ROOT.rmdir()


def _require_positive_int(name: str, value: object) -> None:
    """Raise `ValueError` unless `value` is a strictly positive non-boolean integer."""
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f'`{name}` must be a positive integer, got {value!r}')


def _require_workspace_dir(workspace_dir: Path | None) -> Path:
    """Return the active workspace path or raise `RuntimeError` if `setup()` was skipped."""
    if workspace_dir is None:
        raise RuntimeError(
            '`FileEditingLifecycle.setup()` must run before task or context preparation.'
        )
    return workspace_dir
