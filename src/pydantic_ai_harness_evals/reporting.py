"""Evaluation report aggregation and Markdown comparison formatting."""

from __future__ import annotations as _annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from pydantic import TypeAdapter, ValidationError
from pydantic_evals.evaluators import EvaluatorContext
from pydantic_evals.reporting import EvaluationReport, ReportCase

from pydantic_ai_harness_evals.providers import InferenceEndpoint, InferenceEngine
from pydantic_ai_harness_evals.telemetry import SpanDiagnostics

__all__ = (
    'VERIFICATION_FAILURES_ATTR',
    'VERIFICATION_FAILURE_SUMMARY_ATTR',
    'HarnessVariant',
    'ReportContext',
    'VariantEvaluationSummary',
    'format_comparison_markdown',
    'record_case_diagnostics',
    'summarize_evaluation_report',
)

HarnessVariant = Literal['baseline', 'harness']
"""Compared agent configuration variant."""

VERIFICATION_FAILURES_ATTR = 'verification_failures'
"""Case attribute key storing the tuple of deterministic verification failures."""

VERIFICATION_FAILURE_SUMMARY_ATTR = 'verification_failure_summary'
"""Case attribute key storing a semicolon-joined verification failure summary."""

_STRING_TUPLE_ADAPTER = TypeAdapter(tuple[str, ...])
_PERCENT_SCALE = 100.0

_ERROR_TYPE_KEY = 'error_type'
_ERROR_MESSAGE_KEY = 'error_message'


@dataclass(frozen=True, slots=True, kw_only=True)
class ReportContext:
    """Identifying metadata describing an evaluated harness variant."""

    scenario: str
    """Scenario identifier (for example `'file-editing'`)."""
    variant: HarnessVariant
    """Evaluated agent variant (`'baseline'` or `'harness'`)."""
    engine: InferenceEngine
    """Inference server engine used for the evaluation run."""
    model_name: str
    """Model identifier evaluated against the endpoint."""

    @classmethod
    def from_endpoint(
        cls,
        *,
        scenario: str,
        variant: HarnessVariant,
        endpoint: InferenceEndpoint,
    ) -> ReportContext:
        """Build report metadata from an `InferenceEndpoint` without retaining credentials.

        Args:
            scenario: Scenario identifier for the run.
            variant: Evaluated agent variant (`'baseline'` or `'harness'`).
            endpoint: Server endpoint providing `engine` and `model_name`.

        Returns:
            Credential-free `ReportContext` value object.
        """
        return cls(
            scenario=scenario,
            variant=variant,
            engine=endpoint.engine,
            model_name=endpoint.model_name,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class VariantEvaluationSummary:
    """Consolidated case metrics and assertion outcome for one evaluated variant."""

    scenario: str
    """Scenario identifier."""
    variant: HarnessVariant
    """Evaluated agent variant (`'baseline'` or `'harness'`)."""
    engine: InferenceEngine
    """Inference server engine."""
    model_name: str
    """Model identifier evaluated."""
    passed: bool
    """Whether every case and evaluator passed without failures."""
    assertion_pass_rate: float
    """Fraction of assertions across all evaluated cases that passed."""
    total_cases: int = 1
    """Total evaluated cases plus case execution failures."""
    passed_cases: int = 0
    """Count of evaluated cases whose assertions passed with zero evaluator failures."""
    error_type: str | None = None
    """Deduplicated comma-separated failure types across the report, if any."""
    error_message: str | None = None
    """Semicolon-joined failure details across the report, if any."""
    diagnostics: SpanDiagnostics = field(default_factory=SpanDiagnostics)
    """Aggregated OpenTelemetry request, tool, retry, repair, and cache metrics."""
    duration_seconds: float = 0.0
    """Sum of finite per-case task durations in seconds."""
    verification_failures: tuple[str, ...] = ()
    """Flattened deterministic workspace verification failures across cases."""
    trace_id: str | None = None
    """OpenTelemetry trace identifier reported by `EvaluationReport.trace_id`."""


def record_case_diagnostics[InputsT, OutputT, MetadataT](
    ctx: EvaluatorContext[InputsT, OutputT, MetadataT],
    diagnostics: SpanDiagnostics,
    *,
    error_type: str | None = None,
    error_message: str | None = None,
    verification_failures: Sequence[str] = (),
) -> None:
    """Write `SpanDiagnostics` and failure metadata into an `EvaluatorContext`.

    Args:
        ctx: Mutable evaluator context populated during lifecycle context preparation.
        diagnostics: Telemetry metrics extracted from the run's `SpanTree`.
        error_type: Optional terminal error class name recorded by the task.
        error_message: Optional terminal error message recorded by the task.
        verification_failures: Deterministic disk or output verification failures.
    """
    failures_tuple = tuple(verification_failures)
    ctx.attributes[VERIFICATION_FAILURES_ATTR] = failures_tuple
    ctx.attributes[VERIFICATION_FAILURE_SUMMARY_ATTR] = (
        '; '.join(failures_tuple) if failures_tuple else None
    )
    ctx.attributes[_ERROR_TYPE_KEY] = error_type
    ctx.attributes[_ERROR_MESSAGE_KEY] = error_message

    # Overwriting overlapping `pydantic-evals` keys avoids legacy cache double-counting.
    ctx.metrics.update(diagnostics.to_metrics())


def summarize_evaluation_report[InputsT, OutputT, MetadataT](
    report: EvaluationReport[InputsT, OutputT, MetadataT],
    context: ReportContext,
) -> VariantEvaluationSummary:
    """Aggregate all evaluated cases and execution failures in a `pydantic-evals` report.

    Args:
        report: Completed `EvaluationReport` produced by `Dataset.evaluate`.
        context: Scenario, variant, engine, and model metadata for the report.

    Returns:
        Consolidated `VariantEvaluationSummary` across all cases and failures.

    Raises:
        ValueError: If `report` contains neither evaluated cases nor case failures.
    """
    if not report.cases and not report.failures:
        raise ValueError('`EvaluationReport` contains neither evaluated cases nor case failures.')

    cases = report.cases
    total_cases = len(cases) + len(report.failures)
    passed_cases = sum(1 for case in cases if _case_passed(case))
    all_assertions = [item.value for case in cases for item in case.assertions.values()]
    assertion_pass_rate = (
        sum(1 for value in all_assertions if value) / len(all_assertions) if all_assertions else 0.0
    )
    passed = (
        not report.failures
        and not report.report_evaluator_failures
        and total_cases > 0
        and passed_cases == total_cases
    )
    error_type, error_message = _collect_report_errors(report)
    verification_failures = tuple(
        failure
        for case in cases
        for failure in _extract_string_tuple(case.attributes.get(VERIFICATION_FAILURES_ATTR))
    )

    return VariantEvaluationSummary(
        scenario=context.scenario,
        variant=context.variant,
        engine=context.engine,
        model_name=context.model_name,
        passed=passed,
        assertion_pass_rate=assertion_pass_rate,
        total_cases=total_cases,
        passed_cases=passed_cases,
        error_type=error_type,
        error_message=error_message,
        diagnostics=SpanDiagnostics.sum_metrics([case.metrics for case in cases]),
        duration_seconds=sum(_finite_duration(case.task_duration) for case in cases),
        verification_failures=verification_failures,
        trace_id=report.trace_id,
    )


def format_comparison_markdown(summaries: Sequence[VariantEvaluationSummary]) -> str:
    """Render `VariantEvaluationSummary` entries as an ASCII Markdown table.

    Args:
        summaries: Variant summaries to render as rows in display order.

    Returns:
        Pipe-escaped Markdown table with model, recoveries, and cache-read percentages.
    """
    header = (
        '| Engine | Model | Variant | Pass | Cases | Assertions | Requests | Tool Attempts | '
        'Retries | Recoveries | Repairs | Tokens In/Out | Cache Read | Time (s) | Error |'
    )
    separator = (
        '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | '
        '--- |'
    )
    rows = [_format_row(summary) for summary in summaries]
    return '\n'.join([header, separator, *rows])


def _case_passed[InputsT, OutputT, MetadataT](
    case: ReportCase[InputsT, OutputT, MetadataT],
) -> bool:
    """Return `True` only when a case has assertions, all pass, and no evaluator failed."""
    return (
        bool(case.assertions)
        and not case.evaluator_failures
        and all(item.value for item in case.assertions.values())
    )


def _collect_report_errors[InputsT, OutputT, MetadataT](
    report: EvaluationReport[InputsT, OutputT, MetadataT],
) -> tuple[str | None, str | None]:
    """Combine deduplicated error types and messages across cases and report failures."""
    error_types: list[str] = []
    messages: list[str] = []

    for case in report.cases:
        _append_unique_error(
            error_types,
            messages,
            _str_attr(case.attributes, _ERROR_TYPE_KEY),
            _str_attr(case.attributes, _ERROR_MESSAGE_KEY),
        )
        for failure in case.evaluator_failures:
            _append_unique_error(error_types, messages, 'EvaluatorFailure', failure.error_message)

    for failure in report.failures:
        _append_unique_error(error_types, messages, 'CaseExecutionFailure', failure.error_message)

    for failure in report.report_evaluator_failures:
        _append_unique_error(error_types, messages, 'EvaluatorFailure', failure.error_message)

    combined_type = ', '.join(error_types) if error_types else None
    combined_message = '; '.join(messages) if messages else None
    return combined_type, combined_message


def _append_unique_error(
    error_types: list[str],
    messages: list[str],
    error_type: str | None,
    error_message: str | None,
) -> None:
    """Append a unique `error_type` and any non-empty `error_message` to output lists."""
    if error_type is not None and error_type not in error_types:
        error_types.append(error_type)
    if error_message:
        messages.append(error_message)


def _format_row(summary: VariantEvaluationSummary) -> str:
    """Format one `VariantEvaluationSummary` as an escaped Markdown table row."""
    diagnostics = summary.diagnostics
    status = 'yes' if summary.passed else 'no'
    error_cell = _escape_markdown_cell(summary.error_type or '-')
    engine_cell = _escape_markdown_cell(summary.engine)
    model_cell = _escape_markdown_cell(summary.model_name)
    variant_cell = _escape_markdown_cell(summary.variant)
    cases_cell = f'{summary.passed_cases}/{summary.total_cases}'
    pct = round(summary.assertion_pass_rate * _PERCENT_SCALE)
    cache_cell = (
        f'{diagnostics.cache_read_tokens} ({round(diagnostics.cache_hit_ratio * _PERCENT_SCALE)}%)'
        if diagnostics.cache_read_tokens > 0
        else '0'
    )
    return (
        f'| {engine_cell} | {model_cell} | {variant_cell} | {status} | {cases_cell} | {pct}% | '
        f'{diagnostics.requests} | {diagnostics.tool_attempts} | {diagnostics.tool_retries} | '
        f'{diagnostics.exhausted_retry_recoveries} | {diagnostics.argument_repairs} | '
        f'{diagnostics.input_tokens}/{diagnostics.output_tokens} | '
        f'{cache_cell} | {summary.duration_seconds:.2f} | {error_cell} |'
    )


def _finite_duration(value: float) -> float:
    """Return `value` when finite and non-boolean, otherwise `0.0`."""
    if isinstance(value, bool) or not math.isfinite(value):
        return 0.0
    return value


def _escape_markdown_cell(value: str) -> str:
    """Collapse line breaks and escape pipe characters for safe Markdown table cells."""
    collapsed = value.replace('\r\n', ' ').replace('\n', ' ').replace('\r', ' ')
    return collapsed.replace('|', r'\|')


def _str_attr(attributes: Mapping[str, object], key: str) -> str | None:
    """Return `attributes[key]` only when it is a `str`, otherwise `None`."""
    value = attributes.get(key)
    return value if isinstance(value, str) else None


def _extract_string_tuple(value: object) -> tuple[str, ...]:
    """Validate `value` as `tuple[str, ...]`, returning `()` when missing or invalid."""
    if value is None:
        return ()
    try:
        return _STRING_TUPLE_ADAPTER.validate_python(value)
    except ValidationError:
        return ()
