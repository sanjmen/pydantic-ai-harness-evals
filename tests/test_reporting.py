"""Tests for evaluation report aggregation and Markdown comparison formatting.

These unit tests construct `EvaluationReport` and `ReportCase` objects directly
to exercise multi-case aggregation, `NaN`/`inf`/`bool` sanitization, empty reports,
and Markdown escaping deterministically without running a model server.
"""

from __future__ import annotations as _annotations

import math

import pytest
from pydantic_evals.evaluators import EvaluatorContext
from pydantic_evals.evaluators.evaluator import (
    EvaluationResult,
    EvaluatorFailure,
    EvaluatorSpec,
)
from pydantic_evals.otel import SpanTree
from pydantic_evals.reporting import EvaluationReport, ReportCase, ReportCaseFailure

from pydantic_ai_harness_evals import (
    InferenceEndpoint,
    ReportContext,
    SpanDiagnostics,
    VariantEvaluationSummary,
    format_comparison_markdown,
    record_case_diagnostics,
    summarize_evaluation_report,
)

_PORT_LLAMA = 8082
_EXPECTED_TABLE_LINES = 4
_EXPECTED_REQUESTS = 3
_EXPECTED_TOOL_ATTEMPTS = 2
_EXPECTED_INPUT_TOKENS = 100
_EXPECTED_OUTPUT_TOKENS = 20
_EXPECTED_CACHE_READ = 50
_EXPECTED_CACHE_WRITE = 12
_EXPECTED_COMBINED_REQUESTS = 5
_EXPECTED_THREE_CASES = 3
_EXPECTED_HALF_RATIO = 0.5
_INVALID_FAILURE_ATTRIBUTE = 123


def _make_report_case(
    *,
    name: str,
    metrics: dict[str, int | float],
    attributes: dict[str, object],
    assertion_value: bool = True,
    task_duration: float = 0.4,
    evaluator_failures: list[EvaluatorFailure] | None = None,
) -> ReportCase[str, str, dict[str, str]]:
    spec = EvaluatorSpec(name='RunCompletedEvaluator', arguments=None)
    return ReportCase(
        name=name,
        inputs='prompt',
        metadata={},
        expected_output=None,
        output='done',
        metrics=metrics,
        attributes=attributes,
        scores={},
        labels={},
        assertions={
            'run_completed': EvaluationResult(
                name='run_completed',
                value=assertion_value,
                reason=None,
                source=spec,
            )
        },
        task_duration=task_duration,
        total_duration=0.5,
        evaluator_failures=evaluator_failures or [],
    )


def test_record_case_diagnostics_and_direct_report_context() -> None:
    """Verify `record_case_diagnostics` round-trips into `summarize_evaluation_report`."""
    context = ReportContext(
        scenario='file-editing',
        variant='harness',
        engine='mlx',
        model_name='Qwen3.5-9B-Instruct',
    )
    eval_ctx: EvaluatorContext[str, str, dict[str, str]] = EvaluatorContext(
        name='case_1',
        inputs='prompt',
        metadata={},
        expected_output=None,
        output='ok',
        duration=0.4,
        _span_tree=SpanTree(),
        attributes={},
        metrics={},
    )
    diagnostics = SpanDiagnostics(
        requests=_EXPECTED_REQUESTS,
        tool_attempts=_EXPECTED_TOOL_ATTEMPTS,
        failed_tool_attempts=1,
        tool_retries=1,
        exhausted_retry_recoveries=1,
        argument_repairs=1,
        input_tokens=_EXPECTED_INPUT_TOKENS,
        output_tokens=_EXPECTED_OUTPUT_TOKENS,
        cache_read_tokens=_EXPECTED_CACHE_READ,
        cache_write_tokens=_EXPECTED_CACHE_WRITE,
        cache_collapses=1,
    )
    record_case_diagnostics(
        eval_ctx,
        diagnostics,
        error_type=None,
        error_message=None,
        verification_failures=('check failed',),
    )
    assert eval_ctx.attributes['verification_failure_summary'] == 'check failed'

    report: EvaluationReport[str, str, dict[str, str]] = EvaluationReport(
        name='round_trip',
        cases=[
            _make_report_case(
                name='case_1', metrics=eval_ctx.metrics, attributes=eval_ctx.attributes
            )
        ],
        trace_id='trace-abc',
    )
    summary = summarize_evaluation_report(report, context)
    assert summary.passed is True
    assert summary.trace_id == 'trace-abc'
    assert summary.diagnostics.exhausted_retry_recoveries == 1
    assert summary.diagnostics.cache_write_tokens == _EXPECTED_CACHE_WRITE
    assert summary.diagnostics.cache_collapses == 1
    assert summary.diagnostics.cache_hit_ratio == _EXPECTED_HALF_RATIO
    assert summary.verification_failures == ('check failed',)

    zero_token_summary = VariantEvaluationSummary(
        scenario='file-editing',
        variant='baseline',
        engine='mlx',
        model_name='Qwen3.5-9B-Instruct',
        passed=False,
        assertion_pass_rate=0.0,
    )
    assert zero_token_summary.diagnostics.cache_hit_ratio == 0.0


def test_summarize_evaluation_report_covers_cases_failures_and_errors() -> None:
    """Cover single-case sanitization, `ReportCaseFailure` fallback, and empty report errors."""
    endpoint = InferenceEndpoint(
        engine='llama-cpp',
        base_url=f'http://127.0.0.1:{_PORT_LLAMA}/v1',
        model_name='Qwen3.5-9B-Instruct',
    )
    context = ReportContext.from_endpoint(
        scenario='file-editing',
        variant='baseline',
        endpoint=endpoint,
    )
    case_report: EvaluationReport[str, str, dict[str, str]] = EvaluationReport(
        name='case_test',
        cases=[
            _make_report_case(
                name='billing_case',
                metrics={
                    'requests': _EXPECTED_REQUESTS,
                    'tool_attempts': _EXPECTED_TOOL_ATTEMPTS,
                    'tool_retries': True,
                    'input_tokens': math.nan,
                    'output_tokens': math.inf,
                },
                attributes={
                    'error_type': 42,
                    'verification_failures': _INVALID_FAILURE_ATTRIBUTE,
                },
                task_duration=math.nan,
            )
        ],
    )
    case_summary = summarize_evaluation_report(case_report, context)
    assert case_summary.passed is True
    assert case_summary.error_type is None
    assert case_summary.verification_failures == ()
    assert case_summary.diagnostics.requests == _EXPECTED_REQUESTS
    assert case_summary.diagnostics.tool_retries == 0
    assert case_summary.diagnostics.input_tokens == 0
    assert case_summary.diagnostics.output_tokens == 0
    assert case_summary.duration_seconds == 0.0

    case_report.cases[0].attributes.clear()
    cleared_summary = summarize_evaluation_report(case_report, context)
    assert cleared_summary.verification_failures == ()

    failure_report: EvaluationReport[str, str, dict[str, str]] = EvaluationReport(
        name='failure_test',
        cases=[],
        failures=[
            ReportCaseFailure(
                name='billing_case',
                inputs='prompt',
                metadata={},
                expected_output=None,
                error_message='setup failed',
                error_stacktrace='traceback',
            )
        ],
    )
    failure_summary = summarize_evaluation_report(failure_report, context)
    assert failure_summary.passed is False
    assert failure_summary.total_cases == 1
    assert failure_summary.passed_cases == 0
    assert failure_summary.error_type == 'CaseExecutionFailure'
    assert failure_summary.error_message == 'setup failed'

    empty_report: EvaluationReport[str, str, dict[str, str]] = EvaluationReport(
        name='empty_test',
        cases=[],
        failures=[],
    )
    with pytest.raises(ValueError, match='neither evaluated cases nor case failures'):
        summarize_evaluation_report(empty_report, context)


def test_summarize_evaluation_report_aggregates_multi_case_and_evaluator_failures() -> None:
    """Aggregate metrics across all cases and fail on partial or evaluator failures."""
    context = ReportContext(
        scenario='file-editing',
        variant='harness',
        engine='vllm',
        model_name='Qwen3.5-9B-Instruct',
    )
    eval_spec = EvaluatorSpec(name='WorkspaceVerifiedEvaluator', arguments=None)
    case_eval_failure = EvaluatorFailure(
        name='WorkspaceVerifiedEvaluator',
        error_message='disk check crashed',
        error_stacktrace='trace',
        source=eval_spec,
    )
    report_eval_failure = EvaluatorFailure(
        name='SummaryEvaluator',
        error_message='summary check crashed',
        error_stacktrace='trace',
        source=eval_spec,
    )
    mixed_report: EvaluationReport[str, str, dict[str, str]] = EvaluationReport(
        name='mixed_test',
        cases=[
            _make_report_case(
                name='case_pass',
                metrics={'requests': _EXPECTED_REQUESTS},
                attributes={},
            ),
            _make_report_case(
                name='case_eval_err',
                metrics={'requests': _EXPECTED_TOOL_ATTEMPTS},
                attributes={'error_type': 'ToolFailed', 'error_message': 'edit failed'},
                evaluator_failures=[case_eval_failure],
            ),
        ],
        failures=[
            ReportCaseFailure(
                name='case_crash',
                inputs='prompt',
                metadata={},
                expected_output=None,
                error_message='runtime crashed',
                error_stacktrace='trace',
            )
        ],
        report_evaluator_failures=[report_eval_failure],
    )
    summary = summarize_evaluation_report(mixed_report, context)
    assert summary.passed is False
    assert summary.total_cases == _EXPECTED_THREE_CASES
    assert summary.passed_cases == 1
    assert summary.diagnostics.requests == _EXPECTED_COMBINED_REQUESTS
    assert summary.assertion_pass_rate == 1.0
    assert summary.error_type == 'ToolFailed, EvaluatorFailure, CaseExecutionFailure'
    assert summary.error_message == (
        'edit failed; disk check crashed; runtime crashed; summary check crashed'
    )


def test_format_comparison_markdown_escapes_cells_and_formats_cache_ratio() -> None:
    """Escape pipes and newlines while displaying model, recoveries, and cache percentages."""
    baseline = VariantEvaluationSummary(
        scenario='file-editing',
        variant='baseline',
        engine='llama-cpp',
        model_name='Qwen3.5|9B',
        passed=False,
        assertion_pass_rate=0.4,
        error_type='ToolRetries|Exceeded\nNow',
        diagnostics=SpanDiagnostics(
            input_tokens=_EXPECTED_INPUT_TOKENS,
            output_tokens=_EXPECTED_OUTPUT_TOKENS,
            cache_read_tokens=0,
        ),
        duration_seconds=0.25,
    )
    harness = VariantEvaluationSummary(
        scenario='file-editing',
        variant='harness',
        engine='llama-cpp',
        model_name='Qwen3.5-9B-Instruct',
        passed=True,
        assertion_pass_rate=1.0,
        diagnostics=SpanDiagnostics(
            exhausted_retry_recoveries=1,
            input_tokens=_EXPECTED_INPUT_TOKENS,
            output_tokens=_EXPECTED_OUTPUT_TOKENS,
            cache_read_tokens=_EXPECTED_CACHE_READ,
        ),
        duration_seconds=0.25,
    )
    table = format_comparison_markdown([baseline, harness])
    assert len(table.splitlines()) == _EXPECTED_TABLE_LINES
    assert '| Engine | Model | Variant | Pass | Cases |' in table
    assert '| Recoveries |' in table
    assert r'| llama-cpp | Qwen3.5\|9B | baseline | no | 0/1 |' in table
    assert r'ToolRetries\|Exceeded Now' in table
    assert '| 0 | 0.25 |' in table
    assert '| 1 | 0 |' in table
    assert '| 50 (50%) | 0.25 |' in table
