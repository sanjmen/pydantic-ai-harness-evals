"""Reproducible evaluation suite for `pydantic-ai` harness capabilities."""

from __future__ import annotations as _annotations

from pydantic_ai_harness_evals.capabilities import (
    EXHAUSTED_RETRY_LAST_CAUSE_ATTR,
    EXHAUSTED_RETRY_MAX_RETRIES_ATTR,
    ReportExhaustedRetries,
    SetToolStrict,
)
from pydantic_ai_harness_evals.providers import (
    InferenceEndpoint,
    InferenceEngine,
    create_chat_model,
    resolve_model_profile,
)
from pydantic_ai_harness_evals.reporting import (
    VERIFICATION_FAILURE_SUMMARY_ATTR,
    VERIFICATION_FAILURES_ATTR,
    HarnessVariant,
    ReportContext,
    VariantEvaluationSummary,
    format_comparison_markdown,
    record_case_diagnostics,
    summarize_evaluation_report,
)
from pydantic_ai_harness_evals.telemetry import (
    LogfireSendMode,
    SpanDiagnostics,
    configure_telemetry,
    inspect_span_tree,
)

__all__ = (
    'EXHAUSTED_RETRY_LAST_CAUSE_ATTR',
    'EXHAUSTED_RETRY_MAX_RETRIES_ATTR',
    'VERIFICATION_FAILURES_ATTR',
    'VERIFICATION_FAILURE_SUMMARY_ATTR',
    'HarnessVariant',
    'InferenceEndpoint',
    'InferenceEngine',
    'LogfireSendMode',
    'ReportContext',
    'ReportExhaustedRetries',
    'SetToolStrict',
    'SpanDiagnostics',
    'VariantEvaluationSummary',
    'configure_telemetry',
    'create_chat_model',
    'format_comparison_markdown',
    'inspect_span_tree',
    'record_case_diagnostics',
    'resolve_model_profile',
    'summarize_evaluation_report',
)
