"""Pydantic Logfire configuration and OpenTelemetry `SpanTree` diagnostics."""

from __future__ import annotations as _annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import logfire
from pydantic_evals.otel import SpanNode, SpanTree

from pydantic_ai_harness_evals.capabilities import EXHAUSTED_RETRY_LAST_CAUSE_ATTR

__all__ = (
    'LogfireSendMode',
    'SpanDiagnostics',
    'configure_telemetry',
    'inspect_span_tree',
)

LogfireSendMode = bool | Literal['if-token-present']
"""Export mode accepted by `logfire.configure(send_to_logfire=...)`."""

# Duplicated as string literals rather than imported from private `pydantic_ai._instrumentation`
# so span inspection stays decoupled across instrumentation versions, matching `pydantic_evals`.
_DEFAULT_SERVICE_NAME = 'pydantic-ai-harness-evals'
_GEN_AI_OPERATION_ATTR = 'gen_ai.operation.name'
_GEN_AI_REQUEST_MODEL_ATTR = 'gen_ai.request.model'
_GEN_AI_TOOL_NAME_ATTR = 'gen_ai.tool.name'
_CHAT_OPERATION = 'chat'
_EXECUTE_TOOL_OPERATION = 'execute_tool'
_V2_TOOL_SPAN_NAME = 'running tool'
_V2_OUTPUT_FUNCTION_SPAN_NAME = 'running output function'
_V3_TOOL_SPAN_PREFIX = 'execute_tool '
_LOGFIRE_MSG_ATTR = 'logfire.msg'
_OUTPUT_FUNCTION_MSG_PREFIX = 'running output function:'
_TOOL_DEFERRAL_NAME_ATTR = 'pydantic_ai.tool.deferral.name'
_TOOL_RETRY_ATTEMPT_ATTR = 'pydantic_ai.tool.retry.attempt'
_REPAIR_SPAN_NAME = 'repair_tool_arguments'
_INPUT_TOKENS_ATTR = 'gen_ai.usage.input_tokens'
_OUTPUT_TOKENS_ATTR = 'gen_ai.usage.output_tokens'
_CACHE_READ_ATTR = 'gen_ai.usage.cache_read.input_tokens'
_LEGACY_CACHE_READ_ATTR = 'gen_ai.usage.details.cache_read_tokens'
_CACHE_WRITE_ATTR = 'gen_ai.usage.cache_creation.input_tokens'
_LEGACY_CACHE_WRITE_ATTR = 'gen_ai.usage.details.cache_write_tokens'
_CACHE_COLLAPSED_ATTR = 'pydantic_ai.cache.collapsed'

_REQUESTS_KEY = 'requests'
_TOOL_ATTEMPTS_KEY = 'tool_attempts'
_FAILED_TOOL_ATTEMPTS_KEY = 'failed_tool_attempts'
_TOOL_RETRIES_KEY = 'tool_retries'
_EXHAUSTED_RETRY_RECOVERIES_KEY = 'exhausted_retry_recoveries'
_ARGUMENT_REPAIRS_KEY = 'argument_repairs'
_INPUT_TOKENS_KEY = 'input_tokens'
_OUTPUT_TOKENS_KEY = 'output_tokens'
_CACHE_READ_TOKENS_KEY = 'cache_read_tokens'
_CACHE_WRITE_TOKENS_KEY = 'cache_write_tokens'
_CACHE_COLLAPSES_KEY = 'cache_collapses'


@dataclass(frozen=True, slots=True, kw_only=True)
class SpanDiagnostics:
    """Telemetry metrics extracted from a [`SpanTree`][pydantic_evals.otel.SpanTree]."""

    requests: int = 0
    """Number of model chat-request spans carrying `gen_ai.request.model`."""
    tool_attempts: int = 0
    """Number of locally executed tool-call spans (excluding deferrals and output functions)."""
    failed_tool_attempts: int = 0
    """Number of tool-call spans whose OpenTelemetry status is `'error'`."""
    tool_retries: int = 0
    """Number of tool-call spans recording `pydantic_ai.tool.retry.attempt`."""
    exhausted_retry_recoveries: int = 0
    """Number of tool-call spans converted from `ToolRetriesExceeded` to `ToolFailed`."""
    argument_repairs: int = 0
    """Number of `repair_tool_arguments` spans recorded during argument validation."""
    input_tokens: int = 0
    """Total input tokens summed across model chat-request spans."""
    output_tokens: int = 0
    """Total output tokens summed across model chat-request spans."""
    cache_read_tokens: int = 0
    """Total prompt-cache read tokens without double-counting legacy detail keys."""
    cache_write_tokens: int = 0
    """Total prompt-cache creation tokens without double-counting legacy detail keys."""
    cache_collapses: int = 0
    """Number of model chat-request spans flagged with `pydantic_ai.cache.collapsed`."""

    @property
    def cache_hit_ratio(self) -> float:
        """Return token-weighted prompt-cache hit ratio matching
        [`RunUsage.cache_hit_ratio`][pydantic_ai.usage.RunUsage.cache_hit_ratio].
        """
        return self.cache_read_tokens / self.input_tokens if self.input_tokens > 0 else 0.0

    def to_metrics(self) -> dict[str, int]:
        """Return the canonical flat metric dictionary for `EvaluatorContext.metrics`."""
        return {
            _REQUESTS_KEY: self.requests,
            _TOOL_ATTEMPTS_KEY: self.tool_attempts,
            _FAILED_TOOL_ATTEMPTS_KEY: self.failed_tool_attempts,
            _TOOL_RETRIES_KEY: self.tool_retries,
            _EXHAUSTED_RETRY_RECOVERIES_KEY: self.exhausted_retry_recoveries,
            _ARGUMENT_REPAIRS_KEY: self.argument_repairs,
            _INPUT_TOKENS_KEY: self.input_tokens,
            _OUTPUT_TOKENS_KEY: self.output_tokens,
            _CACHE_READ_TOKENS_KEY: self.cache_read_tokens,
            _CACHE_WRITE_TOKENS_KEY: self.cache_write_tokens,
            _CACHE_COLLAPSES_KEY: self.cache_collapses,
        }

    @classmethod
    def sum_metrics(cls, metric_maps: Sequence[Mapping[str, int | float]]) -> SpanDiagnostics:
        """Sum sanitized integer metric dictionaries produced by `to_metrics()`.

        Args:
            metric_maps: Per-case metric mappings from `ReportCase.metrics`.

        Returns:
            Consolidated `SpanDiagnostics` treating booleans, non-finite floats, and
            missing keys as `0`.
        """
        return cls(
            requests=_sum_int_metric(metric_maps, _REQUESTS_KEY),
            tool_attempts=_sum_int_metric(metric_maps, _TOOL_ATTEMPTS_KEY),
            failed_tool_attempts=_sum_int_metric(metric_maps, _FAILED_TOOL_ATTEMPTS_KEY),
            tool_retries=_sum_int_metric(metric_maps, _TOOL_RETRIES_KEY),
            exhausted_retry_recoveries=_sum_int_metric(
                metric_maps, _EXHAUSTED_RETRY_RECOVERIES_KEY
            ),
            argument_repairs=_sum_int_metric(metric_maps, _ARGUMENT_REPAIRS_KEY),
            input_tokens=_sum_int_metric(metric_maps, _INPUT_TOKENS_KEY),
            output_tokens=_sum_int_metric(metric_maps, _OUTPUT_TOKENS_KEY),
            cache_read_tokens=_sum_int_metric(metric_maps, _CACHE_READ_TOKENS_KEY),
            cache_write_tokens=_sum_int_metric(metric_maps, _CACHE_WRITE_TOKENS_KEY),
            cache_collapses=_sum_int_metric(metric_maps, _CACHE_COLLAPSES_KEY),
        )


def configure_telemetry(
    *,
    send_to_logfire: LogfireSendMode = 'if-token-present',
    service_name: str = _DEFAULT_SERVICE_NAME,
    include_content: bool = True,
    console: logfire.ConsoleOptions | Literal[False] | None = False,
) -> logfire.Logfire:
    """Configure Logfire and instrument all `pydantic-ai` agent runs.

    Using the global Logfire tracer provider ensures `pydantic_evals`
    in-process span collection (`ctx.span_tree`) and Logfire cloud/local
    export observe the exact same run, model-request, and tool spans.

    Args:
        send_to_logfire: Export policy passed directly to `logfire.configure`.
        service_name: Service name attached to exported OpenTelemetry resources.
        include_content: Whether prompts, tool arguments, and outputs are captured.
        console: Console exporter configuration, disabled by default for clean CLI output.

    Returns:
        Configured `logfire.Logfire` instance.
    """
    instance = logfire.configure(
        send_to_logfire=send_to_logfire,
        service_name=service_name,
        console=console,
    )
    logfire.instrument_pydantic_ai(include_content=include_content)
    return instance


def inspect_span_tree(span_tree: SpanTree) -> SpanDiagnostics:
    """Aggregate request, tool, retry, repair, and cache metrics from a `SpanTree`.

    Args:
        span_tree: Span tree captured for an evaluated task run.

    Returns:
        Consolidated `SpanDiagnostics` matching `pydantic_evals` chat and tool predicates.
    """
    nodes = list(span_tree)
    chat_nodes = [node for node in nodes if _is_chat_span(node)]
    tool_nodes = [node for node in nodes if _is_tool_span(node)]

    return SpanDiagnostics(
        requests=len(chat_nodes),
        tool_attempts=len(tool_nodes),
        failed_tool_attempts=sum(1 for node in tool_nodes if node.status == 'error'),
        tool_retries=sum(1 for node in tool_nodes if _TOOL_RETRY_ATTEMPT_ATTR in node.attributes),
        exhausted_retry_recoveries=sum(
            1 for node in tool_nodes if EXHAUSTED_RETRY_LAST_CAUSE_ATTR in node.attributes
        ),
        argument_repairs=sum(1 for node in nodes if node.name == _REPAIR_SPAN_NAME),
        input_tokens=sum(_int_attr(node.attributes, _INPUT_TOKENS_ATTR) for node in chat_nodes),
        output_tokens=sum(_int_attr(node.attributes, _OUTPUT_TOKENS_ATTR) for node in chat_nodes),
        cache_read_tokens=sum(
            _first_int_attr(node.attributes, _CACHE_READ_ATTR, _LEGACY_CACHE_READ_ATTR)
            for node in chat_nodes
        ),
        cache_write_tokens=sum(
            _first_int_attr(node.attributes, _CACHE_WRITE_ATTR, _LEGACY_CACHE_WRITE_ATTR)
            for node in chat_nodes
        ),
        cache_collapses=sum(
            1 for node in chat_nodes if node.attributes.get(_CACHE_COLLAPSED_ATTR) is True
        ),
    )


def _is_chat_span(node: SpanNode) -> bool:
    """Return `True` when `node` matches `pydantic-evals` model chat-request predicates."""
    return (
        _GEN_AI_REQUEST_MODEL_ATTR in node.attributes
        and node.attributes.get(_GEN_AI_OPERATION_ATTR) == _CHAT_OPERATION
    )


def _is_tool_span(node: SpanNode) -> bool:
    """Return `True` for locally executed v2/v3+ tool spans, excluding deferrals and outputs."""
    if (
        not isinstance(node.attributes.get(_GEN_AI_TOOL_NAME_ATTR), str)
        or _TOOL_DEFERRAL_NAME_ATTR in node.attributes
    ):
        return False
    if node.name in (_V2_TOOL_SPAN_NAME, _V2_OUTPUT_FUNCTION_SPAN_NAME):
        return node.name == _V2_TOOL_SPAN_NAME
    if node.attributes.get(
        _GEN_AI_OPERATION_ATTR
    ) != _EXECUTE_TOOL_OPERATION and not node.name.startswith(_V3_TOOL_SPAN_PREFIX):
        return False
    message = node.attributes.get(_LOGFIRE_MSG_ATTR)
    return not (isinstance(message, str) and message.startswith(_OUTPUT_FUNCTION_MSG_PREFIX))


def _first_int_attr(
    attributes: Mapping[str, object],
    primary_key: str,
    fallback_key: str,
) -> int:
    """Read `primary_key` if present, else `fallback_key`, without double counting."""
    if primary_key in attributes:
        return _int_attr(attributes, primary_key)
    return _int_attr(attributes, fallback_key)


def _sum_int_metric(metric_maps: Sequence[Mapping[str, int | float]], key: str) -> int:
    """Sum a sanitized integer metric across case metric mappings."""
    return sum(_int_attr(metrics, key) for metrics in metric_maps)


def _int_attr(attributes: Mapping[str, object], key: str) -> int:
    """Coerce a finite numeric span attribute to `int`, treating `bool` and others as `0`."""
    value = attributes.get(key)
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return int(value)
    return 0
