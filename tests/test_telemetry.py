"""Tests for Logfire configuration and OpenTelemetry `SpanTree` diagnostics.

These unit tests emit hand-built spans into an in-memory exporter rather than
running live inference servers: doing so deterministically pins both v2 and
v3+ instrumentation span shapes, legacy attribute fallbacks, malformed numeric
values, and `pydantic-evals` filtering invariants offline.
"""

from __future__ import annotations as _annotations

import logfire
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode, Tracer
from pydantic_evals.otel import SpanTree

from pydantic_ai_harness_evals import configure_telemetry, inspect_span_tree

_EXPECTED_REQUESTS = 2
_EXPECTED_TOOL_ATTEMPTS = 4
_EXPECTED_FAILED_TOOLS = 1
_EXPECTED_INPUT_TOKENS = 150
_EXPECTED_OUTPUT_TOKENS = 42
_EXPECTED_CACHE_READ = 120
_EXPECTED_CACHE_WRITE = 45
_EXPECTED_WEIGHTED_CACHE_RATIO = 120 / 150


def _emit_sample_chat_spans(tracer: Tracer) -> None:
    """Emit v3+ chat spans and a decoy missing `gen_ai.request.model`."""
    with tracer.start_as_current_span('chat qwen3.5-9b') as span:
        span.set_attribute('gen_ai.operation.name', 'chat')
        span.set_attribute('gen_ai.request.model', 'qwen3.5-9b')
        span.set_attribute('gen_ai.usage.input_tokens', 100)
        span.set_attribute('gen_ai.usage.output_tokens', 20.0)
        span.set_attribute('gen_ai.usage.cache_read.input_tokens', 80)
        span.set_attribute('gen_ai.usage.details.cache_read_tokens', 80)
        span.set_attribute('gen_ai.usage.cache_creation.input_tokens', 30)
        span.set_attribute('gen_ai.usage.details.cache_write_tokens', 30)
    with tracer.start_as_current_span('chat qwen3.5-9b follow-up') as span:
        span.set_attribute('gen_ai.operation.name', 'chat')
        span.set_attribute('gen_ai.request.model', 'qwen3.5-9b')
        span.set_attribute('gen_ai.usage.input_tokens', 50)
        span.set_attribute('gen_ai.usage.output_tokens', 22)
        span.set_attribute('gen_ai.usage.details.cache_read_tokens', 40)
        span.set_attribute('gen_ai.usage.details.cache_write_tokens', 15)
        span.set_attribute('pydantic_ai.cache.collapsed', True)
    # Decoy chat span without `gen_ai.request.model` must be ignored to match `pydantic_evals`.
    with tracer.start_as_current_span('chat missing-model') as span:
        span.set_attribute('gen_ai.operation.name', 'chat')
        span.set_attribute('gen_ai.usage.input_tokens', 999)


def _emit_sample_tool_spans(tracer: Tracer) -> None:
    """Emit v2/v3+ tool, retry, recovery, deferred, output-function, decoy, and repair spans."""
    with tracer.start_as_current_span('execute_tool edit_file') as span:
        span.set_attribute('gen_ai.operation.name', 'execute_tool')
        span.set_attribute('gen_ai.tool.name', 'edit_file')
        span.set_attribute('pydantic_ai.tool.retry.attempt', 1)
        span.set_attribute('pydantic_ai.tool.retry.cause', 'model_retry')
        span.set_status(StatusCode.ERROR)
    with tracer.start_as_current_span('execute_tool terminal_validation') as span:
        span.set_attribute('gen_ai.operation.name', 'execute_tool')
        span.set_attribute('gen_ai.tool.name', 'terminal_validation')
        span.set_attribute('pydantic_ai.tool.retry.cause', 'validation_error')
    with tracer.start_as_current_span('execute_tool recovered_edit') as span:
        span.set_attribute('gen_ai.operation.name', 'execute_tool')
        span.set_attribute('gen_ai.tool.name', 'recovered_edit')
        span.set_attribute('harness_evals.report_exhausted_retries.last_cause', 'model_retry')
    with tracer.start_as_current_span('running tool') as span:
        span.set_attribute('gen_ai.tool.name', 'legacy_v2_read')
    with tracer.start_as_current_span('running output function') as span:
        span.set_attribute('gen_ai.tool.name', 'legacy_v2_output')
    with tracer.start_as_current_span('execute_tool deferred_write') as span:
        span.set_attribute('gen_ai.operation.name', 'execute_tool')
        span.set_attribute('gen_ai.tool.name', 'deferred_write')
        span.set_attribute('pydantic_ai.tool.deferral.name', 'approval')
    with tracer.start_as_current_span('execute_tool check_output') as span:
        span.set_attribute('gen_ai.operation.name', 'execute_tool')
        span.set_attribute('gen_ai.tool.name', 'check_output')
        span.set_attribute('logfire.msg', 'running output function: check_output')
    with tracer.start_as_current_span('execute_tool missing-name') as span:
        span.set_attribute('gen_ai.operation.name', 'execute_tool')
    with tracer.start_as_current_span('custom non-tool span') as span:
        span.set_attribute('gen_ai.tool.name', 'not_a_tool_span')
    with tracer.start_as_current_span('repair_tool_arguments'):
        pass


def test_inspect_empty_span_tree_and_invalid_numeric_attrs() -> None:
    """Verify empty `SpanTree` defaults and ignored boolean, non-numeric, and non-finite attrs."""
    empty_diagnostics = inspect_span_tree(SpanTree())
    assert empty_diagnostics.requests == 0
    assert empty_diagnostics.cache_hit_ratio == 0.0

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer('harness-evals-invalid-attrs')
    with tracer.start_as_current_span('chat invalid-types') as span:
        span.set_attribute('gen_ai.operation.name', 'chat')
        span.set_attribute('gen_ai.request.model', 'qwen3.5-9b')
        span.set_attribute('gen_ai.usage.input_tokens', True)
        span.set_attribute('gen_ai.usage.output_tokens', 'not-a-number')
        span.set_attribute('gen_ai.usage.cache_read.input_tokens', float('nan'))
        span.set_attribute('gen_ai.usage.cache_creation.input_tokens', float('inf'))

    tree = SpanTree()
    tree.add_readable_spans(list(exporter.get_finished_spans()))
    provider.shutdown()
    diagnostics = inspect_span_tree(tree)
    assert diagnostics.input_tokens == 0
    assert diagnostics.output_tokens == 0
    assert diagnostics.cache_read_tokens == 0
    assert diagnostics.cache_write_tokens == 0
    assert diagnostics.cache_hit_ratio == 0.0


@pytest.mark.usefixtures('block_outbound_sockets')
def test_configure_telemetry_and_inspect_span_tree() -> None:
    """Verify socket-free Logfire configuration and full `SpanTree` metric extraction."""
    instance = configure_telemetry(
        send_to_logfire=False,
        service_name='harness-evals-ci',
        include_content=False,
    )
    assert isinstance(instance, logfire.Logfire)

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer('harness-evals-test')
    _emit_sample_chat_spans(tracer)
    _emit_sample_tool_spans(tracer)

    tree = SpanTree()
    tree.add_readable_spans(list(exporter.get_finished_spans()))
    diagnostics = inspect_span_tree(tree)
    provider.shutdown()

    assert diagnostics.requests == _EXPECTED_REQUESTS
    assert diagnostics.tool_attempts == _EXPECTED_TOOL_ATTEMPTS
    assert diagnostics.failed_tool_attempts == _EXPECTED_FAILED_TOOLS
    assert diagnostics.tool_retries == 1
    assert diagnostics.exhausted_retry_recoveries == 1
    assert diagnostics.argument_repairs == 1
    assert diagnostics.input_tokens == _EXPECTED_INPUT_TOKENS
    assert diagnostics.output_tokens == _EXPECTED_OUTPUT_TOKENS
    assert diagnostics.cache_read_tokens == _EXPECTED_CACHE_READ
    assert diagnostics.cache_write_tokens == _EXPECTED_CACHE_WRITE
    assert diagnostics.cache_collapses == 1
    assert diagnostics.cache_hit_ratio == _EXPECTED_WEIGHTED_CACHE_RATIO
