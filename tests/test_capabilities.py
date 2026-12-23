"""Tests for reusable harness capabilities.

These run deterministically in-process via `FunctionModel` and an in-memory
OpenTelemetry exporter rather than live LLM calls: retry exhaustion, spec
deserialization, capability composition, and `include_content=False` redaction
must be verified precisely without stochastic model behavior.
"""

from __future__ import annotations as _annotations

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic_ai import Agent, InstrumentationSettings, ModelRetry, RunContext
from pydantic_ai.capabilities import Instrumentation
from pydantic_ai.exceptions import ToolFailed, ToolRetriesExceeded
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.usage import RunUsage

from pydantic_ai_harness_evals import ReportExhaustedRetries, SetToolStrict

_EXPECTED_MAX_RETRIES = 2


def _noop_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    del messages, info
    return ModelResponse(parts=[])


def _dummy_run_context() -> RunContext[None]:
    return RunContext(deps=None, model=FunctionModel(_noop_model), usage=RunUsage())


def _retry_once_then_finish(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    del info
    if any(
        isinstance(part, ToolReturnPart) and part.outcome == 'failed'
        for message in messages
        for part in message.parts
    ):
        return ModelResponse(parts=[TextPart('recovered after tool failure')])
    return ModelResponse(parts=[ToolCallPart('_always_retry_tool', '{}', tool_call_id='call-1')])


async def _always_retry_tool() -> str:
    raise ModelRetry('old_text not found')


def _capture_strict_flags(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    del messages
    flags = ','.join(f'{tool.name}={tool.strict}' for tool in info.function_tools)
    return ModelResponse(parts=[TextPart(flags)])


def _edit_tool() -> str:
    return 'edited'


def _read_tool() -> str:
    return 'read'


async def test_set_tool_strict_respects_defaults_selectors_and_output_opt_in() -> None:
    """Verify `SetToolStrict` leaves output tools alone unless explicitly opted in."""
    assert SetToolStrict.get_serialization_name() == 'SetToolStrict'
    tool_defs = [
        ToolDefinition(name='edit_file', description='edit', strict=None),
        ToolDefinition(name='read_file', description='read', strict=None),
        ToolDefinition(name='pinned', description='pinned', strict=True),
    ]
    output_defs = [
        ToolDefinition(name='final_result', description='output', strict=None),
    ]
    ctx = _dummy_run_context()

    default_cap = SetToolStrict(tools=['edit_file', 'final_result'])
    prepared_tools = await default_cap.prepare_tools(ctx, tool_defs)
    prepared_outputs = await default_cap.prepare_output_tools(ctx, output_defs)
    assert prepared_tools[0].strict is False
    assert prepared_tools[1].strict is None
    assert prepared_tools[2].strict is True
    assert prepared_outputs[0].strict is None

    opt_in_cap = SetToolStrict(strict=True, include_output_tools=True)
    strict_tools = await opt_in_cap.prepare_tools(ctx, tool_defs)
    strict_outputs = await opt_in_cap.prepare_output_tools(ctx, output_defs)
    assert strict_tools[0].strict is True
    assert strict_tools[1].strict is True
    assert strict_tools[2].strict is True
    assert strict_outputs[0].strict is True


async def test_capabilities_from_spec_and_composition() -> None:
    """Verify short and keyword `from_spec` loading and multi-instance composition."""
    short_report = ReportExhaustedRetries[None].from_spec(['edit_file'])
    assert short_report.tools == ['edit_file']
    short_strict = SetToolStrict[None].from_spec(False)
    assert short_strict.strict is False
    assert short_strict.include_output_tools is False

    short_agent = Agent.from_spec(
        {
            'capabilities': [
                {'ReportExhaustedRetries': ['_edit_tool']},
                {'SetToolStrict': False},
            ]
        },
        model=FunctionModel(_capture_strict_flags),
        tools=[_edit_tool, _read_tool],
        custom_capability_types=[ReportExhaustedRetries, SetToolStrict],
    )
    short_result = await short_agent.run('inspect')
    assert short_result.output == '_edit_tool=False,_read_tool=False'

    keyword_agent = Agent.from_spec(
        {
            'capabilities': [
                {'ReportExhaustedRetries': {'tools': ['_edit_tool']}},
                {'SetToolStrict': {'strict': False, 'tools': ['_edit_tool']}},
                {'SetToolStrict': {'strict': True, 'tools': ['_read_tool']}},
            ]
        },
        model=FunctionModel(_capture_strict_flags),
        tools=[_edit_tool, _read_tool],
        custom_capability_types=[ReportExhaustedRetries, SetToolStrict],
    )
    keyword_result = await keyword_agent.run('inspect')
    assert keyword_result.output == '_edit_tool=False,_read_tool=True'


async def test_report_exhausted_retries_filters_and_converts_errors() -> None:
    """Verify `ReportExhaustedRetries` converts only matching `ToolRetriesExceeded` errors."""
    assert ReportExhaustedRetries.get_serialization_name() == 'ReportExhaustedRetries'
    report_cap = ReportExhaustedRetries(tools=['edit_file'])
    edit_def = ToolDefinition(name='edit_file', description='edit', strict=None)
    read_def = ToolDefinition(name='read_file', description='read', strict=None)
    ctx = _dummy_run_context().attributed_to(report_cap)

    with pytest.raises(RuntimeError, match='unrelated'):
        await report_cap.on_tool_execute_error(
            ctx,
            call=ToolCallPart('edit_file', '{}'),
            tool_def=edit_def,
            args={},
            error=RuntimeError('unrelated'),
        )

    wrong_cause = ToolRetriesExceeded(
        'exceeded', 'edit_file', _EXPECTED_MAX_RETRIES, 'validation_error'
    )
    wrong_cause.__cause__ = ValueError('bad args')
    with pytest.raises(ToolRetriesExceeded, match='exceeded'):
        await report_cap.on_tool_execute_error(
            ctx,
            call=ToolCallPart('edit_file', '{}'),
            tool_def=edit_def,
            args={},
            error=wrong_cause,
        )

    excluded = ToolRetriesExceeded('exceeded', 'read_file', _EXPECTED_MAX_RETRIES, 'model_retry')
    excluded.__cause__ = ModelRetry('unreadable')
    with pytest.raises(ToolRetriesExceeded, match='exceeded'):
        await report_cap.on_tool_execute_error(
            ctx,
            call=ToolCallPart('read_file', '{}'),
            tool_def=read_def,
            args={},
            error=excluded,
        )

    exhausted = ToolRetriesExceeded('exceeded', 'edit_file', _EXPECTED_MAX_RETRIES, 'model_retry')
    exhausted.__cause__ = ModelRetry('old_text not found')
    with pytest.raises(ToolFailed, match=r'(?s)old_text not found.*retry limit \(2\)'):
        await report_cap.on_tool_execute_error(
            ctx,
            call=ToolCallPart('edit_file', '{}'),
            tool_def=edit_def,
            args={},
            error=exhausted,
        )


@pytest.mark.usefixtures('block_outbound_sockets')
async def test_report_exhausted_retries_annotates_execute_tool_span() -> None:
    """Verify offline `Agent` runs record recovery attributes and redact content when disabled."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    agent = Agent(
        FunctionModel(_retry_once_then_finish),
        retries=0,
        tools=[_always_retry_tool],
        capabilities=[
            Instrumentation(InstrumentationSettings(tracer_provider=provider)),
            ReportExhaustedRetries(),
        ],
    )

    try:
        result = await agent.run('edit the file')
        spans = list(exporter.get_finished_spans())
    finally:
        provider.shutdown()

    assert result.output == 'recovered after tool failure'
    tool_spans = [
        span
        for span in spans
        if (span.attributes or {}).get('gen_ai.operation.name') == 'execute_tool'
    ]
    assert len(tool_spans) == 1
    attributes = tool_spans[0].attributes or {}
    assert attributes.get('harness_evals.report_exhausted_retries.max_retries') == 0
    assert attributes.get('harness_evals.report_exhausted_retries.last_cause') == 'model_retry'

    redacted_exporter = InMemorySpanExporter()
    redacted_provider = TracerProvider()
    redacted_provider.add_span_processor(SimpleSpanProcessor(redacted_exporter))
    redacted_agent = Agent(
        FunctionModel(_retry_once_then_finish),
        retries=0,
        tools=[_always_retry_tool],
        capabilities=[
            Instrumentation(
                InstrumentationSettings(tracer_provider=redacted_provider, include_content=False)
            ),
            ReportExhaustedRetries(),
        ],
    )
    try:
        await redacted_agent.run('edit the file')
        redacted_spans = list(redacted_exporter.get_finished_spans())
    finally:
        redacted_provider.shutdown()

    for span in redacted_spans:
        assert 'old_text not found' not in repr(span.attributes)
        for event in span.events:
            assert 'old_text not found' not in repr(event.attributes)
