"""Tests for CLI parsing, secret redaction, scenario dispatch, and exit codes.

The CLI is invoked strictly in-process (`main(...)`, `parse_run_options(...)`)
with injected runners and `FunctionModel`, avoiding interpreter subprocess
overhead while verifying argument validation, formatting, and exit codes.
"""

from __future__ import annotations as _annotations

import functools
import io
from collections.abc import Sequence
from dataclasses import replace

import pytest
from pydantic import SecretStr
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from pydantic_ai_harness_evals import (
    InferenceEndpoint,
    SpanDiagnostics,
    VariantEvaluationSummary,
)
from pydantic_ai_harness_evals.cli import (
    EXIT_FAILURE,
    EXIT_OK,
    RunCommandOptions,
    build_argument_parser,
    main,
    parse_run_options,
    resolve_scenario_runner,
    run_file_editing_scenario,
)

_PORT_LLAMA = 8082
_EXPECTED_REQUEST_LIMIT = 16
_EXPECTED_MAX_TOKENS = 4096
_EXPECTED_REPEAT = 2
_EXPECTED_SUMMARY_COUNT = 2
_EXPECTED_INPUT_TOKENS = 100
_EXPECTED_OUTPUT_TOKENS = 20
_EXPECTED_CACHE_READ = 50


def _make_sample_summary(
    *,
    variant: str,
    passed: bool,
    error_type: str | None,
    error_message: str | None,
    cache_read_tokens: int = _EXPECTED_CACHE_READ,
    verification_failures: tuple[str, ...] = (),
) -> VariantEvaluationSummary:
    return VariantEvaluationSummary(
        scenario='file-editing',
        variant='baseline' if variant == 'baseline' else 'harness',
        engine='llama-cpp',
        model_name='Qwen3.5-9B-Instruct',
        passed=passed,
        passed_cases=1 if passed else 0,
        assertion_pass_rate=1.0 if passed else 0.4,
        error_type=error_type,
        error_message=error_message,
        diagnostics=SpanDiagnostics(
            requests=3,
            tool_attempts=2,
            tool_retries=1 if not passed else 0,
            argument_repairs=0 if not passed else 1,
            input_tokens=_EXPECTED_INPUT_TOKENS,
            output_tokens=_EXPECTED_OUTPUT_TOKENS,
            cache_read_tokens=cache_read_tokens,
        ),
        duration_seconds=0.25,
        verification_failures=verification_failures,
    )


async def _fake_runner(
    options: RunCommandOptions,
    *,
    summaries: Sequence[VariantEvaluationSummary],
) -> Sequence[VariantEvaluationSummary]:
    del options
    return summaries


def _offline_text_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    del messages, info
    return ModelResponse(parts=[TextPart('done')])


def test_cli_parser_validation_and_secret_redaction() -> None:
    """Verify CLI parser derives choices, validates positive ints, and redacts api keys."""
    parser = build_argument_parser()
    assert parser.prog == 'harness-evals'

    base_args = [
        'run',
        '--scenario',
        'file-editing',
        '--engine',
        'llama-cpp',
        '--base-url',
        f'http://127.0.0.1:{_PORT_LLAMA}/v1',
        '--model',
        'Qwen3.5-9B-Instruct',
    ]
    parsed = parse_run_options(
        [
            *base_args,
            '--api-key',
            'secret',
            '--request-limit',
            str(_EXPECTED_REQUEST_LIMIT),
            '--max-tokens',
            str(_EXPECTED_MAX_TOKENS),
            '--repeat',
            '2',
            '--send-to-logfire',
            'always',
            '--require-harness-pass',
        ]
    )
    assert parsed.endpoint.engine == 'llama-cpp'
    assert isinstance(parsed.endpoint.api_key, SecretStr)
    assert parsed.endpoint.api_key.get_secret_value() == 'secret'
    assert 'secret' not in repr(parsed)
    assert parsed.request_limit == _EXPECTED_REQUEST_LIMIT
    assert parsed.max_tokens == _EXPECTED_MAX_TOKENS
    assert parsed.repeat == _EXPECTED_REPEAT
    assert parsed.send_to_logfire is True
    assert parsed.require_harness_pass is True

    default_parsed = parse_run_options([*base_args, '--send-to-logfire', 'never'])
    assert default_parsed.endpoint.api_key is None
    assert default_parsed.send_to_logfire is False
    assert parse_run_options([*base_args, '--api-key', '   ']).endpoint.api_key is None
    assert parse_run_options(base_args).send_to_logfire == 'if-token-present'

    with pytest.raises(SystemExit):
        parse_run_options([*base_args, '--request-limit', '0'])
    with pytest.raises(SystemExit):
        parse_run_options([*base_args, '--max-tokens', 'not-an-int'])
    with pytest.raises(SystemExit):
        parse_run_options([*base_args, '--repeat', '0'])
    with pytest.raises(SystemExit):
        parse_run_options(
            [
                'run',
                '--scenario',
                'file-editing',
                '--engine',
                'llama-cpp',
                '--base-url',
                f'127.0.0.1:{_PORT_LLAMA}/v1',
                '--model',
                'Qwen3.5-9B-Instruct',
            ]
        )


def test_run_command_options_validates_invariants() -> None:
    """Reject non-positive or boolean numeric limits on `RunCommandOptions`."""
    endpoint = InferenceEndpoint(
        engine='llama-cpp',
        base_url=f'http://127.0.0.1:{_PORT_LLAMA}/v1',
        model_name='Qwen3.5-9B-Instruct',
    )
    with pytest.raises(ValueError, match='`request_limit` must be a positive integer'):
        RunCommandOptions(
            scenario='file-editing',
            endpoint=endpoint,
            request_limit=0,
        )
    with pytest.raises(ValueError, match='`tool_calls_limit` must be a positive integer'):
        RunCommandOptions(
            scenario='file-editing',
            endpoint=endpoint,
            tool_calls_limit=False,
        )
    with pytest.raises(ValueError, match='`max_tokens` must be a positive integer'):
        RunCommandOptions(
            scenario='file-editing',
            endpoint=endpoint,
            max_tokens=-1,
        )
    with pytest.raises(ValueError, match='`repeat` must be a positive integer'):
        RunCommandOptions(
            scenario='file-editing',
            endpoint=endpoint,
            repeat=0,
        )
    with pytest.raises(ValueError, match='`max_tokens` must be a positive integer'):
        RunCommandOptions(
            scenario='file-editing',
            endpoint=endpoint,
            max_tokens=1.5,  # pyright: ignore[reportArgumentType]
        )


@pytest.mark.usefixtures('block_outbound_sockets')
async def test_run_file_editing_scenario_offline() -> None:
    """Verify scenario registry dispatch and offline execution of the default runner."""
    assert resolve_scenario_runner('file-editing') is run_file_editing_scenario

    offline_options = parse_run_options(
        [
            'run',
            '--scenario',
            'file-editing',
            '--engine',
            'llama-cpp',
            '--base-url',
            f'http://127.0.0.1:{_PORT_LLAMA}/v1',
            '--model',
            'Qwen3.5-9B-Instruct',
            '--send-to-logfire',
            'never',
        ]
    )
    live_summaries = await run_file_editing_scenario(
        offline_options,
        model=FunctionModel(_offline_text_model),
    )
    assert len(live_summaries) == _EXPECTED_SUMMARY_COUNT
    assert live_summaries[0].variant == 'baseline'
    assert live_summaries[1].variant == 'harness'


def test_cli_main_exit_codes_and_details() -> None:
    """Verify Markdown table output, combined details, and `--require-harness-pass` exit codes."""
    base_args = [
        'run',
        '--scenario',
        'file-editing',
        '--engine',
        'llama-cpp',
        '--base-url',
        f'http://127.0.0.1:{_PORT_LLAMA}/v1',
        '--model',
        'Qwen3.5-9B-Instruct',
        '--send-to-logfire',
        'never',
    ]
    baseline_summary = _make_sample_summary(
        variant='baseline',
        passed=False,
        error_type='ToolRetries|Exceeded\nNow',
        error_message='Exceeded max retries',
        cache_read_tokens=0,
        verification_failures=('vat mismatch',),
    )
    harness_pass = replace(
        _make_sample_summary(
            variant='harness',
            passed=True,
            error_type=None,
            error_message=None,
        ),
        trace_id='trace-harness-1',
    )
    harness_fail = _make_sample_summary(
        variant='harness',
        passed=False,
        error_type='OutputRetriesExceeded',
        error_message='Bad output',
    )

    ok_buffer = io.StringIO()
    ok_code = main(
        [*base_args, '--require-harness-pass'],
        runner=functools.partial(_fake_runner, summaries=(baseline_summary, harness_pass)),
        stdout=ok_buffer,
    )
    ok_output = ok_buffer.getvalue()
    assert ok_code == EXIT_OK
    assert '[baseline] details: Exceeded max retries | vat mismatch' in ok_output
    assert '[harness] trace_id: trace-harness-1' in ok_output
    assert '| llama-cpp | Qwen3.5-9B-Instruct | baseline | no | 0/1 | 40% |' in ok_output

    fail_code = main(
        [*base_args, '--require-harness-pass'],
        runner=functools.partial(_fake_runner, summaries=(baseline_summary, harness_fail)),
        stdout=io.StringIO(),
    )
    assert fail_code == EXIT_FAILURE
    missing_harness_code = main(
        [*base_args, '--require-harness-pass'],
        runner=functools.partial(_fake_runner, summaries=(baseline_summary,)),
        stdout=io.StringIO(),
    )
    assert missing_harness_code == EXIT_FAILURE
    assert (
        main(
            base_args,
            runner=functools.partial(_fake_runner, summaries=(baseline_summary, harness_fail)),
            stdout=io.StringIO(),
        )
        == EXIT_OK
    )


@pytest.mark.usefixtures('block_outbound_sockets')
def test_cli_demo_runs_offline_and_diverges() -> None:
    """Verify `harness-evals demo` runs offline with baseline failing and harness passing."""
    output_buffer = io.StringIO()
    exit_code = main(['demo', '--require-harness-pass'], stdout=output_buffer)
    output = output_buffer.getvalue()
    assert exit_code == EXIT_OK
    assert '| llama-cpp | offline-demo-model | baseline | no | 0/1 |' in output
    assert '| llama-cpp | offline-demo-model | harness | yes | 1/1 | 100% |' in output
    assert 'ToolRetriesExceeded' in output
