"""Command-line interface for `pydantic-ai-harness-evals`."""

from __future__ import annotations as _annotations

import argparse
import asyncio
import sys
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, TextIO, get_args

from pydantic import SecretStr, TypeAdapter
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings

from pydantic_ai_harness_evals.providers import InferenceEndpoint, InferenceEngine
from pydantic_ai_harness_evals.reporting import (
    VariantEvaluationSummary,
    format_comparison_markdown,
)
from pydantic_ai_harness_evals.scenarios.file_editing import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_REPEAT,
    DEFAULT_REQUEST_LIMIT,
    DEFAULT_TOOL_CALLS_LIMIT,
    FILE_EDITING_SCENARIO,
    FileEditingEvaluationConfig,
    compare_file_editing,
)
from pydantic_ai_harness_evals.scenarios.file_editing_demo import run_offline_file_editing_demo
from pydantic_ai_harness_evals.telemetry import LogfireSendMode

__all__ = (
    'EXIT_FAILURE',
    'EXIT_OK',
    'LogfireCliMode',
    'RunCommandOptions',
    'ScenarioName',
    'ScenarioRunner',
    'build_argument_parser',
    'main',
    'parse_run_options',
    'resolve_scenario_runner',
    'run_file_editing_scenario',
)

EXIT_OK = 0
"""Process exit code indicating successful CLI execution."""
EXIT_FAILURE = 1
"""Process exit code returned when `--require-harness-pass` fails."""

ScenarioName = Literal['file-editing']
"""Supported scenario identifier accepted by `harness-evals run --scenario`."""

LogfireCliMode = Literal['if-token-present', 'always', 'never']
"""String CLI representation of `LogfireSendMode`."""

ScenarioRunner = Callable[['RunCommandOptions'], Awaitable[Sequence[VariantEvaluationSummary]]]
"""Async callable executing one registered evaluation scenario comparison."""

_SCENARIO_ADAPTER: TypeAdapter[ScenarioName] = TypeAdapter(ScenarioName)
_ENGINE_ADAPTER: TypeAdapter[InferenceEngine] = TypeAdapter(InferenceEngine)
_LOGFIRE_CLI_ADAPTER: TypeAdapter[LogfireCliMode] = TypeAdapter(LogfireCliMode)
_LOGFIRE_MODE_MAP: Mapping[LogfireCliMode, LogfireSendMode] = {
    'always': True,
    'never': False,
    'if-token-present': 'if-token-present',
}


@dataclass(frozen=True, slots=True, kw_only=True)
class RunCommandOptions:
    """Validated CLI arguments for running an evaluation scenario comparison."""

    scenario: ScenarioName
    """Registered scenario name to run."""
    endpoint: InferenceEndpoint
    """Validated inference server endpoint and credentials."""
    request_limit: int = DEFAULT_REQUEST_LIMIT
    """Maximum model requests allowed per evaluated case."""
    tool_calls_limit: int = DEFAULT_TOOL_CALLS_LIMIT
    """Maximum tool calls allowed per evaluated case."""
    max_tokens: int = DEFAULT_MAX_TOKENS
    """Completion token limit forwarded in `ModelSettings`."""
    repeat: int = DEFAULT_REPEAT
    """Number of times to repeat each case via `pydantic-evals`."""
    send_to_logfire: LogfireSendMode = 'if-token-present'
    """Resolved Logfire export policy."""
    require_harness_pass: bool = False
    """Whether a failing or missing harness variant returns `EXIT_FAILURE`."""

    def __post_init__(self) -> None:
        """Validate strictly positive non-boolean integer limits."""
        for name, value in (
            ('request_limit', self.request_limit),
            ('tool_calls_limit', self.tool_calls_limit),
            ('max_tokens', self.max_tokens),
            ('repeat', self.repeat),
        ):
            _require_positive_int(name, value)


def build_argument_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser.

    Returns:
        Configured `argparse.ArgumentParser` supporting the `run` subcommand.
    """
    parser = argparse.ArgumentParser(
        prog='harness-evals',
        description='Compare baseline `pydantic-ai` agents against `pydantic-ai-harness` stacks.',
    )
    subparsers = parser.add_subparsers(dest='command', required=True)
    run_parser = subparsers.add_parser(
        'run',
        help='Run baseline vs. harness evaluations for a named scenario.',
    )
    run_parser.add_argument(
        '--scenario',
        choices=get_args(ScenarioName),
        default=FILE_EDITING_SCENARIO,
        help='Evaluation scenario to execute.',
    )
    run_parser.add_argument(
        '--engine',
        choices=get_args(InferenceEngine),
        required=True,
        help='Target local or self-hosted inference engine adapter.',
    )
    run_parser.add_argument(
        '--base-url',
        required=True,
        help='HTTP(S) base URL of the inference server.',
    )
    run_parser.add_argument(
        '--model',
        required=True,
        help='Model identifier exposed by the inference server.',
    )
    run_parser.add_argument(
        '--api-key',
        help='Optional API key passed to the provider client.',
    )
    run_parser.add_argument(
        '--request-limit',
        type=_positive_int,
        default=DEFAULT_REQUEST_LIMIT,
        help='Maximum model requests allowed per evaluated case.',
    )
    run_parser.add_argument(
        '--tool-calls-limit',
        type=_positive_int,
        default=DEFAULT_TOOL_CALLS_LIMIT,
        help='Maximum tool calls allowed per evaluated case.',
    )
    run_parser.add_argument(
        '--max-tokens',
        type=_positive_int,
        default=DEFAULT_MAX_TOKENS,
        help='Completion token limit forwarded in `ModelSettings`.',
    )
    run_parser.add_argument(
        '--repeat',
        type=_positive_int,
        default=DEFAULT_REPEAT,
        help='Number of times to repeat each case via `pydantic-evals`.',
    )
    run_parser.add_argument(
        '--send-to-logfire',
        choices=get_args(LogfireCliMode),
        default='if-token-present',
        help='Pydantic Logfire export policy (`if-token-present`, `always`, or `never`).',
    )
    run_parser.add_argument(
        '--require-harness-pass',
        action='store_true',
        help='Exit with code 1 when any `harness` variant fails evaluation.',
    )
    demo_parser = subparsers.add_parser(
        'demo',
        help='Run the deterministic offline A/B demonstration without a model server.',
    )
    demo_parser.add_argument(
        '--scenario',
        choices=get_args(ScenarioName),
        default=FILE_EDITING_SCENARIO,
        help='Evaluation scenario to demonstrate.',
    )
    demo_parser.add_argument(
        '--repeat',
        type=_positive_int,
        default=DEFAULT_REPEAT,
        help='Number of times to repeat each case via `pydantic-evals`.',
    )
    demo_parser.add_argument(
        '--require-harness-pass',
        action='store_true',
        help='Exit with code 1 when any `harness` variant fails evaluation.',
    )
    return parser


def parse_run_options(argv: Sequence[str] | None = None) -> RunCommandOptions:
    """Parse CLI arguments into a typed `RunCommandOptions` value object.

    Args:
        argv: Optional argument sequence; defaults to `sys.argv[1:]`.

    Returns:
        Validated `RunCommandOptions` ready for scenario dispatch.
    """
    parser = build_argument_parser()
    namespace = parser.parse_args(list(argv) if argv is not None else None)
    raw_api_key: object = namespace.api_key
    cleaned_api_key = str(raw_api_key).strip() if raw_api_key else ''
    api_key = SecretStr(cleaned_api_key) if cleaned_api_key else None
    cli_logfire_mode = _LOGFIRE_CLI_ADAPTER.validate_python(namespace.send_to_logfire)
    try:
        endpoint = InferenceEndpoint(
            engine=_ENGINE_ADAPTER.validate_python(namespace.engine),
            base_url=str(namespace.base_url),
            model_name=str(namespace.model),
            api_key=api_key,
        )
    except ValueError as error:
        parser.error(str(error))
    return RunCommandOptions(
        scenario=_SCENARIO_ADAPTER.validate_python(namespace.scenario),
        endpoint=endpoint,
        request_limit=int(namespace.request_limit),
        tool_calls_limit=int(namespace.tool_calls_limit),
        max_tokens=int(namespace.max_tokens),
        repeat=int(namespace.repeat),
        send_to_logfire=_LOGFIRE_MODE_MAP[cli_logfire_mode],
        require_harness_pass=bool(namespace.require_harness_pass),
    )


async def run_file_editing_scenario(
    options: RunCommandOptions,
    *,
    model: Model | None = None,
) -> Sequence[VariantEvaluationSummary]:
    """Execute the `file-editing` scenario comparison for the given CLI options.

    Args:
        options: Validated CLI options for endpoint, budgets, and telemetry.
        model: Optional injected `Model` for deterministic offline execution.

    Returns:
        Two-element sequence containing the baseline and harness summaries.
    """
    config = FileEditingEvaluationConfig(
        endpoint=options.endpoint,
        model=model,
        model_settings=ModelSettings(temperature=0.0, max_tokens=options.max_tokens),
        request_limit=options.request_limit,
        tool_calls_limit=options.tool_calls_limit,
        repeat=options.repeat,
        send_to_logfire=options.send_to_logfire,
    )
    comparison = await compare_file_editing(config)
    return (comparison.baseline_summary, comparison.harness_summary)


_SCENARIO_RUNNERS: Mapping[ScenarioName, ScenarioRunner] = {
    FILE_EDITING_SCENARIO: run_file_editing_scenario,
}
"""Registry mapping supported CLI scenario names to their async runners."""


def resolve_scenario_runner(scenario: ScenarioName) -> ScenarioRunner:
    """Look up the registered async runner for a validated scenario name.

    Args:
        scenario: Validated `ScenarioName` identifier.

    Returns:
        Registered async `ScenarioRunner` callable.
    """
    return _SCENARIO_RUNNERS[scenario]


def main(
    argv: Sequence[str] | None = None,
    *,
    runner: ScenarioRunner | None = None,
    stdout: TextIO | None = None,
) -> int:
    """Execute the CLI and write a comparison table with per-variant diagnostics.

    Args:
        argv: Optional argument sequence; defaults to `sys.argv[1:]`.
        runner: Optional injected `ScenarioRunner` for in-process testing.
        stdout: Optional output stream; defaults to `sys.stdout`.

    Returns:
        `EXIT_OK` (`0`), or `EXIT_FAILURE` (`1`) when `--require-harness-pass` fails.
    """
    parser = build_argument_parser()
    namespace = parser.parse_args(list(argv) if argv is not None else None)
    if namespace.command == 'demo' and runner is None:
        comparison = asyncio.run(run_offline_file_editing_demo(repeat=int(namespace.repeat)))
        summaries: Sequence[VariantEvaluationSummary] = (
            comparison.baseline_summary,
            comparison.harness_summary,
        )
        require_pass = bool(namespace.require_harness_pass)
    else:
        options = parse_run_options(argv)
        active_runner = runner if runner is not None else resolve_scenario_runner(options.scenario)
        summaries = asyncio.run(_invoke_runner(active_runner, options))
        require_pass = options.require_harness_pass

    stream = stdout if stdout is not None else sys.stdout
    stream.write(format_comparison_markdown(summaries) + '\n')
    for summary in summaries:
        detail = _format_summary_details(summary)
        if detail:
            stream.write(f'[{summary.variant}] details: {detail}\n')
        if summary.trace_id:
            stream.write(f'[{summary.variant}] trace_id: {summary.trace_id}\n')

    harness_summaries = [item for item in summaries if item.variant == 'harness']
    if require_pass and (
        not harness_summaries or any(not item.passed for item in harness_summaries)
    ):
        return EXIT_FAILURE
    return EXIT_OK


async def _invoke_runner(
    runner: ScenarioRunner,
    options: RunCommandOptions,
) -> Sequence[VariantEvaluationSummary]:
    """Await `runner(options)` inside a concrete `Coroutine` required by `asyncio.run`."""
    return await runner(options)


def _require_positive_int(name: str, value: object) -> None:
    """Raise `ValueError` unless `value` is a strictly positive non-boolean integer."""
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f'`{name}` must be a positive integer, got {value!r}')


def _positive_int(raw_value: str) -> int:
    """Parse `raw_value` as a strictly positive integer for `argparse`."""
    try:
        parsed = int(raw_value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f'expected a positive integer, got {raw_value!r}'
        ) from error
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f'expected a positive integer, got {raw_value!r}')
    return parsed


def _format_summary_details(summary: VariantEvaluationSummary) -> str:
    """Join error and verification-failure details for one variant summary line."""
    parts: list[str] = []
    if summary.error_message:
        parts.append(summary.error_message)
    if summary.verification_failures:
        parts.append('; '.join(summary.verification_failures))
    return ' | '.join(parts)
