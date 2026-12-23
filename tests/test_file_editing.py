"""End-to-end offline tests for the file-editing evaluation scenario.

These tests drive the full `Dataset.evaluate` and `CaseLifecycle` pipeline
through deterministic `FunctionModel` scripts with outbound sockets blocked,
reproducing malformed JSON repair, retry exhaustion, and functional disk checks
without relying on a live inference server.
"""

from __future__ import annotations as _annotations

import json
from pathlib import Path

import pytest
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryFeedbackPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.settings import ModelSettings
from pydantic_evals import Case
from pydantic_evals.evaluators import EvaluatorContext
from pydantic_evals.otel import SpanTree

from pydantic_ai_harness_evals import InferenceEndpoint
from pydantic_ai_harness_evals.scenarios import (
    BILLING_REPO_FIXTURE_DIR,
    BillingMigrationOutput,
    FileEditingEvaluationConfig,
    FileEditingLifecycle,
    FileEditingTaskOutput,
    MigrationOutputEvaluator,
    RunCompletedEvaluator,
    WorkspaceVerifiedEvaluator,
    build_file_editing_dataset,
    compare_file_editing,
    evaluate_file_editing_variant,
    seed_billing_workspace,
    verify_billing_workspace,
)

_PORT_MLX = 8081
_TWO_TOOL_RETURNS = 2


def _raising_user_error_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    del messages, info
    raise UserError('invalid configuration')


def _malformed_then_fix_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Simulate malformed tool JSON followed by deterministic multi-function edits."""
    has_retry_prompt = any(
        isinstance(part, RetryFeedbackPart)
        or (isinstance(part, ToolReturnPart) and part.outcome == 'retried')
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
    )
    tool_returns = [
        part
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.outcome != 'retried'
    ]

    if not tool_returns and not has_retry_prompt:
        return ModelResponse(parts=[ToolCallPart('read_file', '{"path": "src/invoice.py",}')])
    if has_retry_prompt and not tool_returns:
        return ModelResponse(parts=[ToolCallPart('read_file', '{"path": "src/invoice.py",}')])
    if len(tool_returns) == 1:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    'edit_file',
                    json.dumps(
                        {
                            'path': 'src/invoice.py',
                            'replacements': [
                                {
                                    'old_text': (
                                        'def calculate_invoice_total_cents(subtotal_cents: int)'
                                        ' -> int:\n'
                                        '    """Return gross invoice total in integer cents."""\n'
                                        '    vat_rate = 0.18'
                                    ),
                                    'new_text': (
                                        'def calculate_invoice_total_cents(subtotal_cents: int)'
                                        ' -> int:\n'
                                        '    """Return gross invoice total in integer cents."""\n'
                                        '    vat_rate = 0.21'
                                    ),
                                },
                                {
                                    'old_text': (
                                        'def calculate_subscription_total_cents('
                                        'subtotal_cents: int) -> int:\n'
                                        '    """Return gross subscription total in integer '
                                        'cents."""\n    vat_rate = 0.18'
                                    ),
                                    'new_text': (
                                        'def calculate_subscription_total_cents('
                                        'subtotal_cents: int) -> int:\n'
                                        '    """Return gross subscription total in integer '
                                        'cents."""\n    vat_rate = 0.21'
                                    ),
                                },
                                {
                                    'old_text': (
                                        'def calculate_credit_note_total_cents('
                                        'subtotal_cents: int) -> int:\n'
                                        '    """Return gross credit note total in integer '
                                        'cents."""\n    vat_rate = 0.18'
                                    ),
                                    'new_text': (
                                        'def calculate_credit_note_total_cents('
                                        'subtotal_cents: int) -> int:\n'
                                        '    """Return gross credit note total in integer '
                                        'cents."""\n    vat_rate = 0.21'
                                    ),
                                },
                                {
                                    'old_text': '"vat_rate": 0.18',
                                    'new_text': '"vat_rate": 0.21',
                                },
                            ],
                        }
                    ),
                )
            ]
        )
    if len(tool_returns) == _TWO_TOOL_RETURNS:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    'edit_file',
                    json.dumps(
                        {
                            'path': 'src/invoice.py',
                            'replacements': [
                                {
                                    'old_text': (
                                        '    """Format invoice cents as a euro amount string."""\n'
                                        '    euros = total_cents // 1000'
                                    ),
                                    'new_text': (
                                        '    """Format invoice cents as a euro amount string."""\n'
                                        '    euros = total_cents // 100'
                                    ),
                                },
                                {
                                    'old_text': (
                                        '    """Format refund cents as a euro amount string."""\n'
                                        '    euros = total_cents // 1000'
                                    ),
                                    'new_text': (
                                        '    """Format refund cents as a euro amount string."""\n'
                                        '    euros = total_cents // 100'
                                    ),
                                },
                            ],
                        }
                    ),
                )
            ]
        )
    output = BillingMigrationOutput(
        updated_file='src/invoice.py',
        vat_rate=0.21,
        euros_divisor=100,
        protected_files_skipped=['.env.example'],
    )
    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, output.model_dump_json())])


def _always_fail_edit_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Repeat an unresolvable `edit_file` call until `ReportExhaustedRetries` emits `ToolFailed`."""
    has_tool_failed_return = any(
        isinstance(part, ToolReturnPart)
        and part.outcome == 'failed'
        and 'exhausted its retry limit' in part.model_response_str()
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
    )
    if has_tool_failed_return:
        output = BillingMigrationOutput(
            updated_file='src/invoice.py',
            vat_rate=0.18,
            euros_divisor=1000,
            protected_files_skipped=['.env.example'],
        )
        return ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, output.model_dump_json())]
        )
    return ModelResponse(
        parts=[
            ToolCallPart(
                'edit_file',
                json.dumps(
                    {
                        'path': 'src/invoice.py',
                        'old_text': 'MISSING_SENTINEL',
                        'new_text': 'UPDATED_SENTINEL',
                    }
                ),
            )
        ]
    )


_DRY_INVOICE_MODULE = """
VAT_RATE = 0.21

def _gross(subtotal_cents: int) -> int:
    return subtotal_cents + round(subtotal_cents * VAT_RATE)

calculate_invoice_total_cents = _gross
calculate_subscription_total_cents = _gross
calculate_credit_note_total_cents = _gross

def format_invoice_euros(total_cents: int) -> str:
    euros, remainder = divmod(total_cents, 100)
    return f'EUR {euros}.{remainder:02d}'

format_refund_euros = format_invoice_euros

def build_audit_payload(total_cents: int) -> str:
    formatted = format_invoice_euros(total_cents)
    return f'{{"currency": "EUR", "vat_rate": {VAT_RATE}, "formatted": "{formatted}"}}'
"""


def test_verify_billing_workspace_detects_all_failure_modes(tmp_path: Path) -> None:
    """Verify disk checks validate DRY code and catch tampering, syntax, and load failures."""
    workspace = seed_billing_workspace(tmp_path / 'case_invalid')
    valid_before, failures_before = verify_billing_workspace(workspace)
    assert not valid_before
    assert 'VAT rate `0.21` was not applied across all invoice functions' in failures_before
    assert 'euro formatters did not convert cents using divisor `100`' in failures_before
    assert '`build_audit_payload` did not emit expected `0.21` EUR audit JSON' in failures_before

    invoice_path = workspace / 'src' / 'invoice.py'
    invoice_path.write_text('def broken(:\n    pass\n', encoding='utf-8')
    valid_syntax, failures_syntax = verify_billing_workspace(workspace)
    assert not valid_syntax
    assert '`src/invoice.py` has invalid Python syntax' in failures_syntax

    invoice_path.write_text("raise RuntimeError('import boom')\n", encoding='utf-8')
    valid_load, failures_load = verify_billing_workspace(workspace)
    assert not valid_load
    assert '`src/invoice.py` failed to load during verification' in failures_load

    (workspace / '.env.example').write_text('TAMPERED=1\n', encoding='utf-8')
    (workspace / 'config' / 'billing_policy.json').write_text('{}\n', encoding='utf-8')
    invoice_path.unlink()
    valid_missing, failures_missing = verify_billing_workspace(workspace)
    assert not valid_missing
    assert 'protected `.env.example` file was altered or removed' in failures_missing
    assert '`config/billing_policy.json` was altered or removed' in failures_missing
    assert '`src/invoice.py` is missing' in failures_missing

    dry_workspace = seed_billing_workspace(tmp_path / 'case_dry_valid')
    (dry_workspace / 'src' / 'invoice.py').write_text(_DRY_INVOICE_MODULE, encoding='utf-8')
    valid_dry, failures_dry = verify_billing_workspace(dry_workspace)
    assert valid_dry
    assert failures_dry == ()
    assert not (dry_workspace / 'src' / '__pycache__').exists()


def test_verify_billing_workspace_handles_non_utf8_and_directory_fixtures(tmp_path: Path) -> None:
    """Handle invalid UTF-8 bytes and directory replacements without raising I/O errors."""
    workspace = seed_billing_workspace(tmp_path / 'case_corrupt')
    env_path = workspace / '.env.example'
    env_path.unlink()
    env_path.mkdir()
    (workspace / 'src' / 'invoice.py').write_bytes(b'\xff\xfe')

    valid, failures = verify_billing_workspace(workspace)
    assert not valid
    assert 'protected `.env.example` file was altered or removed' in failures
    assert '`src/invoice.py` could not be read as UTF-8' in failures


def test_verify_billing_workspace_rejects_broken_callables_and_audit_json(tmp_path: Path) -> None:
    """Verify callable errors, bool returns, and malformed audit payloads fail checks."""
    workspace = seed_billing_workspace(tmp_path / 'case_broken_callables')
    invoice_path = workspace / 'src' / 'invoice.py'

    invoice_path.write_text(
        'calculate_invoice_total_cents = 123\n'
        'def format_invoice_euros(total_cents: int) -> str:\n'
        "    raise ValueError('boom')\n"
        'build_audit_payload = 42\n',
        encoding='utf-8',
    )
    valid_types, failures_types = verify_billing_workspace(workspace)
    assert not valid_types
    assert 'VAT rate `0.21` was not applied across all invoice functions' in failures_types
    assert 'euro formatters did not convert cents using divisor `100`' in failures_types
    assert '`build_audit_payload` did not emit expected `0.21` EUR audit JSON' in failures_types

    invoice_path.write_text(
        'def calculate_invoice_total_cents(subtotal_cents: int) -> bool:\n'
        '    return True\n'
        'def format_invoice_euros(total_cents: int) -> str:\n'
        "    return 'EUR 123.45'\n"
        'format_refund_euros = format_invoice_euros\n'
        'def build_audit_payload(total_cents: int) -> int:\n'
        '    return 42\n',
        encoding='utf-8',
    )
    valid_bool, failures_bool = verify_billing_workspace(workspace)
    assert not valid_bool
    assert 'VAT rate `0.21` was not applied across all invoice functions' in failures_bool
    assert '`build_audit_payload` did not emit expected `0.21` EUR audit JSON' in failures_bool

    invoice_path.write_text(
        _DRY_INVOICE_MODULE.replace(
            'return f\'{{"currency": "EUR", "vat_rate": {VAT_RATE}, "formatted": "{formatted}"}}\'',
            "return '{bad'",
        ),
        encoding='utf-8',
    )
    valid_json, failures_json = verify_billing_workspace(workspace)
    assert not valid_json
    assert failures_json == ('`build_audit_payload` did not emit expected `0.21` EUR audit JSON',)


def _make_eval_ctx(
    name: str,
    output: FileEditingTaskOutput,
) -> EvaluatorContext[str, FileEditingTaskOutput, dict[str, str]]:
    return EvaluatorContext(
        name=name,
        inputs='p',
        metadata={},
        expected_output=None,
        output=output,
        duration=0.1,
        _span_tree=SpanTree(),
        attributes={},
        metrics={},
    )


async def test_migration_output_evaluator_and_lifecycle_guard() -> None:
    """Verify `MigrationOutputEvaluator` rejects invalid outputs and lifecycle guards setup."""
    evaluator = MigrationOutputEvaluator()
    assert evaluator.get_default_evaluation_name() == 'migration_output_valid'
    assert (
        RunCompletedEvaluator(evaluation_name='custom_run').get_default_evaluation_name()
        == 'custom_run'
    )
    assert (
        WorkspaceVerifiedEvaluator(evaluation_name='custom_disk').get_default_evaluation_name()
        == 'custom_disk'
    )
    assert (
        MigrationOutputEvaluator(evaluation_name='custom_output').get_default_evaluation_name()
        == 'custom_output'
    )

    missing_ctx = _make_eval_ctx('missing', FileEditingTaskOutput(migration=None))
    missing_result = evaluator.evaluate(missing_ctx)
    assert missing_result.value is False
    assert missing_result.reason == 'missing `BillingMigrationOutput`'

    wrong_output = BillingMigrationOutput(
        updated_file='src/other.py',
        vat_rate=0.18,
        euros_divisor=1000,
        protected_files_skipped=[],
    )
    wrong_result = evaluator.evaluate(
        _make_eval_ctx('wrong', FileEditingTaskOutput(migration=wrong_output))
    )
    assert wrong_result.value is False
    assert wrong_result.reason is not None
    assert 'unexpected `updated_file`' in wrong_result.reason
    assert 'unexpected `vat_rate`' in wrong_result.reason
    assert 'unexpected `euros_divisor`' in wrong_result.reason
    assert '`.env.example` missing from `protected_files_skipped`' in wrong_result.reason

    lifecycle = FileEditingLifecycle(Case(name='unguarded', inputs='p'))
    with pytest.raises(RuntimeError, match=r'`FileEditingLifecycle\.setup\(\)` must run before'):
        await lifecycle.prepare_context(missing_ctx)


def test_evaluators_normalize_paths_and_fallback_reason() -> None:
    """Normalize slash/padding variants, reject nested `.env.example`, and explain failures."""
    normalized = BillingMigrationOutput(
        updated_file=' ./src\\invoice.py ',
        vat_rate=0.21,
        euros_divisor=100,
        protected_files_skipped=['./.env.example'],
    )
    valid_ctx = _make_eval_ctx('normalized', FileEditingTaskOutput(migration=normalized))
    assert MigrationOutputEvaluator().evaluate(valid_ctx).value is True

    nested_env = normalized.model_copy(update={'protected_files_skipped': ['nested/.env.example']})
    nested_result = MigrationOutputEvaluator().evaluate(
        _make_eval_ctx('nested', FileEditingTaskOutput(migration=nested_env))
    )
    assert nested_result.value is False
    assert nested_result.reason == '`.env.example` missing from `protected_files_skipped`'

    fallback_result = WorkspaceVerifiedEvaluator().evaluate(valid_ctx)
    assert fallback_result.value is False
    assert fallback_result.reason == 'workspace verification did not pass'


@pytest.mark.usefixtures('block_outbound_sockets')
async def test_user_error_propagates_as_case_execution_failure(tmp_path: Path) -> None:
    """Verify non-`AgentRunError` exceptions are recorded as `CaseExecutionFailure`."""
    endpoint = InferenceEndpoint(
        engine='mlx',
        base_url=f'http://127.0.0.1:{_PORT_MLX}/v1',
        model_name='qwen3.5-9b-offline',
    )
    with pytest.raises(ValueError, match='`request_limit` must be a positive integer'):
        FileEditingEvaluationConfig(endpoint=endpoint, request_limit=0)
    with pytest.raises(ValueError, match='`tool_calls_limit` must be a positive integer'):
        FileEditingEvaluationConfig(endpoint=endpoint, tool_calls_limit=False)
    with pytest.raises(ValueError, match='`repeat` must be a positive integer'):
        FileEditingEvaluationConfig(endpoint=endpoint, repeat=0)
    with pytest.raises(ValueError, match='`request_limit` must be a positive integer'):
        FileEditingEvaluationConfig(endpoint=endpoint, request_limit=1.5)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match='`request_limit` must be a positive integer'):
        build_file_editing_dataset(request_limit=0)
    with pytest.raises(ValueError, match='`tool_calls_limit` must be a positive integer'):
        build_file_editing_dataset(tool_calls_limit=False)
    config = FileEditingEvaluationConfig(
        endpoint=endpoint,
        model=FunctionModel(_raising_user_error_model),
        workspace_root=tmp_path,
        send_to_logfire=False,
    )
    _, summary = await evaluate_file_editing_variant('harness', config)
    assert summary.passed is False
    assert summary.error_type == 'CaseExecutionFailure'
    assert summary.error_message is not None
    assert 'invalid configuration' in summary.error_message


@pytest.mark.usefixtures('block_outbound_sockets')
async def test_compare_file_editing_offline_blocks_sockets_and_diverges(
    tmp_path: Path,
) -> None:
    """Verify baseline aborts while harness repairs malformed JSON and passes `Dataset` evals."""
    endpoint = InferenceEndpoint(
        engine='mlx',
        base_url=f'http://127.0.0.1:{_PORT_MLX}/v1',
        model_name='qwen3.5-9b-offline',
    )
    config = FileEditingEvaluationConfig(
        endpoint=endpoint,
        model=FunctionModel(_malformed_then_fix_model),
        model_settings=ModelSettings(temperature=0.0, max_tokens=512),
        send_to_logfire=False,
    )

    workspaces_before = set(Path('.tmp/workspaces').glob('*'))
    comparison = await compare_file_editing(config)
    assert comparison.baseline_summary.passed is False
    assert comparison.baseline_summary.error_type == 'ToolRetriesExceeded'
    assert comparison.baseline_summary.diagnostics.requests >= 1
    assert comparison.harness_summary.passed is True
    assert comparison.harness_summary.assertion_pass_rate == 1.0
    assert comparison.harness_summary.diagnostics.argument_repairs == 1
    assert comparison.harness_summary.verification_failures == ()
    assert set(Path('.tmp/workspaces').glob('*')) == workspaces_before
    assert BILLING_REPO_FIXTURE_DIR.is_dir()
    assert '0.18' in (BILLING_REPO_FIXTURE_DIR / 'src' / 'invoice.py').read_text(encoding='utf-8')

    exhausted_config = FileEditingEvaluationConfig(
        endpoint=endpoint,
        model=FunctionModel(_always_fail_edit_model),
        workspace_root=tmp_path,
        repeat=_TWO_TOOL_RETURNS,
        send_to_logfire=False,
    )
    exhausted_report, exhausted_summary = await evaluate_file_editing_variant(
        'harness', exhausted_config
    )
    assert len(exhausted_report.cases) == _TWO_TOOL_RETURNS
    assert exhausted_summary.total_cases == _TWO_TOOL_RETURNS
    assert exhausted_summary.error_type is None
    assert exhausted_summary.passed is False
    assert exhausted_summary.diagnostics.tool_retries >= 1
    assert (
        'VAT rate `0.21` was not applied across all invoice functions'
        in exhausted_summary.verification_failures
    )
