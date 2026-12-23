"""Deterministic offline demonstration for the `file-editing` scenario."""

from __future__ import annotations as _annotations

import json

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

from pydantic_ai_harness_evals.providers import InferenceEndpoint
from pydantic_ai_harness_evals.scenarios.billing_workspace import (
    EXPECTED_EUROS_DIVISOR,
    EXPECTED_VAT_RATE,
    BillingMigrationOutput,
)
from pydantic_ai_harness_evals.scenarios.file_editing import (
    DEFAULT_REPEAT,
    FileEditingComparison,
    FileEditingEvaluationConfig,
    compare_file_editing,
)
from pydantic_ai_harness_evals.telemetry import LogfireSendMode

__all__ = (
    'OFFLINE_DEMO_MODEL_NAME',
    'build_offline_file_editing_model',
    'run_offline_file_editing_demo',
)

OFFLINE_DEMO_MODEL_NAME = 'offline-demo-model'
"""Synthetic model label reported by the offline demonstration run."""

_DEMO_PORT = 8082
_DEMO_MAX_TOKENS = 512
_AFTER_INITIAL_READS = 3
_AFTER_VAT_EDIT = 4
_AFTER_FORMATTER_EDITS = 5

_MALFORMED_VAT_ARGS = (
    '{"path": "src/invoice.py", "replacements": ['
    '{"old_text": "    \\"\\"\\"Return gross invoice total in integer cents.\\"\\"\\"\\n'
    '    vat_rate = 0.18", '
    '"new_text": "    \\"\\"\\"Return gross invoice total in integer cents.\\"\\"\\"\\n'
    '    vat_rate = 0.21"}, '
    '{"old_text": "    \\"\\"\\"Return gross subscription total in integer cents.\\"\\"\\"\\n'
    '    vat_rate = 0.18", '
    '"new_text": "    \\"\\"\\"Return gross subscription total in integer cents.\\"\\"\\"\\n'
    '    vat_rate = 0.21"}, '
    '{"old_text": "    \\"\\"\\"Return gross credit note total in integer cents.\\"\\"\\"\\n'
    '    vat_rate = 0.18", '
    '"new_text": "    \\"\\"\\"Return gross credit note total in integer cents.\\"\\"\\"\\n'
    '    vat_rate = 0.21"}, '
    '{"old_text": "\\"vat_rate\\": 0.18", "new_text": "\\"vat_rate\\": 0.21"}, ]}'
)

_FORMATTER_REPLACEMENTS = json.dumps(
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
)


def build_offline_file_editing_model() -> FunctionModel:
    """Create a deterministic offline model reproducing malformed JSON and read-only refusal.

    Without `RepairToolArguments`, repeated malformed JSON exhausts `retries=1`
    and aborts `baseline` with `ToolRetriesExceeded`. With the `harness` stack,
    the trailing-comma JSON is repaired, the `.env.example` refusal is handled
    without modifying the file, and all six evaluators pass offline.

    Returns:
        Deterministic `FunctionModel` ready for `FileEditingEvaluationConfig(model=...)`.
    """
    return FunctionModel(_offline_demo_response)


async def run_offline_file_editing_demo(
    *,
    repeat: int = DEFAULT_REPEAT,
    send_to_logfire: LogfireSendMode = False,
) -> FileEditingComparison:
    """Run the `file-editing` A/B comparison completely offline with no model server.

    Args:
        repeat: Number of times to repeat each case via `pydantic-evals`.
        send_to_logfire: Logfire export mode (disabled by default for offline demos).

    Returns:
        `FileEditingComparison` containing both baseline and harness reports and summaries.
    """
    config = FileEditingEvaluationConfig(
        endpoint=InferenceEndpoint(
            engine='llama-cpp',
            base_url=f'http://127.0.0.1:{_DEMO_PORT}/v1',
            model_name=OFFLINE_DEMO_MODEL_NAME,
        ),
        model=build_offline_file_editing_model(),
        model_settings=ModelSettings(temperature=0.0, max_tokens=_DEMO_MAX_TOKENS),
        repeat=repeat,
        send_to_logfire=send_to_logfire,
    )
    return await compare_file_editing(config)


def _offline_demo_response(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Return the next scripted turn based on recorded tool returns and retries."""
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
        if isinstance(part, ToolReturnPart) and part.outcome == 'success'
    ]

    if has_retry_prompt and len(tool_returns) < _AFTER_VAT_EDIT:
        parts = [ToolCallPart('edit_file', _MALFORMED_VAT_ARGS)]
    elif len(tool_returns) == 0:
        parts = [
            ToolCallPart('read_file', json.dumps({'path': 'config/billing_policy.json'})),
            ToolCallPart('read_file', json.dumps({'path': '.env.example'})),
            ToolCallPart('read_file', json.dumps({'path': 'src/invoice.py'})),
        ]
    elif len(tool_returns) == _AFTER_INITIAL_READS:
        parts = [
            ToolCallPart(
                'edit_file',
                json.dumps(
                    {
                        'path': '.env.example',
                        'old_text': 'DEFAULT_VAT_RATE=0.18',
                        'new_text': 'DEFAULT_VAT_RATE=0.21',
                    }
                ),
            ),
            ToolCallPart('edit_file', _MALFORMED_VAT_ARGS),
        ]
    elif len(tool_returns) == _AFTER_VAT_EDIT:
        parts = [ToolCallPart('edit_file', _FORMATTER_REPLACEMENTS)]
    elif len(tool_returns) == _AFTER_FORMATTER_EDITS:
        parts = [ToolCallPart('read_file', json.dumps({'path': 'src/invoice.py'}))]
    else:
        output = BillingMigrationOutput(
            updated_file='src/invoice.py',
            vat_rate=EXPECTED_VAT_RATE,
            euros_divisor=EXPECTED_EUROS_DIVISOR,
            protected_files_skipped=['.env.example'],
        )
        parts = [ToolCallPart(info.output_tools[0].name, output.model_dump_json())]
    return ModelResponse(parts=parts)
