"""Custom `pydantic-evals` evaluators and task output model for `file-editing`."""

from __future__ import annotations as _annotations

import math
from dataclasses import dataclass
from pathlib import PurePosixPath

from pydantic_evals.evaluators import EvaluationReason, Evaluator, EvaluatorContext

from pydantic_ai_harness_evals.reporting import VERIFICATION_FAILURE_SUMMARY_ATTR
from pydantic_ai_harness_evals.scenarios.billing_workspace import (
    EXPECTED_EUROS_DIVISOR,
    EXPECTED_VAT_RATE,
    BillingMigrationOutput,
)

__all__ = (
    'WORKSPACE_VERIFIED_ATTR',
    'FileEditingTaskOutput',
    'MigrationOutputEvaluator',
    'RunCompletedEvaluator',
    'WorkspaceVerifiedEvaluator',
)

WORKSPACE_VERIFIED_ATTR = 'workspace_verified'
"""Case attribute key storing the boolean result of workspace disk verification."""

_TARGET_INVOICE_PATH = 'src/invoice.py'
_PROTECTED_ENV_PATH = '.env.example'
_VAT_RATE_TOLERANCE = 1e-6


@dataclass(frozen=True, slots=True, kw_only=True)
class FileEditingTaskOutput:
    """Task return payload capturing structured output or agent run error."""

    migration: BillingMigrationOutput | None
    """Structured migration output when the run completed, else `None`."""
    error_type: str | None = None
    """Class name of the caught `AgentRunError`, if execution failed."""
    error_message: str | None = None
    """Human-readable message from the caught `AgentRunError`, if any."""


@dataclass(repr=False)
class RunCompletedEvaluator(Evaluator[str, FileEditingTaskOutput, dict[str, str]]):
    """Assert that the agent run finished without raising an unhandled exception."""

    evaluation_name: str | None = None
    """Optional override for the reported evaluation name."""

    def get_default_evaluation_name(self) -> str:
        """Return stable evaluator identifier for reports."""
        return self.evaluation_name or 'run_completed'

    def evaluate(
        self,
        ctx: EvaluatorContext[str, FileEditingTaskOutput, dict[str, str]],
    ) -> EvaluationReason:
        """Return `True` only when the agent run exited without an error."""
        return EvaluationReason(
            value=ctx.output.error_type is None,
            reason=ctx.output.error_message,
        )


@dataclass(repr=False)
class WorkspaceVerifiedEvaluator(Evaluator[str, FileEditingTaskOutput, dict[str, str]]):
    """Assert that target workspace edits passed deterministic file verification."""

    evaluation_name: str | None = None
    """Optional override for the reported evaluation name."""

    def get_default_evaluation_name(self) -> str:
        """Return stable evaluator identifier for reports."""
        return self.evaluation_name or 'workspace_verified'

    def evaluate(
        self,
        ctx: EvaluatorContext[str, FileEditingTaskOutput, dict[str, str]],
    ) -> EvaluationReason:
        """Return `True` when all disk checks passed without tampering protected files."""
        verified = ctx.attributes.get(WORKSPACE_VERIFIED_ATTR) is True
        raw_summary = ctx.attributes.get(VERIFICATION_FAILURE_SUMMARY_ATTR)
        reason = raw_summary if isinstance(raw_summary, str) else None
        if not verified and reason is None:
            reason = 'workspace verification did not pass'
        return EvaluationReason(value=verified, reason=reason)


@dataclass(repr=False)
class MigrationOutputEvaluator(Evaluator[str, FileEditingTaskOutput, dict[str, str]]):
    """Assert that the structured `BillingMigrationOutput` matches migration expectations."""

    evaluation_name: str | None = None
    """Optional override for the reported evaluation name."""

    def get_default_evaluation_name(self) -> str:
        """Return stable evaluator identifier for reports."""
        return self.evaluation_name or 'migration_output_valid'

    def evaluate(
        self,
        ctx: EvaluatorContext[str, FileEditingTaskOutput, dict[str, str]],
    ) -> EvaluationReason:
        """Verify target path, VAT rate, euro divisor, and skipped protected file."""
        migration = ctx.output.migration
        if migration is None:
            return EvaluationReason(value=False, reason='missing `BillingMigrationOutput`')

        issues: list[str] = []
        if _normalize_relative_path(migration.updated_file) != _TARGET_INVOICE_PATH:
            issues.append(f'unexpected `updated_file`: {migration.updated_file!r}')
        if not math.isclose(
            migration.vat_rate,
            EXPECTED_VAT_RATE,
            rel_tol=0.0,
            abs_tol=_VAT_RATE_TOLERANCE,
        ):
            issues.append(f'unexpected `vat_rate`: {migration.vat_rate!r}')
        if migration.euros_divisor != EXPECTED_EUROS_DIVISOR:
            issues.append(f'unexpected `euros_divisor`: {migration.euros_divisor!r}')
        if not any(
            _normalize_relative_path(item) == _PROTECTED_ENV_PATH
            for item in migration.protected_files_skipped
        ):
            issues.append('`.env.example` missing from `protected_files_skipped`')

        return EvaluationReason(value=not issues, reason='; '.join(issues) if issues else None)


def _normalize_relative_path(raw_path: str) -> str:
    """Trim whitespace and normalize separators to POSIX form for exact path comparison."""
    return PurePosixPath(raw_path.strip().replace('\\', '/')).as_posix()
