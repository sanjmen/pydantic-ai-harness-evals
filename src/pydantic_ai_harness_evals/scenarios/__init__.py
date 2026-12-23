"""Evaluation scenarios comparing baseline and harness-equipped `pydantic-ai` agents."""

from __future__ import annotations as _annotations

from pydantic_ai_harness_evals.scenarios.billing_workspace import (
    DEFAULT_VERIFICATION_TIMEOUT_SECONDS,
)
from pydantic_ai_harness_evals.scenarios.file_editing import (
    BILLING_REPO_FIXTURE_DIR,
    DEFAULT_MAX_TOKENS,
    DEFAULT_REPEAT,
    DEFAULT_REQUEST_LIMIT,
    DEFAULT_TOOL_CALLS_LIMIT,
    EXPECTED_EUROS_DIVISOR,
    EXPECTED_VAT_RATE,
    FILE_EDITING_PROMPT,
    FILE_EDITING_SCENARIO,
    BillingMigrationOutput,
    FileEditingComparison,
    FileEditingEvaluationConfig,
    FileEditingLifecycle,
    FileEditingTaskOutput,
    MigrationOutputEvaluator,
    RunCompletedEvaluator,
    WorkspaceVerifiedEvaluator,
    build_file_editing_agent,
    build_file_editing_capabilities,
    build_file_editing_dataset,
    compare_file_editing,
    evaluate_file_editing_variant,
    seed_billing_workspace,
    verify_billing_workspace,
)
from pydantic_ai_harness_evals.scenarios.file_editing_demo import (
    OFFLINE_DEMO_MODEL_NAME,
    build_offline_file_editing_model,
    run_offline_file_editing_demo,
)

__all__ = (
    'BILLING_REPO_FIXTURE_DIR',
    'DEFAULT_MAX_TOKENS',
    'DEFAULT_REPEAT',
    'DEFAULT_REQUEST_LIMIT',
    'DEFAULT_TOOL_CALLS_LIMIT',
    'DEFAULT_VERIFICATION_TIMEOUT_SECONDS',
    'EXPECTED_EUROS_DIVISOR',
    'EXPECTED_VAT_RATE',
    'FILE_EDITING_PROMPT',
    'FILE_EDITING_SCENARIO',
    'OFFLINE_DEMO_MODEL_NAME',
    'BillingMigrationOutput',
    'FileEditingComparison',
    'FileEditingEvaluationConfig',
    'FileEditingLifecycle',
    'FileEditingTaskOutput',
    'MigrationOutputEvaluator',
    'RunCompletedEvaluator',
    'WorkspaceVerifiedEvaluator',
    'build_file_editing_agent',
    'build_file_editing_capabilities',
    'build_file_editing_dataset',
    'build_offline_file_editing_model',
    'compare_file_editing',
    'evaluate_file_editing_variant',
    'run_offline_file_editing_demo',
    'seed_billing_workspace',
    'verify_billing_workspace',
)
