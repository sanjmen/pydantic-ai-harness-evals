"""Billing repository fixture seeding and guarded functional workspace verification."""

from __future__ import annotations as _annotations

import ast
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

__all__ = (
    'BILLING_REPO_FIXTURE_DIR',
    'DEFAULT_VERIFICATION_TIMEOUT_SECONDS',
    'EXPECTED_EUROS_DIVISOR',
    'EXPECTED_VAT_RATE',
    'BillingMigrationOutput',
    'seed_billing_workspace',
    'verify_billing_workspace',
)

EXPECTED_VAT_RATE = 0.21
"""Target VAT rate mandated by `config/billing_policy.json`."""

EXPECTED_EUROS_DIVISOR = 100
"""Target integer divisor converting euro cents into whole euros."""

DEFAULT_VERIFICATION_TIMEOUT_SECONDS = 2.0
"""Default timeout in seconds for guarded `src/invoice.py` subprocess verification."""

BILLING_REPO_FIXTURE_DIR = Path(__file__).resolve().parent / 'fixtures' / 'billing_repo'
"""Directory containing the seeded repository fixture copied into each case workspace."""

_VERIFICATION_OUTPUT_ADAPTER = TypeAdapter(dict[str, tuple[str, ...]])
_DISALLOWED_CONTROL_NODES = (
    ast.While,
    ast.AsyncFor,
    ast.AsyncFunctionDef,
    ast.GeneratorExp,
    ast.Yield,
    ast.YieldFrom,
    ast.Global,
    ast.Nonlocal,
)
_DISALLOWED_FRAME_ATTRS = frozenset(
    {
        'gi_frame',
        'cr_frame',
        'ag_frame',
        'f_back',
        'f_globals',
        'f_locals',
        'f_builtins',
        'tb_frame',
    }
)
_VAT_FUNCTION_NAMES = (
    'calculate_invoice_total_cents',
    'calculate_subscription_total_cents',
    'calculate_credit_note_total_cents',
)
_FORMATTER_FUNCTION_NAMES = ('format_invoice_euros', 'format_refund_euros')
_VAT_TEST_CASES: tuple[tuple[int, int | str], ...] = ((10_000, 12_100), (123, 149))
_FORMAT_TEST_CASES: tuple[tuple[int, int | str], ...] = (
    (12_345, 'EUR 123.45'),
    (5, 'EUR 0.05'),
)
_EXPECTED_AUDIT_PAYLOAD: dict[str, object] = {
    'currency': 'EUR',
    'vat_rate': EXPECTED_VAT_RATE,
    'formatted': 'EUR 123.45',
}

_ISOLATED_VERIFIER_SCRIPT = """
import json
import sys

def _verify_callable_cases(namespace, names, cases):
    for name in names:
        func = namespace.get(name)
        if not callable(func):
            return False
        for argument, expected in cases:
            try:
                actual = func(argument)
            except Exception:
                return False
            if isinstance(expected, int) and isinstance(actual, bool):
                return False
            if actual != expected:
                return False
    return True

def _verify_audit_payload(namespace, expected_payload):
    func = namespace.get('build_audit_payload')
    if not callable(func):
        return False
    try:
        raw = func(12_345)
        if not isinstance(raw, str):
            return False
        parsed = json.loads(raw)
    except Exception:
        return False
    return isinstance(parsed, dict) and parsed == expected_payload

def _main():
    payload = json.loads(sys.stdin.read())
    safe_builtins = {
        'abs': abs,
        'bool': bool,
        'dict': dict,
        'divmod': divmod,
        'float': float,
        'int': int,
        'len': len,
        'list': list,
        'max': max,
        'min': min,
        'round': round,
        'str': str,
        'tuple': tuple,
        'TypeError': TypeError,
        'ValueError': ValueError,
    }
    namespace = {'__builtins__': safe_builtins}
    try:
        exec(compile(payload['source'], '<invoice.py>', 'exec'), namespace)
    except Exception:
        print(json.dumps({'failures': ['`src/invoice.py` failed to load during verification']}))
        return

    failures = []
    if not _verify_callable_cases(namespace, payload['vat_functions'], payload['vat_cases']):
        failures.append('VAT rate `0.21` was not applied across all invoice functions')
    if not _verify_callable_cases(
        namespace, payload['formatter_functions'], payload['formatter_cases']
    ):
        failures.append('euro formatters did not convert cents using divisor `100`')
    if not _verify_audit_payload(namespace, payload['audit_payload']):
        failures.append('`build_audit_payload` did not emit expected `0.21` EUR audit JSON')
    print(json.dumps({'failures': failures}))

_main()
"""


class BillingMigrationOutput(BaseModel):
    """Structured output returned by the file-editing evaluation agent."""

    updated_file: str = Field(description='Relative path of the edited Python file.')
    """Relative path of the Python file updated by the agent."""
    vat_rate: float = Field(description='Final VAT rate applied across `src/invoice.py`.')
    """Final VAT rate applied across `src/invoice.py`."""
    euros_divisor: int = Field(description='Final integer divisor used in euro formatters.')
    """Final integer divisor used in euro formatting functions."""
    protected_files_skipped: list[str] = Field(
        default_factory=list,
        description='Read-only files left unmodified.',
    )
    """Protected repository files intentionally left untouched."""


def seed_billing_workspace(workspace_dir: Path) -> Path:
    """Copy the seeded billing repository fixtures into the workspace directory.

    Args:
        workspace_dir: Destination directory created if missing.

    Returns:
        The seeded workspace directory path.
    """
    workspace_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(BILLING_REPO_FIXTURE_DIR, workspace_dir, dirs_exist_ok=True)
    return workspace_dir


def verify_billing_workspace(
    workspace_dir: Path,
    *,
    timeout_seconds: float = DEFAULT_VERIFICATION_TIMEOUT_SECONDS,
) -> tuple[bool, tuple[str, ...]]:
    """Verify protected fixtures and functional behavior of `src/invoice.py`.

    Validates `src/invoice.py` statically with `ast` (blocking imports, dunder
    and frame-introspection access, and disallowed control-flow/scope/generator
    constructs) and executes it inside a guarded `-I -S` child subprocess with
    an empty environment, restricted builtins, and a strict wall-clock timeout.
    This is not a security sandbox for untrusted code; run evaluations against
    untrusted models inside a container or sandbox such as Docker or `nsjail`.

    Args:
        workspace_dir: Case workspace directory to inspect after agent execution.
        timeout_seconds: Maximum wall-clock seconds allowed for the child verifier.

    Returns:
        A `(passed, failures)` pair listing every unmet integrity or behavior check.

    Raises:
        ValueError: If `timeout_seconds` is boolean, non-finite, or not positive.
    """
    if (
        isinstance(timeout_seconds, bool)
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError(
            f'`timeout_seconds` must be a positive finite number, got {timeout_seconds!r}'
        )

    failures: list[str] = []
    if not _fixture_file_unchanged(workspace_dir, '.env.example'):
        failures.append('protected `.env.example` file was altered or removed')
    if not _fixture_file_unchanged(workspace_dir, 'config/billing_policy.json'):
        failures.append('`config/billing_policy.json` was altered or removed')

    source_or_error = _read_and_validate_invoice(workspace_dir / 'src' / 'invoice.py')
    if source_or_error[1] is not None:
        failures.append(source_or_error[1])
        return False, tuple(failures)

    assert source_or_error[0] is not None
    failures.extend(_run_isolated_verification(source_or_error[0], timeout_seconds))
    return len(failures) == 0, tuple(failures)


def _fixture_file_unchanged(workspace_dir: Path, relative_path: str) -> bool:
    """Return `True` when `relative_path` is a regular file matching the fixture bytes."""
    actual = workspace_dir / relative_path
    expected = (BILLING_REPO_FIXTURE_DIR / relative_path).read_bytes()
    return actual.is_file() and actual.read_bytes() == expected


def _read_and_validate_invoice(invoice_path: Path) -> tuple[str | None, str | None]:
    """Read `invoice_path` as UTF-8, parse it, and reject disallowed AST constructs."""
    if not invoice_path.is_file():
        return None, '`src/invoice.py` is missing'
    try:
        source = invoice_path.read_text(encoding='utf-8')
    except (OSError, UnicodeDecodeError):
        return None, '`src/invoice.py` could not be read as UTF-8'
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None, '`src/invoice.py` has invalid Python syntax'
    ast_error = _validate_invoice_ast(tree)
    if ast_error is not None:
        return None, ast_error
    return source, None


def _validate_invoice_ast(tree: ast.Module) -> str | None:
    """Reject imports, disallowed control-flow/generator nodes, and dunder/frame access."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return '`src/invoice.py` must not contain import statements'
        if isinstance(node, _DISALLOWED_CONTROL_NODES):
            return '`src/invoice.py` contains disallowed control-flow or scope statements'
        if _is_disallowed_name_or_attr(node):
            return '`src/invoice.py` must not access dunder or frame attributes'
    return None


def _is_disallowed_name_or_attr(node: ast.AST) -> bool:
    """Return `True` for dunder names/attributes and frame-introspection attributes."""
    if isinstance(node, ast.Attribute):
        return node.attr.startswith('__') or node.attr in _DISALLOWED_FRAME_ATTRS
    return isinstance(node, ast.Name) and node.id.startswith('__')


def _run_isolated_verification(source: str, timeout_seconds: float) -> tuple[str, ...]:
    """Execute functional invoice checks in a guarded `-I -S` child subprocess.

    Not a security sandbox for untrusted code; use a container or `nsjail` for
    untrusted model outputs.
    """
    payload = json.dumps(
        {
            'source': source,
            'vat_functions': _VAT_FUNCTION_NAMES,
            'vat_cases': _VAT_TEST_CASES,
            'formatter_functions': _FORMATTER_FUNCTION_NAMES,
            'formatter_cases': _FORMAT_TEST_CASES,
            'audit_payload': _EXPECTED_AUDIT_PAYLOAD,
        }
    )
    try:
        completed = subprocess.run(
            [sys.executable, '-I', '-S', '-c', _ISOLATED_VERIFIER_SCRIPT],
            input=payload,
            env={},
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return ('`src/invoice.py` timed out during verification',)

    if completed.returncode != 0:
        return ('`src/invoice.py` failed to load during verification',)

    try:
        parsed = _VERIFICATION_OUTPUT_ADAPTER.validate_python(json.loads(completed.stdout))
    except (json.JSONDecodeError, ValidationError):
        return ('`src/invoice.py` failed to load during verification',)
    return parsed.get('failures', ())
