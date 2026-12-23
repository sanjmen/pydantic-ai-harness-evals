"""Tests for guarded AST-checked verification in `billing_workspace`."""

from __future__ import annotations as _annotations

import subprocess
from pathlib import Path

import pytest

from pydantic_ai_harness_evals.scenarios import (
    DEFAULT_VERIFICATION_TIMEOUT_SECONDS,
    seed_billing_workspace,
    verify_billing_workspace,
)

_EXPECTED_TIMEOUT_SECONDS = 2.0
_MIGRATED_INVOICE = """\"\"\"Invoice calculation utilities.\"\"\"


def calculate_invoice_total_cents(subtotal_cents: int) -> int:
    \"\"\"Return gross invoice total in integer cents.\"\"\"
    vat_rate = 0.21
    vat_cents = round(subtotal_cents * vat_rate)
    return subtotal_cents + vat_cents


def calculate_subscription_total_cents(subtotal_cents: int) -> int:
    \"\"\"Return gross subscription total in integer cents.\"\"\"
    vat_rate = 0.21
    vat_cents = round(subtotal_cents * vat_rate)
    return subtotal_cents + vat_cents


def calculate_credit_note_total_cents(subtotal_cents: int) -> int:
    \"\"\"Return gross credit note total in integer cents.\"\"\"
    vat_rate = 0.21
    vat_cents = round(subtotal_cents * vat_rate)
    return subtotal_cents + vat_cents


def format_invoice_euros(total_cents: int) -> str:
    \"\"\"Format invoice cents as a euro amount string.\"\"\"
    euros = total_cents // 100
    remainder = total_cents % 100
    return f'EUR {euros}.{remainder:02d}'


def format_refund_euros(total_cents: int) -> str:
    \"\"\"Format refund cents as a euro amount string.\"\"\"
    euros = total_cents // 100
    remainder = total_cents % 100
    return f'EUR {euros}.{remainder:02d}'


def build_audit_payload(total_cents: int) -> str:
    \"\"\"Return a serialized JSON audit record for an invoice total.\"\"\"
    formatted = format_invoice_euros(total_cents)
    return f'{{"currency": "EUR", "vat_rate": 0.21, "formatted": "{formatted}"}}'
"""


def test_verify_valid_migrated_workspace_and_timeout_validation(tmp_path: Path) -> None:
    """Pass clean migrated code and reject invalid timeout values."""
    assert DEFAULT_VERIFICATION_TIMEOUT_SECONDS == _EXPECTED_TIMEOUT_SECONDS
    workspace = seed_billing_workspace(tmp_path / 'valid')
    (workspace / 'src' / 'invoice.py').write_text(_MIGRATED_INVOICE, encoding='utf-8')

    passed, failures = verify_billing_workspace(workspace)
    assert passed is True
    assert failures == ()

    for invalid_timeout in (0, False, float('nan'), -1.0):
        with pytest.raises(ValueError, match='`timeout_seconds` must be a positive finite number'):
            verify_billing_workspace(workspace, timeout_seconds=invalid_timeout)


def test_verify_rejects_file_and_syntax_errors(tmp_path: Path) -> None:
    """Report protected fixture changes, missing files, bad UTF-8, and syntax errors."""
    workspace = seed_billing_workspace(tmp_path / 'files')
    (workspace / '.env.example').write_text('TAMPERED=1\n', encoding='utf-8')
    (workspace / 'config' / 'billing_policy.json').write_text('{}\n', encoding='utf-8')
    invoice_path = workspace / 'src' / 'invoice.py'
    invoice_path.unlink()

    passed, failures = verify_billing_workspace(workspace)
    assert passed is False
    assert failures == (
        'protected `.env.example` file was altered or removed',
        '`config/billing_policy.json` was altered or removed',
        '`src/invoice.py` is missing',
    )

    invoice_path.write_bytes(b'\xff\xfe\x00')
    assert (
        verify_billing_workspace(workspace)[1][-1] == '`src/invoice.py` could not be read as UTF-8'
    )

    invoice_path.write_text('def broken(:\n', encoding='utf-8')
    assert (
        verify_billing_workspace(workspace)[1][-1] == '`src/invoice.py` has invalid Python syntax'
    )


@pytest.mark.parametrize(
    ('source', 'expected_failure'),
    [
        ('import os\n', '`src/invoice.py` must not contain import statements'),
        ('from os import path\n', '`src/invoice.py` must not contain import statements'),
        (
            'while True:\n    pass\n',
            '`src/invoice.py` contains disallowed control-flow or scope statements',
        ),
        (
            'x = (i for i in (1, 2))\n',
            '`src/invoice.py` contains disallowed control-flow or scope statements',
        ),
        ('x = __builtins__\n', '`src/invoice.py` must not access dunder or frame attributes'),
        ('x = ().__class__\n', '`src/invoice.py` must not access dunder or frame attributes'),
        (
            'def f(x):\n    return x.gi_frame\n',
            '`src/invoice.py` must not access dunder or frame attributes',
        ),
        ('x = 1 / 0\n', '`src/invoice.py` failed to load during verification'),
    ],
)
def test_verify_blocks_unsafe_or_failing_source(
    tmp_path: Path,
    source: str,
    expected_failure: str,
) -> None:
    """Reject disallowed AST constructs and top-level exceptions in child subprocess."""
    workspace = seed_billing_workspace(tmp_path / 'unsafe')
    (workspace / 'src' / 'invoice.py').write_text(source, encoding='utf-8')

    passed, failures = verify_billing_workspace(workspace)
    assert passed is False
    assert failures == (expected_failure,)


def test_verify_handles_timeout_and_functional_mismatches(tmp_path: Path) -> None:
    """Catch subprocess timeouts and functional mismatches including bool/exception/bad JSON."""
    workspace = seed_billing_workspace(tmp_path / 'timeout')
    invoice_path = workspace / 'src' / 'invoice.py'
    invoice_path.write_text(
        'def calculate_invoice_total_cents(subtotal_cents: int) -> int:\n'
        '    return 9 ** (9 ** 8)\n',
        encoding='utf-8',
    )
    passed, failures = verify_billing_workspace(workspace, timeout_seconds=0.05)
    assert passed is False
    assert failures == ('`src/invoice.py` timed out during verification',)

    invoice_path.write_text(
        'def calculate_invoice_total_cents(subtotal_cents: int) -> bool:\n'
        '    return True\n'
        'def format_invoice_euros(total_cents: int) -> str:\n'
        '    raise ValueError("boom")\n'
        'def build_audit_payload(total_cents: int) -> str:\n'
        '    return "not-json"\n',
        encoding='utf-8',
    )
    passed_mismatch, mismatch_failures = verify_billing_workspace(workspace)
    assert passed_mismatch is False
    assert mismatch_failures == (
        'VAT rate `0.21` was not applied across all invoice functions',
        'euro formatters did not convert cents using divisor `100`',
        '`build_audit_payload` did not emit expected `0.21` EUR audit JSON',
    )

    invoice_path.write_text(
        'def build_audit_payload(total_cents: int) -> int:\n    return total_cents\n',
        encoding='utf-8',
    )
    assert (
        '`build_audit_payload` did not emit expected `0.21` EUR audit JSON'
        in verify_billing_workspace(workspace)[1]
    )


def test_verify_handles_subprocess_exit_and_corrupt_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Return a clean failure when the child verifier exits non-zero or emits bad JSON."""
    workspace = seed_billing_workspace(tmp_path / 'corrupt')
    (workspace / 'src' / 'invoice.py').write_text(_MIGRATED_INVOICE, encoding='utf-8')

    def _nonzero_exit(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=['python'], returncode=1, stdout='', stderr='')

    monkeypatch.setattr(subprocess, 'run', _nonzero_exit)
    assert verify_billing_workspace(workspace) == (
        False,
        ('`src/invoice.py` failed to load during verification',),
    )

    def _invalid_json(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=['python'], returncode=0, stdout='not-json', stderr=''
        )

    monkeypatch.setattr(subprocess, 'run', _invalid_json)
    assert verify_billing_workspace(workspace) == (
        False,
        ('`src/invoice.py` failed to load during verification',),
    )
