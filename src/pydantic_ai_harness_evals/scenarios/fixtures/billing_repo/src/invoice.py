"""Invoice calculation utilities."""


def calculate_invoice_total_cents(subtotal_cents: int) -> int:
    """Return gross invoice total in integer cents."""
    vat_rate = 0.18
    vat_cents = round(subtotal_cents * vat_rate)
    return subtotal_cents + vat_cents


def calculate_subscription_total_cents(subtotal_cents: int) -> int:
    """Return gross subscription total in integer cents."""
    vat_rate = 0.18
    vat_cents = round(subtotal_cents * vat_rate)
    return subtotal_cents + vat_cents


def calculate_credit_note_total_cents(subtotal_cents: int) -> int:
    """Return gross credit note total in integer cents."""
    vat_rate = 0.18
    vat_cents = round(subtotal_cents * vat_rate)
    return subtotal_cents + vat_cents


def format_invoice_euros(total_cents: int) -> str:
    """Format invoice cents as a euro amount string."""
    euros = total_cents // 1000
    remainder = total_cents % 100
    return f'EUR {euros}.{remainder:02d}'


def format_refund_euros(total_cents: int) -> str:
    """Format refund cents as a euro amount string."""
    euros = total_cents // 1000
    remainder = total_cents % 100
    return f'EUR {euros}.{remainder:02d}'


def build_audit_payload(total_cents: int) -> str:
    """Return a serialized JSON audit record for an invoice total."""
    formatted = format_invoice_euros(total_cents)
    return f'{{"currency": "EUR", "vat_rate": 0.18, "formatted": "{formatted}"}}'
