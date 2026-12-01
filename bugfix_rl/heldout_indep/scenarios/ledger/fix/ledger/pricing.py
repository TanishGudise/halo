from decimal import Decimal

from .money import to_cents

BULK_THRESHOLD = 10
BULK_DISCOUNT = Decimal("0.10")


def line_total(qty, unit_cents):
    """Total for one invoice line, in cents.

    Lines of BULK_THRESHOLD units or more get BULK_DISCOUNT off.
    """
    if qty < 0:
        raise ValueError("quantity must be non-negative")
    gross = Decimal(qty) * Decimal(unit_cents)
    if qty >= BULK_THRESHOLD:
        gross = gross * (1 - BULK_DISCOUNT)
    return to_cents(gross)


def invoice_total(lines, tax_rate="0"):
    """Sum of line totals plus tax, in cents. `lines` is a list of (qty, unit_cents)."""
    subtotal = sum(line_total(qty, unit) for qty, unit in lines)
    return to_cents(Decimal(subtotal) * (1 + Decimal(tax_rate)))
