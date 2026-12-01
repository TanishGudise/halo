from decimal import ROUND_HALF_UP, Decimal


def to_cents(amount):
    """Round an amount expressed in cents to a whole number of cents."""
    return int(Decimal(amount).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def format_cents(cents):
    sign = "-" if cents < 0 else ""
    cents = abs(cents)
    return f"{sign}${cents // 100}.{cents % 100:02d}"
