from .months import add_months


def billing_dates(start, count):
    """The first `count` monthly billing dates, starting at `start`."""
    if count < 0:
        raise ValueError("count must be non-negative")
    return [add_months(start, i) for i in range(count)]
