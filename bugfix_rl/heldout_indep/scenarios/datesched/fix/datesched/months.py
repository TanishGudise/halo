import datetime as dt
from calendar import monthrange


def month_end(day):
    """Last day of the month containing `day`."""
    return dt.date(day.year, day.month, monthrange(day.year, day.month)[1])


def add_months(day, months):
    """`day` shifted by a whole number of months (negative goes back)."""
    total = day.month - 1 + months
    year = day.year + total // 12
    month = total % 12 + 1
    last = monthrange(year, month)[1]
    return dt.date(year, month, min(day.day, last))
