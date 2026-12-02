import datetime as dt

from datesched import add_months, billing_dates


def test_clamp_non_leap_february():
    assert add_months(dt.date(2023, 1, 31), 1) == dt.date(2023, 2, 28)


def test_clamp_backwards_and_thirty_day_months():
    assert add_months(dt.date(2024, 3, 31), 1) == dt.date(2024, 4, 30)
    assert add_months(dt.date(2024, 3, 31), -1) == dt.date(2024, 2, 29)


def test_billing_keeps_original_day():
    assert billing_dates(dt.date(2024, 1, 31), 3) == [
        dt.date(2024, 1, 31),
        dt.date(2024, 2, 29),
        dt.date(2024, 3, 31),
    ]
