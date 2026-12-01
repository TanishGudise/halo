import datetime as dt

from datesched import add_months, billing_dates, month_end


def test_add_within_year():
    assert add_months(dt.date(2024, 3, 15), 2) == dt.date(2024, 5, 15)


def test_add_across_year_end():
    assert add_months(dt.date(2023, 11, 5), 3) == dt.date(2024, 2, 5)


def test_subtract_months():
    assert add_months(dt.date(2024, 1, 10), -2) == dt.date(2023, 11, 10)


def test_add_clamps_to_month_end():
    assert add_months(dt.date(2024, 1, 31), 1) == dt.date(2024, 2, 29)


def test_month_end_leap_year():
    assert month_end(dt.date(2024, 2, 3)) == dt.date(2024, 2, 29)


def test_billing_dates_from_month_end():
    assert billing_dates(dt.date(2024, 8, 31), 2) == [dt.date(2024, 8, 31), dt.date(2024, 9, 30)]
