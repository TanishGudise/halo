import pytest

from ledger import invoice_total, line_total
from ledger.money import format_cents


def test_small_line_has_no_discount():
    assert line_total(3, 250) == 750


def test_bulk_discount_starts_at_threshold():
    assert line_total(10, 199) == 1791


def test_negative_quantity_rejected():
    with pytest.raises(ValueError):
        line_total(-1, 100)


def test_invoice_with_tax():
    assert invoice_total([(2, 500), (1, 125)], tax_rate="0.08") == 1215


def test_format_cents():
    assert format_cents(1215) == "$12.15"
    assert format_cents(-5) == "-$0.05"
