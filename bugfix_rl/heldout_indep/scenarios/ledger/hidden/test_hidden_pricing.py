from ledger import invoice_total, line_total


def test_threshold_other_price():
    assert line_total(10, 333) == 2997


def test_below_and_above_threshold():
    assert line_total(9, 100) == 900
    assert line_total(12, 100) == 1080


def test_invoice_with_bulk_line():
    assert invoice_total([(10, 100), (1, 50)]) == 950
