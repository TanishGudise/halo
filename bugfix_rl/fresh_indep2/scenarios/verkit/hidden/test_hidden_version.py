from verkit import compare, latest


def test_hidden_patch_multi_digit():
    assert compare("2.0.10", "2.0.9") == 1


def test_hidden_major_multi_digit():
    assert compare("9.9.9", "10.0") == -1


def test_hidden_latest_minor():
    assert latest(["1.2", "1.11", "1.3"]) == "1.11"


def test_hidden_equal_long():
    assert compare("3.0.0.0", "3") == 0
