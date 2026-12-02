from kvconf import parse, parse_line


def test_several_equals_in_value():
    text = "dsn = postgres://u@h/db?sslmode=require&x=1\n"
    assert parse(text) == {"dsn": "postgres://u@h/db?sslmode=require&x=1"}


def test_value_starting_with_equals():
    assert parse_line("a==b") == ("a", "=b")


def test_signed_integers_and_lone_sign():
    assert parse("x = -12\ny = +7\nz = -\n") == {"x": -12, "y": 7, "z": "-"}
