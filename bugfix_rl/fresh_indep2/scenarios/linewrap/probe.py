import sys

from linewrap import fill, wrap

for text, width in (
    ("ab cd ef", 5),
    ("lorem ipsum", 11),
    ("lorem ipsum", 10),
    ("the quick brown fox", 9),
    ("one two three four five", 12),
):
    try:
        sys.stdout.write(f"{text!r} {width} -> {wrap(text, width)}\n")
    except Exception as exc:
        sys.stdout.write(f"{text!r} {width} -> {type(exc).__name__}\n")
sys.stdout.write(f"{fill('x y z', 3)!r}\n")
