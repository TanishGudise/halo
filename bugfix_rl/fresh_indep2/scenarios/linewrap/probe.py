from linewrap import fill, wrap

for text, width in (("ab cd ef", 5), ("lorem ipsum", 11), ("lorem ipsum", 10), ("the quick brown fox", 9), ("one two three four five", 12)):
    try:
        print(repr(text), width, "->", wrap(text, width))
    except Exception as exc:
        print(repr(text), width, "->", type(exc).__name__)
print(repr(fill("x y z", 3)))
