from verkit import compare, latest

for a, b in (("2.0.10", "2.0.9"), ("9.9.9", "10.0"), ("1.10.0", "1.9.2"), ("3.0.0.0", "3"), ("v1.2", "1.2.0")):
    try:
        print(a, b, "->", compare(a, b))
    except Exception as exc:
        print(a, b, "->", type(exc).__name__)
for vs in (["1.2", "1.11", "1.3"], ["0.2.5", "0.9.1", "0.10.0"]):
    try:
        print(vs, "->", latest(vs))
    except Exception as exc:
        print(vs, "->", type(exc).__name__)
