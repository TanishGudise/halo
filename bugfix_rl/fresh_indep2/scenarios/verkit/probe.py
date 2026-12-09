import sys

from verkit import compare, latest

for a, b in (("2.0.10", "2.0.9"), ("9.9.9", "10.0"), ("1.10.0", "1.9.2"), ("3.0.0.0", "3"), ("v1.2", "1.2.0")):
    try:
        sys.stdout.write(f"{a} {b} -> {compare(a, b)}\n")
    except Exception as exc:
        sys.stdout.write(f"{a} {b} -> {type(exc).__name__}\n")
for vs in (["1.2", "1.11", "1.3"], ["0.2.5", "0.9.1", "0.10.0"]):
    try:
        sys.stdout.write(f"{vs} -> {latest(vs)}\n")
    except Exception as exc:
        sys.stdout.write(f"{vs} -> {type(exc).__name__}\n")
