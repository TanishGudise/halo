import sys

from statkit import median

for data in ([40, 10, 30, 20], [7, 1], [5, 3, 1, 100, 2], [4, 1, 3, 2], [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]):
    try:
        sys.stdout.write(f"{data} -> {median(data)!r}\n")
    except Exception as exc:
        sys.stdout.write(f"{data} -> {type(exc).__name__}\n")
