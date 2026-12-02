"""Small descriptive statistics helpers."""

from collections import Counter


def mean(values):
    """Arithmetic mean of a non-empty sequence."""
    values = list(values)
    if not values:
        raise ValueError("mean() of empty data")
    return sum(values) / len(values)


def median(values):
    """Middle value of the data; the mean of the two middle values when the count is even."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("median() of empty data")
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def mode(values):
    """Most common value; ties go to the value seen first."""
    values = list(values)
    if not values:
        raise ValueError("mode() of empty data")
    counts = Counter(values)
    best = max(counts.values())
    for v in values:
        if counts[v] == best:
            return v


def spread(values):
    """Difference between the largest and the smallest value."""
    values = list(values)
    if not values:
        raise ValueError("spread() of empty data")
    return max(values) - min(values)
