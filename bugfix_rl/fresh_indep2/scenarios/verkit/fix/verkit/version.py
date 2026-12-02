"""Compare dotted release versions such as ``1.4.2``."""


def parse(text):
    """Split a version string into its components; a leading ``v`` is ignored."""
    text = text.strip()
    if text[:1] in ("v", "V"):
        text = text[1:]
    parts = text.split(".")
    if not all(p.isdigit() for p in parts):
        raise ValueError(f"not a release version: {text!r}")
    return tuple(int(p) for p in parts)


def compare(a, b):
    """Return -1, 0 or 1 as version ``a`` is lower than, equal to or higher than ``b``.

    Missing trailing components count as zero, so ``1.2`` equals ``1.2.0``.
    """
    pa, pb = parse(a), parse(b)
    width = max(len(pa), len(pb))
    pa += (0,) * (width - len(pa))
    pb += (0,) * (width - len(pb))
    return (pa > pb) - (pa < pb)


def latest(versions):
    """The highest version in ``versions`` (the first one wins among equals)."""
    best = None
    for v in versions:
        if best is None or compare(v, best) > 0:
            best = v
    if best is None:
        raise ValueError("latest() of no versions")
    return best
