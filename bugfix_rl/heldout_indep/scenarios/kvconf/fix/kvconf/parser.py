from .coerce import coerce


def parse_line(line):
    """(key, raw value) for a `key = value` line, or None for blanks and comments."""
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    key, value = line.split("=", 1)
    return key.strip(), value.strip()


def parse(text):
    """Parse config text into a dict with coerced values. Later keys win."""
    result = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        if raw.strip() and "=" not in raw and not raw.strip().startswith("#"):
            raise ValueError(f"line {number}: expected key = value")
        item = parse_line(raw)
        if item is None:
            continue
        key, value = item
        result[key] = coerce(value)
    return result
