_TRUE = {"true", "yes", "on"}
_FALSE = {"false", "no", "off"}


def coerce(value):
    """Turn a raw config value into bool, int or str."""
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    lowered = value.lower()
    if lowered in _TRUE:
        return True
    if lowered in _FALSE:
        return False
    if value.isdigit():
        return int(value)
    return value
