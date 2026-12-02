"""Greedy line wrapping that breaks only at whitespace."""


def wrap(text, width):
    """Split ``text`` into lines of at most ``width`` characters.

    Lines break only between words. A word longer than ``width`` is put on a
    line of its own rather than being split.
    """
    if width < 1:
        raise ValueError("width must be at least 1")
    lines = []
    current = ""
    for word in text.split():
        if not current:
            current = word
        elif len(current) + 1 + len(word) <= width:
            current += " " + word
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def fill(text, width):
    """Wrap ``text`` and join the lines with newlines."""
    return "\n".join(wrap(text, width))
