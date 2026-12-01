import unicodedata

_REPLACEMENTS = {"ß": "ss", "æ": "ae", "ø": "o", "œ": "oe", "ł": "l", "đ": "d"}


def strip_accents(text):
    """Map text to plain ASCII letters where a close equivalent exists."""
    text = "".join(_REPLACEMENTS.get(ch, ch) for ch in text)
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))
