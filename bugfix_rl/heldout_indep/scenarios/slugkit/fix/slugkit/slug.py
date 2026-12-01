import re

from .normalize import strip_accents

_NON_WORD = re.compile(r"[^a-z0-9]+")


def slugify(title, sep="-", max_length=None):
    """Lowercase ASCII slug of `title`, words joined by `sep`."""
    text = strip_accents(title.lower())
    slug = _NON_WORD.sub(sep, text)
    slug = slug.strip(sep)
    if max_length is not None:
        slug = slug[:max_length].rstrip(sep)
    return slug


def unique_slug(title, taken, sep="-"):
    """slugify(title), with a numeric suffix if the slug is already in `taken`."""
    base = slugify(title, sep=sep)
    slug, n = base, 2
    while slug in taken:
        slug = f"{base}{sep}{n}"
        n += 1
    return slug
