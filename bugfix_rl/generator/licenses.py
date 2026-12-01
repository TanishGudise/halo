"""Classify a repository's license text into one of the permissive SPDX ids the tasks allow."""

import re

ALLOWED = ("MIT", "BSD-2-Clause", "BSD-3-Clause", "Apache-2.0", "ISC")

# File names checked at the repository root, in this order. Dual-licensed projects (packaging) keep each
# license in its own file; the first permissive one found decides.
LICENSE_FILES = (
    "LICENSE",
    "LICENSE.txt",
    "LICENSE.md",
    "LICENSE.rst",
    "LICENCE",
    "LICENCE.txt",
    "LICENSE-MIT",
    "LICENSE.MIT",
    "LICENSE.APACHE",
    "LICENSE.BSD",
    "COPYING",
    "COPYING.txt",
    "license.txt",
)

_COPYLEFT = re.compile(
    r"GNU (LESSER |LIBRARY |AFFERO )?GENERAL PUBLIC LICENSE|Mozilla Public License|Eclipse Public License|"
    r"This is free and unencumbered software released into the public domain",
    re.IGNORECASE,
)


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[*#>`]", " ", text)).strip().lower()


def classify(text: str) -> str | None:
    """Return the SPDX id of a permissive license text, or None when it is not one we accept.

    A text that names a copyleft license anywhere is rejected even when it also holds a permissive
    one, so a file that bundles third-party terms never passes as plain MIT.
    """
    if _COPYLEFT.search(text):
        return None
    t = _squash(text)
    if "apache license" in t and "version 2.0" in t:
        return "Apache-2.0"
    if "permission is hereby granted, free of charge, to any person obtaining a copy" in t:
        return "MIT"
    if "permission to use, copy, modify, and/or distribute this software for any purpose" in t or (
        "permission to use, copy, modify, and distribute this software for any purpose" in t
        and "the software is provided" in t
        and "as is" in t
    ):
        return "ISC"
    if "redistribution and use in source and binary forms" in t:
        if "neither the name" in t or "names of its contributors may be used to endorse" in t:
            return "BSD-3-Clause"
        if "this list of conditions and the following disclaimer" in t:
            return "BSD-2-Clause"
    return None
