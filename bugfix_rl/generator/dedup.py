"""Exact and near-duplicate detection between splits and against reference task sets.

Exact: equal normalized source-diff hash or equal normalized test-diff hash (changed lines with all
whitespace removed). Near: Jaccard similarity of 5-token shingles over the item's variable prompt text,
source diff and test diff, estimated with MinHash (128 permutations) and confirmed exactly for every
pair whose estimate is within 0.1 of the threshold. A pair at or above the threshold is a near duplicate.
"""

import hashlib
import json
import re
from pathlib import Path

from bugfix_rl.generator.prompt import INSTRUCTION

THRESHOLD = 0.5
SHINGLE = 5
PERMUTATIONS = 128
_P = (1 << 61) - 1
_TOKEN = re.compile(r"\w+|[^\w\s]")
_PERMS = [
    (int.from_bytes(hashlib.sha256(f"a{i}".encode()).digest()[:8], "big") % (_P - 1) + 1,
     int.from_bytes(hashlib.sha256(f"b{i}".encode()).digest()[:8], "big") % _P)
    for i in range(PERMUTATIONS)
]  # fmt: skip
_PROMPT_BOILERPLATE = (
    INSTRUCTION,
    "The test suite of this Python project has failing tests that point at a bug in the library.",
    "Failing tests:",
    "Reproduce with:",
    "Output (truncated):",
    "```",
    "-p no:cacheprovider -o addopts= -o required_plugins= --rootdir=.",
    "python -m pytest",
    "= FAILURES =",
)


def changed_lines(diff: str) -> str:
    return "\n".join(
        ln[1:] for ln in diff.splitlines() if ln[:1] in "+-" and not ln.startswith(("+++", "---")) and ln[1:].strip()
    )


def norm_hash(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", "", text).encode()).hexdigest()


def prompt_body(prompt: str) -> str:
    for s in _PROMPT_BOILERPLATE:
        prompt = prompt.replace(s, " ")
    return re.sub(r"[=_!]{3,}", " ", prompt)


def shingles(text: str) -> set[int]:
    toks = _TOKEN.findall(text.lower())
    if len(toks) < SHINGLE:
        toks = toks + [""] * (SHINGLE - len(toks))
    return {
        int.from_bytes(hashlib.blake2b(" ".join(toks[i : i + SHINGLE]).encode(), digest_size=8).digest(), "big")
        for i in range(len(toks) - SHINGLE + 1)
    }


def minhash(sh: set[int]) -> list[int]:
    return [min((a * h + b) % _P for h in sh) for a, b in _PERMS]


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


class Item:
    def __init__(self, item_id: str, split: str, prompt: str, source_diff: str, test_diff: str):
        self.id, self.split = item_id, split
        src, tst = changed_lines(source_diff), changed_lines(test_diff)
        self.diff_hash = norm_hash(src)
        self.test_hash = norm_hash(tst)
        self.shingles = shingles("\n".join([prompt_body(prompt), src, tst]))
        self.sig = minhash(self.shingles)


def items_from_jsonl(tasks: Path, meta: Path, split: str) -> list[Item]:
    metas = {m["id"]: m for m in map(json.loads, meta.read_text().splitlines())}
    out = []
    for t in map(json.loads, tasks.read_text().splitlines()):
        m = metas[t["id"]]
        out.append(Item(t["id"], split, t["prompt"], m["source_diff"], m["test_diff"]))
    return out


def items_from_public(root: Path) -> list[Item]:
    """Hand-built tasks in the Harbor layout: instruction.md, solution/fix.patch, tests/hidden/*."""
    out = []
    for d in sorted(p for p in root.iterdir() if (p / "instruction.md").exists()):
        patch = (
            (d / "solution" / "fix.patch").read_text(errors="replace")
            if (d / "solution" / "fix.patch").exists()
            else ""
        )
        hidden = d / "tests" / "hidden"
        tests = "\n".join(
            "+" + ln for f in sorted(hidden.rglob("*")) if f.is_file() for ln in f.read_text(errors="replace").splitlines()
        ) if hidden.exists() else ""  # fmt: skip
        out.append(
            Item(f"public:{d.name}", "public", (d / "instruction.md").read_text(errors="replace"), patch, tests)
        )
    return out


def compare(left: list[Item], right: list[Item], threshold: float = THRESHOLD) -> list[dict]:
    pairs = []
    for a in left:
        for b in right:
            exact = [
                k for k, x, y in (("diff", a.diff_hash, b.diff_hash), ("tests", a.test_hash, b.test_hash)) if x == y
            ]
            est = sum(x == y for x, y in zip(a.sig, b.sig, strict=True)) / PERMUTATIONS
            sim = jaccard(a.shingles, b.shingles) if est >= threshold - 0.1 or exact else None
            if exact or (sim is not None and sim >= threshold):
                pairs.append(
                    {"a": a.id, "b": b.id, "exact": exact, "jaccard": round(sim, 4), "minhash_estimate": round(est, 4)}
                )
    return pairs


def top_similarities(left: list[Item], right: list[Item], k: int = 10) -> list[dict]:
    """The k most similar pairs by MinHash estimate, to show how far below the threshold the rest sit."""
    scored = []
    for a in left:
        for b in right:
            est = sum(x == y for x, y in zip(a.sig, b.sig, strict=True)) / PERMUTATIONS
            scored.append((est, a, b))
    scored.sort(key=lambda t: (-t[0], t[1].id, t[2].id))
    return [
        {"a": a.id, "b": b.id, "minhash_estimate": round(e, 4), "jaccard": round(jaccard(a.shingles, b.shingles), 4)}
        for e, a, b in scored[:k]
    ]
