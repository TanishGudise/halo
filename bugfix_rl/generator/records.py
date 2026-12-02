"""Checks every task record must pass before the generator writes it into a split or a manifest."""

HIDDEN_SOURCES = ("upstream", "oracle")


def check_record(record: dict) -> None:
    """Raise ``ValueError`` unless the record carries its reference fix and says where its hidden tests come from.

    ``reference`` (the editable files as the fix leaves them) must be a nonempty map of path to text, so the h1
    diff check always runs against the reference. ``tests.hidden_source`` is ``upstream`` (hidden fail-to-pass
    tests from the fix's own test diff), ``oracle`` (derived from the reference fix, ``bugfix_rl.generator.oracle``)
    and is absent when there is no hidden fail-to-pass test (only with ``mint --keep-no-hidden``). The env's task
    loader accepts exactly these values.
    """
    tid = record.get("id")
    reference = record.get("reference")
    if not isinstance(reference, dict) or not reference:
        raise ValueError(f"task {tid!r}: no reference fix files (reference is empty or missing)")
    if not all(isinstance(k, str) and k and isinstance(v, str) for k, v in reference.items()):
        raise ValueError(f"task {tid!r}: reference must map paths to file text")
    tests = record.get("tests") or {}
    source = tests.get("hidden_source")
    if tests.get("fail_to_pass_hidden"):
        if source not in HIDDEN_SOURCES:
            raise ValueError(f"task {tid!r}: tests.hidden_source must be one of {HIDDEN_SOURCES}, got {source!r}")
    elif "hidden_source" in tests:
        raise ValueError(f"task {tid!r}: tests.hidden_source {source!r} without a hidden fail-to-pass test")
    if bool(record.get("has_hidden_f2p")) != bool(tests.get("fail_to_pass_hidden")):
        raise ValueError(f"task {tid!r}: has_hidden_f2p does not match fail_to_pass_hidden")


def check_records(records: list[dict]) -> None:
    for record in records:
        check_record(record)


def label_hidden_source(record: dict) -> dict:
    """Set ``tests.hidden_source`` of a freshly validated record to ``upstream`` when the fix's own tests gave hidden
    fail-to-pass tests; without any it stays absent (until ``oracle`` adds some)."""
    if record["tests"]["fail_to_pass_hidden"]:
        record["tests"]["hidden_source"] = "upstream"
    else:
        record["tests"].pop("hidden_source", None)
    return record
