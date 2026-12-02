"""Run an oracle probe job inside the sandbox; standard library only.

Usage: ``python oracle_probe.py <job dir> <work dir>``. Same job format as ``job.py``; every run is a
``report``-mode pytest run of the probe tests, which append one JSON line per recorded value to
``$HOME/oracle_records.jsonl``. Each result carries those lines as ``records``.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import job  # noqa: E402

RECORDS_MAX = 2_000_000


def main() -> None:
    job_dir, work = sys.argv[1], sys.argv[2]
    with open(os.path.join(job_dir, "job.json"), encoding="utf-8") as fh:
        spec_list = json.load(fh)["runs"]
    os.makedirs(work, exist_ok=True)
    records_path = os.path.join(work, "home", "oracle_records.jsonl")
    results = []
    for spec in spec_list:
        if os.path.exists(records_path):
            os.unlink(records_path)
        result = job.run_one(job_dir, work, spec, {})
        records = []
        if os.path.exists(records_path):
            with open(records_path, encoding="utf-8", errors="replace") as fh:
                text = fh.read(RECORDS_MAX)
            for line in text.splitlines():
                try:
                    records.append(json.loads(line))
                except ValueError:
                    records.append({"bad": True})
        result["records"] = records
        results.append(result)
        if result["timed_out"]:
            break
    sys.stdout.write(json.dumps({"results": results}) + "\n")


if __name__ == "__main__":
    main()
