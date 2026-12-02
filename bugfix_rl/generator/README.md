# bugfix task generator

Mints bug-fix tasks ([CONTRACT.md](../CONTRACT.md) records) from upstream fix commits of a screened pool of permissively licensed, dependency-free Python repositories. Run every command from the repository root; the generator itself needs only the standard library, `git` and network access to github.com over https (no tokens, no GitHub API).

## Commands

| Step | Command | Writes |
|---|---|---|
| Screen the pool | `python -m bugfix_rl.generator pool --cache <dir> --screening-out <rows.jsonl>` | [../data/pool.json](../data/pool.json) |
| Mint | `python -m bugfix_rl.generator mint --since 2025-09-01 --until 2026-11-30 --cache <dir> --out <dir> [--max-tasks N] [--runner auto\|docker\|bwrap\|local]` | `tasks.jsonl`, `meta.jsonl`, `mint_report.json` |
| Split | `python -m bugfix_rl.generator split --minted <dir> --cut 2026-10-01 --exclude bugfix_rl/data/verify_excluded.txt --out <dir>` | [../data/split.json](../data/split.json), `<out>/train`, `<out>/eval` |
| Dedup | `python -m bugfix_rl.generator dedup --train <dir> --eval <dir> --public <hand-built tasks>` | [../data/dedup_report.json](../data/dedup_report.json) |
| Manifest | `python -m bugfix_rl.generator manifest --splits <dir>` | [../data/tasks_manifest.jsonl](../data/tasks_manifest.jsonl) |
| Grade with the env | `python -m bugfix_rl.generator.verify --tasks <tasks.jsonl> --out <rows.jsonl>` (Halo image) | reference must score 1, no edit 0, under [../env/grading.py](../env/grading.py) |

`--keep-no-hidden` keeps tasks without a hidden fail-to-pass test, which `mint` otherwise rejects; every record says which it is in `has_hidden_f2p`. `meta.jsonl` holds each task's reference fix and diffs: keep the eval split's meta away from training.

## Fresh items

```bash
python -m bugfix_rl.generator mint --newer-than-split bugfix_rl/data/split.json \
    --cache <dir> --out <dir> --max-tasks <N>
python -m bugfix_rl.env.verify_canaries <dir>/tasks.jsonl --out <dir>/tasks.verified.jsonl
```

`--newer-than-split` keeps only fixes strictly after the latest train and eval fix in the split file. With it, `--until` defaults to 3 days before the run date: a commit can reach the default branch a while after its date, so a window that ends at the run date can differ between two runs. A window ending in the past gives the same task ids and contents on every run (candidates are tried in a fixed order and validation keeps only behaviour that is stable over three runs).

## Sandboxes

Upstream code is untrusted and runs only in a sandbox: `docker` (a container from [runner.Dockerfile](runner.Dockerfile), `--network none`, read-only root, no capabilities, unprivileged user) or `bwrap` (a bubblewrap jail with no network, as on the Halo image; it needs the setup in Halo's sandbox docs). `auto` picks bwrap on Linux when it can create a jail, else docker. `--runner local --unsandboxed` runs it on the host and exists only for trusted test fixtures.

Validation runs pytest exactly as the env's full tier does (`python -I -B`, plugin autoload off, `-p no:cacheprovider --rootdir=.`). Each workspace carries a generated root `pytest.ini` (the project's core pytest settings without `addopts` or plugin requirements, with `src` on `pythonpath`) so that invocation runs the project's tests.
