"""The general-capability check (bugfix_rl/budget/CAPABILITY.md) on Modal: one H100 serves the model with Halo's vLLM image,
the benchmarks run in CPU containers against it, and each pass writes one JSON per benchmark.

    CAP_MODEL=Qwen/Qwen3-4B-Instruct-2507 python3 -m modal run bugfix_rl/eval/modal_capability.py --passes 2

Benchmarks and tools:
- ``mmlu_pro``: 1,000 TIGER-Lab/MMLU-Pro test items, stratified by category (largest-remainder allocation, seed below),
  graded by Halo's ``eval_env.py --env_type exam_qa`` on Halo's image.
- ``gsm8k``: openai/gsm8k ``main`` test, all 1,319, ``#### N`` reduced to ``N``, same grader.
- ``ifeval``: lm-eval ``ifeval`` through ``local-chat-completions --apply_chat_template``; metric prompt-level strict.
- ``code``: lm-eval ``humaneval_instruct`` + ``mbpp_instruct``, code executed in that Modal container
  (``HF_ALLOW_CODE_EVAL=1 --confirm_run_unsafe_code``). Both tasks end the prompt with an assistant prefix
  (``gen_prefix``); over the chat endpoint it is continued, not closed, through vLLM's ``continue_final_message``.
- ``bfcl``: bfcl-eval, model ``Qwen/Qwen3-4B-Instruct-2507-FC`` (function-calling handler), non-live AST Python
  categories ``simple_python``, ``multiple``, ``parallel``, ``parallel_multiple``.

Decoding is greedy (temperature 0) everywhere. Each output JSON leads with the item ids, then per-item predictions and
correctness, so a paired comparison runs from the files alone. Raw harness outputs also go to the ``bugfix-models``
volume under ``/models/capability/<run tag>/``.

Cost bounds: ``max_containers=1`` on the server (one H100, never more), every function has a ``timeout``, the entrypoint
stops waiting at ``--deadline-min`` and returns, and ``modal run`` without ``--detach`` stops the app when it returns or
the client disconnects.
"""

import json
import os
import random
import re
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

VLLM_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
HALO_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
LM_EVAL_VERSION = "0.4.13"
BFCL_EVAL_VERSION = "2026.3.23"
MODELS_DIR = "/models"
SERVED_PORT = 8000
SERVER_TIMEOUT_SECONDS = 2 * 3600
BENCH_TIMEOUT_SECONDS = 55 * 60
SERVER_STARTUP_SECONDS = 20 * 60
MMLU_PRO_N = 1000
MMLU_PRO_SEED = 20261202
MAX_TOKENS = 4096
CONCURRENCY = 64
BFCL_CATEGORIES = ["simple_python", "multiple", "parallel", "parallel_multiple"]
BENCHMARKS = ["mmlu_pro", "gsm8k", "ifeval", "code", "bfcl"]

app = modal.App("capability-eval")
volume = modal.Volume.from_name("bugfix-models", create_if_missing=True)
# Modal cannot find the image's own Python, so it gets one of its own; ``vllm`` still runs from the image's PATH.
# Modal's runtime on that Python needs its own dependencies (typing_extensions, grpclib, ...), so the matching client
# goes in too. Checked on a CPU container 2026-12-02: ``vllm`` still runs from /usr/bin/python3 (its shebang).
vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE_TAG, add_python="3.12")
    .entrypoint([])
    .pip_install(f"modal=={modal.__version__}")
)
halo_image = modal.Image.from_registry(HALO_IMAGE_TAG).entrypoint([])
lm_eval_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(f"lm-eval[api,ifeval]=={LM_EVAL_VERSION}")
    .env({"HF_ALLOW_CODE_EVAL": "1", "OPENAI_API_KEY": "EMPTY", "TOKENIZERS_PARALLELISM": "false"})
)
bfcl_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install(f"bfcl-eval=={BFCL_EVAL_VERSION}")
    .env({"REMOTE_OPENAI_API_KEY": "EMPTY", "TOKENIZERS_PARALLELISM": "false"})
)


def vllm_command(model: str) -> list[str]:
    """The same ``vllm serve`` flags as bugfix_rl/eval/modal_eval.py."""
    return [
        "vllm", "serve", model, "--port", str(SERVED_PORT), "--dtype", "auto", "--gpu-memory-utilization", "0.9",
        "--enable-prefix-caching", "--enable-auto-tool-choice", "--tool-call-parser", "hermes",
    ]  # fmt: skip


# The model and the web label come from the environment, set locally and carried into the containers by ``env=``:
# a parametrized class would route only with ``?model=`` in the URL, which OpenAI clients never send, and a label
# unique to the run keeps two concurrent runs from taking each other's URL.
MODEL = os.environ.setdefault("CAP_MODEL", "Qwen/Qwen3-4B-Instruct-2507")
LABEL = os.environ.setdefault("CAP_LABEL", f"capability-eval-{int(time.time())}")
RUN_ENV = {"CAP_MODEL": MODEL, "CAP_LABEL": LABEL}


@app.cls(
    gpu="H100",
    image=vllm_image,
    env=RUN_ENV,
    timeout=SERVER_TIMEOUT_SECONDS,
    max_containers=1,
    scaledown_window=15 * 60,
)
@modal.concurrent(max_inputs=1000)
class Server:
    @modal.web_server(port=SERVED_PORT, startup_timeout=SERVER_STARTUP_SECONDS, label=LABEL)
    def serve(self) -> None:
        subprocess.Popen(vllm_command(MODEL))


def run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    print("+", " ".join(cmd), flush=True)  # noqa: T201
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=BENCH_TIMEOUT_SECONDS - 300, **kwargs)
    if done.returncode != 0:
        raise RuntimeError(f"{cmd[:3]} failed ({done.returncode}):\n{done.stdout[-3000:]}\n{done.stderr[-5000:]}")
    return done


def wait_ready(base_url: str) -> None:
    deadline = time.time() + SERVER_STARTUP_SECONDS
    while True:
        try:
            with urllib.request.urlopen(f"{base_url}/models", timeout=60) as resp:
                if resp.status == 200:
                    return
        except Exception:
            if time.time() > deadline:
                raise
        time.sleep(10)


# ---------------------------------------------------------------- MMLU-Pro and GSM8K (Halo's exam_qa)


def stratified_ids(categories: list[str], n: int, seed: int) -> list[int]:
    """Row indices: per-category quotas by largest remainder of the proportional share, each filled by a seeded draw."""
    by_cat: dict[str, list[int]] = {}
    for i, c in enumerate(categories):
        by_cat.setdefault(c, []).append(i)
    total = len(categories)
    shares = {c: n * len(rows) / total for c, rows in sorted(by_cat.items())}
    quota = {c: int(s) for c, s in shares.items()}
    for c in sorted(shares, key=lambda c: (-(shares[c] - quota[c]), c))[: n - sum(quota.values())]:
        quota[c] += 1
    rng = random.Random(seed)
    chosen = [i for c in sorted(by_cat) for i in rng.sample(by_cat[c], quota[c])]
    return sorted(chosen)


def prepare_exam_rows(bench: str, limit: int) -> tuple[list[dict], dict]:
    from datasets import load_dataset  # noqa: PLC0415 — installed inside the Modal halo_image container

    if bench == "mmlu_pro":
        ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
        picked = stratified_ids(list(ds["category"]), MMLU_PRO_N, MMLU_PRO_SEED)
        rows = [
            {
                "id": f"mmlu_pro/{ds[i]['question_id']}",
                "prompt": ds[i]["question"],
                "choices": list(ds[i]["options"]),
                "answer": ds[i]["answer"],
                "category": ds[i]["category"],
            }
            for i in picked
        ]
        meta = {"dataset": "TIGER-Lab/MMLU-Pro", "split": "test", "sample": "stratified by category",
                "seed": MMLU_PRO_SEED, "n": MMLU_PRO_N, "full_size": len(ds)}  # fmt: skip
    else:
        ds = load_dataset("openai/gsm8k", "main", split="test")
        rows = [
            {
                "id": f"gsm8k/{i}",
                "prompt": r["question"],
                "answer": r["answer"].split("####")[-1].strip().replace(",", ""),
                "category": "gsm8k",
            }
            for i, r in enumerate(ds)
        ]
        meta = {"dataset": "openai/gsm8k", "config": "main", "split": "test", "answer": "#### N reduced to N"}
    if limit:
        rows = rows[:limit]
    return rows, meta


def last_assistant_text(sample: dict) -> str:
    traj = sample.get("trajectory") or {}
    messages = traj.get("messages") if isinstance(traj, dict) else None
    for m in reversed(messages or []):
        if m.get("role") == "assistant" and m.get("content"):
            content = m["content"]
            return content if isinstance(content, str) else json.dumps(content)
    return ""


@app.function(image=halo_image, volumes={MODELS_DIR: volume}, timeout=BENCH_TIMEOUT_SECONDS, cpu=4, memory=8192)
def exam_bench(bench: str, model: str, base_url: str, tag: str, limit: int) -> dict:
    wait_ready(base_url)
    out_dir = Path(f"{MODELS_DIR}/capability/{tag}/{bench}")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, meta = prepare_exam_rows(bench, limit)
    data_file = out_dir / "items.jsonl"
    data_file.write_text("".join(json.dumps(r) + "\n" for r in rows))
    results_file = out_dir / "results.json"
    cmd = [
        "python", "scripts/environments/inference/eval_env.py", "--env_type", "exam_qa",
        "--dataset", str(data_file), "--split", "train", "--prompt_field", "prompt", "--answer_field", "answer",
        "--id_field", "id", "--group_by", "category", "--base_url", base_url, "--model", model,
        "--num_examples", "0", "--temperature", "0", "--top_p", "1.0", "--max_tokens", str(MAX_TOKENS),
        "--max_workers", str(CONCURRENCY), "--request_timeout", "1800", "--output_path", str(results_file),
        "--save_trajectories", str(out_dir / "trajectories.jsonl"),
    ]  # fmt: skip
    if bench == "mmlu_pro":
        cmd[cmd.index("--group_by") : cmd.index("--group_by")] = ["--context_fields", "choices"]
    try:
        done = run(cmd, cwd="/workspace", env={**os.environ, "PYTHONPATH": "/workspace"})
    finally:
        volume.commit()
    results = json.loads(results_file.read_text())
    gold = {r["id"]: r for r in rows}
    items = []
    for r in results:
        sample = r["samples"][0]
        items.append(
            {
                "id": r["id"],
                "correct": bool(sample.get("success")),
                "prediction": last_assistant_text(sample),
                "gold": gold[r["id"]]["answer"],
                "category": gold[r["id"]]["category"],
                "error": sample.get("error") or sample.get("generation_error"),
            }
        )
    return {"meta": {**meta, "tool": "halo scripts/environments/inference/eval_env.py --env_type exam_qa",
                     "command": cmd, "report_tail": done.stdout[-2500:]}, "items": items}  # fmt: skip


@app.function(image=lm_eval_image, volumes={MODELS_DIR: volume}, timeout=BENCH_TIMEOUT_SECONDS, cpu=4, memory=8192)
def lm_eval_bench(bench: str, model: str, base_url: str, tag: str, limit: int) -> dict:
    wait_ready(base_url)
    out_dir = Path(f"{MODELS_DIR}/capability/{tag}/{bench}")
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = "ifeval" if bench == "ifeval" else "humaneval_instruct,mbpp_instruct"
    gen_kwargs = "temperature=0"
    if bench == "code":
        # The tasks' gen_prefix ends the chat as an assistant turn; continue it rather than open a new turn.
        gen_kwargs += ",continue_final_message=True,add_generation_prompt=False"
    model_args = (
        f"model={model},base_url={base_url}/chat/completions,num_concurrent={CONCURRENCY},max_retries=5,"
        "tokenized_requests=False,timeout=1800"
    )
    cmd = [
        "lm_eval", "--model", "local-chat-completions", "--model_args", model_args, "--tasks", tasks,
        "--apply_chat_template", "--gen_kwargs", gen_kwargs, "--log_samples", "--output_path", str(out_dir),
        "--seed", "1234",
    ]  # fmt: skip
    if bench == "code":
        cmd.append("--confirm_run_unsafe_code")
    if limit:
        cmd += ["--limit", str(limit)]
    try:
        done = run(cmd, env={**os.environ, "HF_ALLOW_CODE_EVAL": "1"})
    finally:
        volume.commit()
    items = []
    for path in sorted(out_dir.rglob("samples_*.jsonl")):
        task = re.match(r"samples_(.+?)_\d{4}-\d{2}-\d{2}T", path.name).group(1)
        for line in path.read_text().splitlines():
            s = json.loads(line)
            doc = s["doc"]
            if task == "ifeval":
                item_id, correct = f"ifeval/{doc['key']}", bool(s["prompt_level_strict_acc"])
                extra = {"inst_level_strict": s.get("inst_level_strict_acc"),
                         "prompt_level_loose": s.get("prompt_level_loose_acc")}  # fmt: skip
            else:
                metric = next(k for k in s if k.startswith("pass"))
                item_id, correct = f"{task}/{doc['task_id']}", bool(s[metric])
                extra = {"subtask": task, "metric": metric}
            resp = s.get("resps") or [[""]]
            items.append({"id": item_id, "correct": correct, "prediction": resp[0][0] if resp[0] else "",
                          "filtered": (s.get("filtered_resps") or [None])[0], **extra})  # fmt: skip
    items.sort(key=lambda x: (x["id"].split("/")[0], int(re.sub(r"\D", "", x["id"].split("/")[1]) or 0)))
    return {"meta": {"tool": f"lm-eval {LM_EVAL_VERSION}", "tasks": tasks, "gen_kwargs": gen_kwargs,
                     "command": cmd, "report_tail": done.stdout[-2500:]}, "items": items}  # fmt: skip


# ---------------------------------------------------------------- BFCL non-live AST (bfcl-eval)


@app.function(image=bfcl_image, volumes={MODELS_DIR: volume}, timeout=BENCH_TIMEOUT_SECONDS, cpu=4, memory=8192)
def bfcl_bench(bench: str, model: str, base_url: str, tag: str, limit: int) -> dict:
    wait_ready(base_url)
    root = Path(f"/work/bfcl/{tag}")
    root.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "BFCL_PROJECT_ROOT": str(root), "REMOTE_OPENAI_BASE_URL": base_url}
    bfcl_model = f"{model}-FC"
    cats = ",".join(BFCL_CATEGORIES)
    gen = ["bfcl", "generate", "--model", bfcl_model, "--test-category", cats, "--skip-server-setup",
           "--temperature", "0", "--num-threads", str(CONCURRENCY)]  # fmt: skip
    if limit:
        (root / "test_case_ids_to_generate.json").write_text(
            json.dumps({c: [f"{c}_{i}" for i in range(limit)] for c in BFCL_CATEGORIES})
        )
        gen.append("--run-ids")
    run(gen, env=env, cwd=str(root))
    ev = ["bfcl", "evaluate", "--model", bfcl_model, "--test-category", cats]
    if limit:
        ev.append("--partial-eval")
    done = run(ev, env=env, cwd=str(root))
    subprocess.run(["cp", "-r", str(root), f"{MODELS_DIR}/capability/{tag}/bfcl"], check=False)
    volume.commit()

    def jsonl(path: Path) -> list[dict]:
        return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]

    items = []
    for cat in BFCL_CATEGORIES:
        result_file = next(root.rglob(f"*_{cat}_result.json"))
        score_file = next(root.rglob(f"*_{cat}_score.json"))
        score_rows = jsonl(score_file)
        failed = {r["id"]: r for r in score_rows[1:] if "id" in r}
        for r in jsonl(result_file):
            res = r.get("result")
            items.append(
                {
                    "id": f"bfcl/{r['id']}",
                    "correct": r["id"] not in failed,
                    "prediction": res if isinstance(res, str) else json.dumps(res),
                    "category": cat,
                    "error": (failed.get(r["id"]) or {}).get("error_type"),
                }
            )
    return {"meta": {"tool": f"bfcl-eval {BFCL_EVAL_VERSION}", "bfcl_model": bfcl_model, "categories": BFCL_CATEGORIES,
                     "command": gen, "report_tail": done.stdout[-2500:]}, "items": items}  # fmt: skip


BENCH_FUNCTIONS = {"mmlu_pro": exam_bench, "gsm8k": exam_bench, "ifeval": lm_eval_bench, "code": lm_eval_bench,
                   "bfcl": bfcl_bench}  # fmt: skip


def write_output(out_dir: Path, bench: str, pass_no: int, model: str, payload: dict) -> float:
    items = payload["items"]
    acc = sum(i["correct"] for i in items) / len(items) if items else float("nan")
    errors = sum(1 for i in items if i.get("error") and bench != "bfcl")
    empty = sum(1 for i in items if not str(i.get("prediction") or "").strip())
    doc = {
        "item_ids": [i["id"] for i in items],
        "benchmark": bench,
        "pass": pass_no,
        "model": model,
        "decoding": {"temperature": 0, "served_by": VLLM_IMAGE_TAG, "gpu": "1x H100 (Modal)"},
        "versions": {
            "lm_eval": LM_EVAL_VERSION,
            "bfcl_eval": BFCL_EVAL_VERSION,
            "vllm_image": VLLM_IMAGE_TAG,
            "halo_image": HALO_IMAGE_TAG,
        },  # fmt: skip
        "n": len(items),
        "accuracy": acc,
        "generation_errors": errors,
        "empty_predictions": empty,
        "meta": payload["meta"],
        "items": items,
    }
    path = out_dir / f"{bench}_pass{pass_no}.json"
    path.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"[{bench} pass {pass_no}] n={len(items)} acc={acc:.4f} errors={errors} empty={empty} -> {path}", flush=True)  # noqa: T201
    return acc


@app.local_entrypoint()
def main(
    passes: int = 2,
    limit: int = 0,
    out_dir: str = "bugfix_rl/eval/capability",
    benchmarks: str = ",".join(BENCHMARKS),
    deadline_min: float = 100,
) -> None:
    start = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = MODEL
    url = Server().serve.get_web_url()
    print(f"model={model} url={url}", flush=True)  # noqa: T201
    base_url = f"{url}/v1"
    benches = benchmarks.split(",")
    stamp = time.strftime("%Y%m%dT%H%M%S")
    for pass_no in range(1, passes + 1):
        tag = f"{stamp}-{'smoke' if limit else 'full'}-pass{pass_no}"
        calls = {b: BENCH_FUNCTIONS[b].spawn(b, model, base_url, tag, limit) for b in benches}
        for bench, call in calls.items():
            remaining = deadline_min * 60 - (time.time() - start)
            try:
                payload = call.get(timeout=max(remaining, 1))
            except (TimeoutError, modal.exception.TimeoutError):
                print(f"[{bench} pass {pass_no}] DEADLINE reached; cancelling", flush=True)  # noqa: T201
                for c in calls.values():
                    c.cancel()
                return
            except Exception as exc:  # one broken benchmark must not sink the others
                print(f"[{bench} pass {pass_no}] FAILED: {str(exc)[-3000:]}", flush=True)  # noqa: T201
                continue
            write_output(out, bench, pass_no, model, payload)
        print(f"pass {pass_no} done at {(time.time() - start) / 60:.1f} min", flush=True)  # noqa: T201
