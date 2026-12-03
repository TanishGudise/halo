"""The bugfix eval on Modal (PREREG A3.2): Halo's vLLM image serves the model on one H100, the eval command runs in
Halo's Hopper image against it, and the grading sandboxes are Modal sandboxes. It needs Modal credentials (``modal
token new``); every function has a bounded timeout.

    BUGFIX_EVAL_MODEL=Qwen/Qwen3-4B-Instruct-2507 BUGFIX_EVAL_RUN=<name> \\
    modal run bugfix_rl/eval/modal_eval.py --model Qwen/Qwen3-4B-Instruct-2507 \\
        --tasks hf://datasets/<owner>/<name>/<file> [--extra "--seeds 0 1 2"]

Each run writes under ``/models/evals/<model slug>/<tasks file stem>``, so runs on different task files never collide.

A ``--model`` under ``/models`` names the ``bugfix-models`` volume (``modal volume put bugfix-models <dir> <path>``); a
LoRA checkpoint there (a directory holding ``adapter_config.json``) is folded into its base first, into
``/models/merged/<slug>``. Summaries and trajectories go to ``/models/evals/<slug>/<tasks file stem>`` in the same volume.
"""

import os
import re
import shlex
import subprocess
from pathlib import Path

import modal

# Only the local client reads the repository; inside a container this module sits at /root/modal_eval.py.
REPO_ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/workspace")
VLLM_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
HALO_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MODELS_DIR = "/models"
SERVED_PORT = 8000
# Bounds: the server outlives the eval it serves; the eval's three seeds fit well inside its own limit.
SERVER_TIMEOUT_SECONDS = 3 * 3600
EVAL_TIMEOUT_SECONDS = int(2.75 * 3600)
MERGE_TIMEOUT_SECONDS = 3600
SERVER_STARTUP_SECONDS = 20 * 60
EVAL_RECIPE = "examples/grpo/environmental/bugfix/qwen3-4b-instruct-2507-bugfix-arm-a.yaml"

app = modal.App("bugfix-eval")
models = modal.Volume.from_name("bugfix-models", create_if_missing=True)
# Modal cannot detect the interpreter in Halo's vLLM image, so it brings its own for the function runtime; `vllm serve`
# still runs under the image's Python through its own entry point.
vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE_TAG, add_python="3.12")
    .entrypoint([])
    .pip_install(f"modal=={modal.__version__}")
)
halo_image = (
    modal.Image.from_registry(HALO_IMAGE_TAG)
    .entrypoint([])
    .add_local_dir(REPO_ROOT / "bugfix_rl", "/workspace/bugfix_rl")
    .add_local_dir(REPO_ROOT / "examples/grpo/environmental/bugfix", "/workspace/examples/grpo/environmental/bugfix")
)


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-") or "model"


# The served model and the run name are fixed per `modal run` through the environment, not as class parameters: a
# parametrized class's web URL routes only with `?model=` in the query, which an OpenAI client never sends. The secret
# carries both into the containers, so every import of this module agrees. One label per run keeps two concurrent runs
# from taking each other's URL.
EVAL_MODEL = os.environ.get("BUGFIX_EVAL_MODEL", "Qwen/Qwen3-4B-Instruct-2507")
EVAL_RUN = slug(os.environ.get("BUGFIX_EVAL_RUN", "eval")).lower()[:40]
# Optional context cap for a model whose weights leave less of the H100 to the KV cache than Qwen3-4B's (PREREG A15:
# the recipes bound a row at 72,384 tokens, so a cap above that changes no episode). Empty keeps vLLM's default.
EVAL_MAX_MODEL_LEN = os.environ.get("BUGFIX_EVAL_MAX_MODEL_LEN", "")
run_env = modal.Secret.from_dict(
    {"BUGFIX_EVAL_MODEL": EVAL_MODEL, "BUGFIX_EVAL_RUN": EVAL_RUN, "BUGFIX_EVAL_MAX_MODEL_LEN": EVAL_MAX_MODEL_LEN}
)


def vllm_command(model: str, max_model_len: str = "") -> list[str]:
    """``vllm serve`` as the training servers run it, minus the weight-sync flags an eval does not use."""
    command = [
        "vllm", "serve", model, "--port", str(SERVED_PORT), "--dtype", "auto", "--gpu-memory-utilization", "0.9",
        "--enable-prefix-caching", "--enable-auto-tool-choice", "--tool-call-parser", "hermes",
    ]  # fmt: skip
    return [*command, "--max-model-len", max_model_len] if max_model_len else command


def eval_command(model: str, tasks: str, base_url: str, output_dir: str, extra: list[str]) -> list[str]:
    """``python -m bugfix_rl.eval.run_eval`` under the recipe's contract, grading on Modal sandboxes."""
    env_kwargs = f'{{"sandbox_backend": "modal", "grade_log_dir": "{output_dir}/grades"}}'
    return [
        "python", "-m", "bugfix_rl.eval.run_eval", "--tasks", tasks, "--model", model, "--base_url", base_url,
        "--training_config", EVAL_RECIPE, "--env_kwargs", env_kwargs, "--output_dir", output_dir, *extra,
    ]  # fmt: skip


# One container, many requests in flight: without these, Modal starts a new H100 container for each concurrent request
# (CP1, 2026-12-02: about 9 H100-hours billed for about 3 of serving).
@app.cls(
    gpu="H100",
    image=vllm_image,
    volumes={MODELS_DIR: models},
    timeout=SERVER_TIMEOUT_SECONDS,
    secrets=[run_env],
    max_containers=1,
)
@modal.concurrent(max_inputs=128)
class Server:
    @modal.web_server(port=SERVED_PORT, startup_timeout=SERVER_STARTUP_SECONDS, label=f"bugfix-eval-{EVAL_RUN}")
    def serve(self) -> None:
        model = EVAL_MODEL
        if os.path.isfile(f"{model}/adapter_config.json"):  # merged by `main` before the first request
            model = f"{MODELS_DIR}/merged/{slug(model)}"
        subprocess.Popen(vllm_command(model, EVAL_MAX_MODEL_LEN))


@app.function(image=halo_image, volumes={MODELS_DIR: models}, timeout=MERGE_TIMEOUT_SECONDS, memory=32768)
def merge_adapter(adapter_dir: str) -> str:
    """The adapter folded into its base, in the volume; a directory already merged is reused."""
    merged = f"{MODELS_DIR}/merged/{slug(adapter_dir)}"
    if not os.path.isfile(f"{merged}/config.json"):
        subprocess.run(
            [
                "python",
                "scripts/after_training/merge_peft_adapters.py",
                "--adapter_dir",
                adapter_dir,
                "--output_dir",
                merged,
            ],
            cwd="/workspace",
            check=True,
            timeout=MERGE_TIMEOUT_SECONDS - 120,
        )
        models.commit()
    return merged


@app.function(image=halo_image, volumes={MODELS_DIR: models}, timeout=EVAL_TIMEOUT_SECONDS, cpu=8, memory=16384)
def score(model: str, tasks: str, base_url: str, extra: list[str]) -> str:
    """The eval's printed report; its files are committed to the volume."""
    output_dir = f"{MODELS_DIR}/evals/{slug(model)}/{slug(Path(tasks).stem)}"
    try:
        finished = subprocess.run(
            eval_command(model, tasks, base_url, output_dir, extra),
            cwd="/workspace",
            env={**os.environ, "PYTHONPATH": "/workspace"},
            capture_output=True,
            text=True,
            timeout=EVAL_TIMEOUT_SECONDS - 300,
        )
    finally:
        models.commit()
    if finished.returncode != 0:
        raise RuntimeError(f"the eval failed ({finished.returncode}):\n{finished.stderr[-4000:]}")
    return finished.stdout


@app.function(image=halo_image, volumes={MODELS_DIR: models}, timeout=60)
def is_adapter(path: str) -> bool:
    return os.path.isfile(f"{path}/adapter_config.json")


@app.local_entrypoint()
def main(model: str, tasks: str, extra: str = "") -> None:
    if model != EVAL_MODEL:
        raise SystemExit(
            f"set BUGFIX_EVAL_MODEL={model} (and a distinct BUGFIX_EVAL_RUN per concurrent run) for this run"
        )
    if model.startswith(f"{MODELS_DIR}/") and is_adapter.remote(model):
        model = merge_adapter.remote(model)
    url = Server().serve.get_web_url()
    print(score.remote(model, tasks, f"{url}/v1", shlex.split(extra)))  # noqa: T201
