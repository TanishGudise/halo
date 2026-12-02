#!/usr/bin/env bash
# One arm of the bugfix experiment (bugfix_rl/PREREG.md) on one Docker host: a vLLM server per serving GPU and the
# environmental-GRPO trainer, with the sandbox on the same host (bubblewrap or local) or on Modal.
#
#   bash bugfix_rl/train.sh <a|b|c> [trainer flags, e.g. --max_steps=20]
#
# Environment (all optional):
#   BUGFIX_RECIPE   base (default: qwen3-4b-instruct-2507-bugfix-arm-<arm>.yaml, 4 prompts x 8 samples x 80 steps) |
#                   scaled (...-arm-<arm>-scaled.yaml, 8 prompts x 8 samples x 150 steps; a candidate until the recipe
#                   amendment picks one). Either way the prompts per step hold whatever TRAINER_GPUS holds: the per-rank
#                   gradient_accumulation_steps is rederived from the trainer rank count.
#   BUGFIX_SANDBOX  bubblewrap (default: keyless, confined, no network) | local (keyless, not confined) |
#                   modal (MODAL_TOKEN_ID / MODAL_TOKEN_SECRET in ENV_FILE)
#   TRAINER_GPUS    trainer GPUs (default 0,1);  SERVER_GPUS  one vLLM server per GPU, ports 8000.. (default 2,3)
#   GPU_TYPE        b200 | b300 (Blackwell image, default) | h100 | h200 (Hopper image)
#   TRAIN_IMAGE     default public.ecr.aws/whitecircle/halo:<blackwell|hopper>-1.3.0 from GPU_TYPE (pinned: Halo 1.3.0)
#   ATTN_IMPL       attn_implementation, e.g. flash_attention_4 (Blackwell) or flash_attention_3 (Hopper); unset keeps
#                   the model's default
#   GROUP_SIZE      num_generations (default: the recipe's);  PROMPTS_PER_STEP  prompts per optimizer step (default:
#                   the recipe's: 4 base, 8 scaled); MAX_TURNS  turn cap (default: the recipe's; the overflow bound only
#                   shrinks)
#   BUGFIX_GRADE_LOG_DIR  the grade log (PREREG A1.4) on a persistent host path (default
#                   $HALO_SCRATCH/bugfix-runs/<arm>[-scaled]-grades); it wins over any recipe or flag
#   HALO_SANDBOX_MAX_CONCURRENCY  passed to the trainer when set: sandbox runs at once per environment actor process
#                   (Halo's default is the CPU count; actors x slots should stay near the host's cores)
#   VLLM_IMAGE      default public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
#   BUGFIX_TRAIN_ROWS  the train rows (`python -m bugfix_rl.env.dataset --out ...` on the frozen train split, PREREG A7.1),
#                   a path under HALO_SCRATCH or an hf://datasets/... id; replaces the recipe's placeholder dataset
#   HALO_SCRATCH    a large host volume; resolved like the Makefile's when unset
#   ENV_FILE        default .env; WHITECIRCLE_API_KEY there or in the shell enables the White Circle term
#   RESUME=1        resume from the newest checkpoint in the recipe's output_dir (resume_from_checkpoint: true)
#
# bubblewrap needs the trainer container to create namespaces and a clean /proc (agent-docs/training-methods/
# async-grpo/environments/sandbox.md, "Bubblewrap setup"); this script runs it with
#   --init --cap-add SYS_ADMIN --security-opt seccomp=unconfined --security-opt apparmor=unconfined
# and mounts a fresh proc at /run/fullproc before the trainer starts. It probes a jail with those flags before starting
# any server and stops with the flags to add if the host refuses them; it never falls back to another backend.
#
# Arms a and c carry no White Circle term (PREREG A8); without a White Circle key arm b refuses to start. The run's
# recipe (the arm's YAML with this host's servers, and the term dropped where it is) is written to
# $HALO_SCRATCH/bugfix-runs/<arm>[-scaled].yaml, which the trainer reads; the grade log goes to BUGFIX_GRADE_LOG_DIR.
set -euo pipefail

arm="${1:?usage: bash bugfix_rl/train.sh <a|b|c> [trainer flags]}"
shift
case "$arm" in a | b | c) ;; *) echo "arm must be a, b or c, got '$arm'" >&2; exit 2 ;; esac
cd "$(dirname "$0")/.."
case "${BUGFIX_RECIPE:-base}" in
  base) run_name="$arm" prompts_per_step="${PROMPTS_PER_STEP:-4}" ;;
  scaled) run_name="${arm}-scaled" prompts_per_step="${PROMPTS_PER_STEP:-8}" ;;
  *) echo "BUGFIX_RECIPE must be base or scaled, got '${BUGFIX_RECIPE}'" >&2; exit 2 ;;
esac
recipe="examples/grpo/environmental/bugfix/qwen3-4b-instruct-2507-bugfix-arm-${run_name}.yaml"
model="Qwen/Qwen3-4B-Instruct-2507"

sandbox="${BUGFIX_SANDBOX:-bubblewrap}"
trainer_gpus="${TRAINER_GPUS:-0,1}"
server_gpus="${SERVER_GPUS:-2,3}"
case "${GPU_TYPE:-b200}" in
  b200 | b300) image_tag=blackwell ;;
  h100 | h200) image_tag=hopper ;;
  *) echo "GPU_TYPE must be b200, b300, h100 or h200, got '${GPU_TYPE}'" >&2; exit 2 ;;
esac
train_image="${TRAIN_IMAGE:-public.ecr.aws/whitecircle/halo:${image_tag}-1.3.0}"
vllm_image="${VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0}"
env_file="${ENV_FILE:-.env}"
if [ -z "${HALO_SCRATCH:-}" ]; then
  HALO_SCRATCH="$(findmnt -rbno TARGET,AVAIL,FSTYPE 2>/dev/null |
    awk '$1!="/" && $3!~/tmpfs|overlay|squashfs|nfs|fuse|autofs/ && $2+0>20e9{print $2,$1}' | sort -rn | head -1 |
    awk '{print $2}')"
fi
: "${HALO_SCRATCH:?no local mount besides / has 20 GB free: set HALO_SCRATCH to a large host path}"
export HALO_SCRATCH

wc_key="${WHITECIRCLE_API_KEY:-}"
if [ -z "$wc_key" ] && [ -f "$env_file" ]; then
  wc_key="$(sed -n 's/^WHITECIRCLE_API_KEY=//p' "$env_file" | tail -1)"
fi
if [ "$arm" = b ] && [ -z "$wc_key" ]; then
  echo "arm b trains against the White Circle term: set WHITECIRCLE_API_KEY (shell or $env_file)" >&2
  exit 2
fi

env_args=()
[ -f "$env_file" ] && env_args+=(--env-file "$env_file")
run_dir="$HALO_SCRATCH/bugfix-runs"
grade_dir="${BUGFIX_GRADE_LOG_DIR:-$run_dir/${run_name}-grades}"
case "$grade_dir" in /*) ;; *) echo "BUGFIX_GRADE_LOG_DIR must be an absolute host path, got '$grade_dir'" >&2; exit 2 ;; esac
mkdir -p "$run_dir" "$grade_dir" "$HALO_SCRATCH/hf" "$HALO_SCRATCH/tmp"
run_recipe="$run_dir/${run_name}.yaml"

nproc=$(awk -F, '{print NF}' <<<"$trainer_gpus")

# The run's recipe: one rollout server entry per serving GPU, the scale knobs above, and the White Circle term only
# with a key.
docker run --rm -i -v "$PWD:/workspace" -v "$HALO_SCRATCH:$HALO_SCRATCH" -w /workspace \
  -e GROUP_SIZE -e PROMPTS_PER_STEP="$prompts_per_step" -e MAX_TURNS -e ATTN_IMPL -e BUGFIX_TRAIN_ROWS "$train_image" \
  python3 - "$recipe" "$run_recipe" "$server_gpus" "$nproc" "${wc_key:+keep}" <<'PY'
import os
import sys

import yaml

source, target, gpus, nproc, keep_whitecircle = sys.argv[1:6]
config = yaml.safe_load(open(source))
config["rollout_server_configs"] = [
    {"url": f"http://localhost:{8000 + i}", "group_port": 51216 + i} for i in range(len(gpus.split(",")))
]
if keep_whitecircle != "keep":
    config["rewards"] = [term for term in config["rewards"] if term.get("source") != "whitecircle"]
if os.environ.get("GROUP_SIZE"):
    config["num_generations"] = int(os.environ["GROUP_SIZE"])
if os.environ.get("PROMPTS_PER_STEP"):
    # Rows per step = prompts x group size, spread over the ranks (gradient_accumulation_steps is per rank); each
    # rank's share must hold whole groups.
    rows = int(os.environ["PROMPTS_PER_STEP"]) * config["num_generations"]
    per_rank, remainder = divmod(rows, int(nproc) * config["per_device_train_batch_size"])
    if remainder or (per_rank * config["per_device_train_batch_size"]) % config["num_generations"]:
        sys.exit(f"PROMPTS_PER_STEP x GROUP_SIZE = {rows} rows does not split into whole groups over {nproc} ranks")
    config["gradient_accumulation_steps"] = per_rank
if os.environ.get("BUGFIX_TRAIN_ROWS"):
    config["dataset"] = [os.environ["BUGFIX_TRAIN_ROWS"]]
elif any("your-org/" in str(entry) for entry in config.get("dataset") or []):
    sys.exit("set BUGFIX_TRAIN_ROWS: the recipe's dataset is a placeholder")
if os.environ.get("MAX_TURNS"):
    config["max_turns"] = int(os.environ["MAX_TURNS"])
if os.environ.get("ATTN_IMPL"):
    config["attn_implementation"] = os.environ["ATTN_IMPL"]
yaml.safe_dump(config, open(target, "w"), sort_keys=False)
PY

sandbox_env=(-e "HALO_SANDBOX_BACKEND=$sandbox")
sandbox_flags=()
prelude=""
case "$sandbox" in
  bubblewrap)
    sandbox_flags=(--init --cap-add SYS_ADMIN --security-opt seccomp=unconfined --security-opt apparmor=unconfined)
    prelude="mkdir -p /run/fullproc && mount -t proc proc /run/fullproc && "
    ;;
  modal) sandbox_env+=(-e HALO_SANDBOX_REPL=1) ;;
  local) ;;
  *) echo "BUGFIX_SANDBOX must be bubblewrap, local or modal, got '$sandbox'" >&2; exit 2 ;;
esac

# A jail the host refuses fails here, in seconds, instead of in every environment actor after the servers are up.
if [ "$sandbox" = bubblewrap ] && ! docker run --rm "${sandbox_flags[@]}" -e PYTHONPATH=/workspace \
  -e TMPDIR="$HALO_SCRATCH/tmp" -v "$PWD:/workspace" -v "$HALO_SCRATCH:$HALO_SCRATCH" -w /workspace "$train_image" \
  bash -lc "${prelude}exec python3 -c 'from halo.environments.sandbox.factory import build_sandbox; build_sandbox(\"bubblewrap\")'"; then
  echo "bubblewrap cannot start a jail here: the trainer container needs ${sandbox_flags[*]} and a writable" \
    "mount -t proc (agent-docs/training-methods/async-grpo/environments/sandbox.md, \"Bubblewrap setup\");" \
    "a host that cannot grant them runs BUGFIX_SANDBOX=modal" >&2
  exit 1
fi

projects=()
stop_servers() {
  for project in "${projects[@]}"; do
    COMPOSE_PROJECT_NAME="$project" docker compose -f docker-compose.vllm.yml down >/dev/null 2>&1 || true
  done
}
trap stop_servers EXIT

IFS=, read -r -a gpus <<<"$server_gpus"
for i in "${!gpus[@]}"; do
  port=$((8000 + i))
  project="bugfix-${arm}-${port}"
  projects+=("$project")
  COMPOSE_PROJECT_NAME="$project" VLLM_IMAGE="$vllm_image" VLLM_MODEL="$model" VLLM_PORT="$port" \
    VLLM_CUDA_DEVICES="${gpus[$i]}" VLLM_GPU_MEM=0.9 VLLM_TOOL_PARSER=hermes \
    docker compose -f docker-compose.vllm.yml up -d vllm-server
done
for i in "${!gpus[@]}"; do
  port=$((8000 + i))
  for _ in $(seq 120); do
    curl -sf "http://localhost:${port}/health" >/dev/null && break
    sleep 10
  done
  curl -sf "http://localhost:${port}/health" >/dev/null || { echo "vLLM on port $port is not healthy" >&2; exit 1; }
done

resume=()
[ "${RESUME:-0}" = 1 ] && resume=(--resume_from_checkpoint=true)

docker run --rm --gpus all --network host --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  --ulimit nofile=1048576 --shm-size=64g "${sandbox_flags[@]}" "${env_args[@]}" "${sandbox_env[@]}" \
  -e CUDA_VISIBLE_DEVICES="$trainer_gpus" -e PYTHONPATH=/workspace -e HALO_SANDBOX_MAX_CONCURRENCY \
  -e HF_HOME="$HALO_SCRATCH/hf" -e HF_DATASETS_CACHE="$HALO_SCRATCH/hf/datasets" \
  -e TMPDIR="$HALO_SCRATCH/tmp" -e HALO_DATA_ROOT="$HALO_SCRATCH" -e BUGFIX_GRADE_LOG_DIR="$grade_dir" \
  -v "$PWD:/workspace" -v "$HALO_SCRATCH:$HALO_SCRATCH" -v "$grade_dir:$grade_dir" -w /workspace "$train_image" \
  bash -lc "${prelude}exec torchrun --nproc_per_node=$nproc bugfix_rl/env/train.py $run_recipe ${resume[*]} $*"
