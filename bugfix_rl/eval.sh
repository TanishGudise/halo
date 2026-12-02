#!/usr/bin/env bash
# The bugfix eval on one Docker host: serve a model with vLLM on one GPU, then score it with
# `python -m bugfix_rl.eval.run_eval` (full tier, seeds 0 1 2) in the Halo image, with no key on the default path.
#
#   bash bugfix_rl/eval.sh <model> <tasks.jsonl | hf://datasets/...> [eval flags]
#
# <model> is a hub id, a model directory under HALO_SCRATCH, or a LoRA checkpoint (a directory holding
# adapter_config.json, such as a training run's checkpoint-N, under HALO_SCRATCH or the repository): an adapter is first
# folded into its base with scripts/after_training/merge_peft_adapters.py into $HALO_SCRATCH/bugfix-eval/merged/<slug>,
# and that directory is served.
#
# Environment (all optional):
#   BUGFIX_SANDBOX  bubblewrap (default: keyless, confined) | local (keyless, not confined) | modal | baseten
#                   (modal: MODAL_TOKEN_ID / MODAL_TOKEN_SECRET; baseten: BASETEN_API_KEY and BASETEN_IMAGE, the
#                   sandbox/<name>:<tag> imported from bugfix_rl/env/sandbox_image; at most 10 workers)
#   SERVER_GPU      default 0;  VLLM_PORT  default 8000;  VLLM_EXTRA_ARGS  extra `vllm serve` flags (e.g. LoRA)
#   GPU_TYPE / TRAIN_IMAGE / VLLM_IMAGE / HALO_SCRATCH / ENV_FILE  as in train.sh
#   OUTPUT_DIR      default $HALO_SCRATCH/bugfix-eval/<model slug>
# bubblewrap runs the eval container with --init --cap-add SYS_ADMIN --security-opt seccomp=unconfined
# --security-opt apparmor=unconfined and a fresh /proc at /run/fullproc, as train.sh does.
set -euo pipefail

model="${1:?usage: bash bugfix_rl/eval.sh <model> <tasks> [eval flags]}"
tasks="${2:?usage: bash bugfix_rl/eval.sh <model> <tasks> [eval flags]}"
shift 2
cd "$(dirname "$0")/.."

sandbox="${BUGFIX_SANDBOX:-bubblewrap}"
port="${VLLM_PORT:-8000}"
case "${GPU_TYPE:-b200}" in
  b200 | b300) image_tag=blackwell ;;
  h100 | h200) image_tag=hopper ;;
  *) echo "GPU_TYPE must be b200, b300, h100 or h200, got '${GPU_TYPE}'" >&2; exit 2 ;;
esac
train_image="${TRAIN_IMAGE:-public.ecr.aws/whitecircle/halo:${image_tag}}"
vllm_image="${VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0}"
env_file="${ENV_FILE:-.env}"
if [ -z "${HALO_SCRATCH:-}" ]; then
  HALO_SCRATCH="$(findmnt -rbno TARGET,AVAIL,FSTYPE 2>/dev/null |
    awk '$1!="/" && $3!~/tmpfs|overlay|squashfs|nfs|fuse|autofs/ && $2+0>20e9{print $2,$1}' | sort -rn | head -1 |
    awk '{print $2}')"
fi
: "${HALO_SCRATCH:?no local mount besides / has 20 GB free: set HALO_SCRATCH to a large host path}"
export HALO_SCRATCH
slug="$(tr -c 'A-Za-z0-9._-' '-' <<<"$model" | sed 's/-*$//')"
if [ -f "$model/adapter_config.json" ]; then
  merged="$HALO_SCRATCH/bugfix-eval/merged/$slug"
  docker run --rm -e PYTHONPATH=/workspace -e HF_HOME="$HALO_SCRATCH/hf" \
    -v "$PWD:/workspace" -v "$HALO_SCRATCH:$HALO_SCRATCH" -w /workspace "$train_image" \
    python scripts/after_training/merge_peft_adapters.py --adapter_dir "$model" --output_dir "$merged"
  model="$merged"
fi
output_dir="${OUTPUT_DIR:-$HALO_SCRATCH/bugfix-eval/$slug}"
mkdir -p "$output_dir" "$HALO_SCRATCH/hf" "$HALO_SCRATCH/tmp"

project="bugfix-eval-${port}"
trap 'COMPOSE_PROJECT_NAME="$project" docker compose -f docker-compose.vllm.yml down >/dev/null 2>&1 || true' EXIT
COMPOSE_PROJECT_NAME="$project" VLLM_IMAGE="$vllm_image" VLLM_MODEL="$model" VLLM_PORT="$port" \
  VLLM_CUDA_DEVICES="${SERVER_GPU:-0}" VLLM_GPU_MEM=0.9 VLLM_TOOL_PARSER=hermes VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS:-}" \
  docker compose -f docker-compose.vllm.yml up -d vllm-server
for _ in $(seq 120); do
  curl -sf "http://localhost:${port}/health" >/dev/null && break
  sleep 10
done
curl -sf "http://localhost:${port}/health" >/dev/null || { echo "vLLM on port $port is not healthy" >&2; exit 1; }

grade_log="\"grade_log_dir\": \"$output_dir/grades\""
env_kwargs="{\"sandbox_backend\": \"$sandbox\", $grade_log}"
flags=()
prelude=""
case "$sandbox" in
  bubblewrap)
    flags=(--init --cap-add SYS_ADMIN --security-opt seccomp=unconfined --security-opt apparmor=unconfined)
    prelude="mkdir -p /run/fullproc && mount -t proc proc /run/fullproc && "
    ;;
  baseten)
    env_kwargs="{\"sandbox_backend\": \"baseten\", $grade_log, \"sandbox_options\": {\"image\": \"${BASETEN_IMAGE:?set BASETEN_IMAGE}\"}}"
    set -- --max_workers 10 "$@"
    ;;
  local | modal) ;;
  *) echo "BUGFIX_SANDBOX must be bubblewrap, local, modal or baseten, got '$sandbox'" >&2; exit 2 ;;
esac
env_args=()
[ -f "$env_file" ] && env_args+=(--env-file "$env_file")

docker run --rm --network host --ulimit nofile=1048576 "${flags[@]}" "${env_args[@]}" \
  -e PYTHONPATH=/workspace -e HF_HOME="$HALO_SCRATCH/hf" -e TMPDIR="$HALO_SCRATCH/tmp" \
  -v "$PWD:/workspace" -v "$HALO_SCRATCH:$HALO_SCRATCH" -w /workspace "$train_image" \
  bash -lc "${prelude}exec python -m bugfix_rl.eval.run_eval --tasks $(printf %q "$tasks") \
    --model $(printf %q "$model") --base_url http://localhost:${port}/v1 \
    --training_config examples/grpo/environmental/bugfix/qwen3-4b-instruct-2507-bugfix-arm-a.yaml \
    --env_kwargs $(printf %q "$env_kwargs") --output_dir $(printf %q "$output_dir") $*"
