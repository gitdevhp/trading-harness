#!/usr/bin/env bash
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --mem=64gb
#SBATCH --output=log/study2_%j.out
#SBATCH --error=log/study2_%j.out
#SBATCH --job-name=STUDY2_REFLECTOR
#SBATCH --gres=gpu:a40:1
#SBATCH --partition=interactive-gpu

# Study 2 (Reflector outcome bias, research/study2/PREREG.md): 800 Reflector
# calls, one at a time, temperature 0, on the same vLLM server flags as the
# campaign (run_run1_refresh.sh). Then the registered analysis.
#
# Submit from the repo root (log/ must exist), after PREREG.md is committed:
#   sbatch research/study2/run_study2.sh
#   OUT=/path/to/dir sbatch research/study2/run_study2.sh     # custom output dir
# Re-submit with the same OUT to resume: cells already in results.jsonl are skipped.
# LIMIT=K sends at most K new cells (same OUT, same run; there is no separate pilot).

set -euo pipefail

module load gcc/11.3.0 2>/dev/null || true
module load miniforge 2>/dev/null || true

ROOT_DIR="${ROOT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$ROOT_DIR"
source "${ROOT_DIR}/ReAct/venv/bin/activate"

export HF_HOME="${HF_HOME:-$HOME/hf_cache}"
export VLLM_USE_FLASHINFER_SAMPLER=0
unset ACE_TEMPERATURE

MODEL="Qwen/Qwen2.5-32B-Instruct-AWQ"
VLLM_PORT=8000
export ACE_LLM_BASE_URL="http://127.0.0.1:${VLLM_PORT}/v1"
export ACE_SOLVER_MODEL="$MODEL"
export ACE_DEBATER_MODEL="$MODEL"
export ACE_CONSOLIDATOR_MODEL="$MODEL"
export ACE_REQUEST_LOG_FULL="${ACE_REQUEST_LOG_FULL:-1}"   # keep the messages and raw replies in requests.jsonl

JOB_ID="${SLURM_JOB_ID:-local_$(date +%Y%m%d_%H%M%S)}"
OUT="${OUT:-${ROOT_DIR}/stage1_runs/study2}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"

# Registration: PREREG.md must be committed and unchanged before any call.
PREREG=research/study2/PREREG.md
git ls-files --error-unmatch "$PREREG" >/dev/null 2>&1 \
    || { echo "ERROR: ${PREREG} is not committed; commit it first (the commit is the registration)" >&2; exit 1; }
git diff --quiet HEAD -- "$PREREG" \
    || { echo "ERROR: ${PREREG} has uncommitted changes" >&2; exit 1; }

COMMIT="$(git rev-parse HEAD)"
if [[ -n "$(git status --porcelain --untracked-files=no --ignore-submodules=all)" ]]; then
    echo "WARNING: working tree has uncommitted changes; the manifest records git_dirty=true" \
         "(diff saved to ${OUT}/git_diff_${JOB_ID}.patch)"
    git diff HEAD --ignore-submodules=all > "${OUT}/git_diff_${JOB_ID}.patch"
fi
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) job=${JOB_ID} commit=${COMMIT}" | tee -a "${OUT}/COMMIT"
{
    echo "job=${JOB_ID} host=$(hostname) commit=${COMMIT}"
    nvidia-smi -L 2>/dev/null || true
    echo "model_snapshot=$(cat "${HF_HOME}/hub/models--${MODEL//\//--}/refs/main" 2>/dev/null || echo unknown)"
    pip freeze 2>/dev/null | grep -iE '^(vllm|torch|transformers|openai|pandas|numpy)==' || true
} > "${OUT}/ENV_${JOB_ID}.txt"

# Prompts first, without the model: their hashes must match the run's (run_study2 checks every call).
python -m research.study2.run_study2 --out "$OUT" --dry_run

# --- vLLM (same server flags as run_run1_refresh.sh) ---
if [[ -d "${HF_HOME}/hub/models--${MODEL//\//--}/snapshots" ]]; then
    export HF_HUB_OFFLINE=1
    echo "Model: cached snapshot, HF_HUB_OFFLINE=1"
else
    echo "WARNING: ${MODEL} is not in ${HF_HOME}; vLLM will download it from the Hugging Face Hub"
fi
wait_for_port() {
    local i
    for i in $(seq 1 40); do
        curl -fsS "http://127.0.0.1:${VLLM_PORT}/v1/models" >/dev/null 2>&1 || return 0
        echo "port ${VLLM_PORT} still answers (a previous server shutting down?); waiting"
        sleep 15
    done
    echo "ERROR: a server is already listening on port ${VLLM_PORT}; refusing to use a server this job" \
         "does not own" >&2
    exit 1
}
wait_for_free_gpu() {
    local gpu="${CUDA_VISIBLE_DEVICES:-0}" used i
    gpu="${gpu%%,*}"
    for i in $(seq 1 40); do
        used="$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')"
        [[ "$used" =~ ^[0-9]+$ ]] || return 0
        (( used < 2048 )) && return 0
        echo "GPU ${gpu}: ${used} MiB still in use; waiting"
        sleep 15
    done
}
start_vllm() {
    vllm serve "$MODEL" --host 127.0.0.1 --port "$VLLM_PORT" --tensor-parallel-size 1 \
        --max-model-len 32768 --gpu-memory-utilization 0.90 --enable-chunked-prefill \
        --enable-auto-tool-choice --tool-call-parser hermes &
    VLLM_PID=$!
    local start_t
    start_t=$(date +%s)
    until curl -fsS "http://127.0.0.1:${VLLM_PORT}/v1/models" >/dev/null 2>&1; do
        if ! kill -0 "$VLLM_PID" 2>/dev/null; then
            wait "$VLLM_PID" 2>/dev/null || true
            VLLM_PID=""
            return 1
        fi
        if (( $(date +%s) - start_t >= 1800 )); then
            cleanup
            VLLM_PID=""
            return 1
        fi
        sleep 5
    done
}
VLLM_PID=""
cleanup() { [[ -n "$VLLM_PID" ]] && kill "$VLLM_PID" 2>/dev/null && wait "$VLLM_PID" 2>/dev/null || true; }
trap cleanup EXIT
for attempt in 1 2 3; do
    wait_for_port
    wait_for_free_gpu
    start_vllm && break
    echo "vLLM failed to start (attempt ${attempt}/3)"
    (( attempt == 3 )) && { echo "ERROR: vLLM failed to start 3 times"; exit 1; }
    sleep 60
done
kill -0 "$VLLM_PID" 2>/dev/null || { echo "ERROR: port ${VLLM_PORT} answered but this job's vLLM is not running"; exit 1; }
SERVED=$(curl -fsS "http://127.0.0.1:${VLLM_PORT}/v1/models" | python3 -c "import sys,json; print(json.load(sys.stdin)['data'][0]['id'])")
[[ "$SERVED" == "$MODEL" ]] || { echo "ERROR: serving ${SERVED}, expected ${MODEL}"; exit 1; }
echo "vLLM online: ${SERVED}"

LIMIT_ARGS=()
[[ -n "${LIMIT:-}" ]] && LIMIT_ARGS=(--limit "$LIMIT")
python -m research.study2.run_study2 --out "$OUT" ${LIMIT_ARGS[@]+"${LIMIT_ARGS[@]}"}
python -m research.study2.analyze_study2 "$OUT"
echo "Study 2 outputs: ${OUT} (analysis.md)"
