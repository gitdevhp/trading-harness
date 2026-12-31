#!/usr/bin/env bash
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --mem=64gb
#SBATCH --output=log/run1_refresh_%j.out
#SBATCH --error=log/run1_refresh_%j.out
#SBATCH --job-name=ACE_RUN1_REFRESH
#SBATCH --gres=gpu:a40:1
#SBATCH --partition=interactive-gpu

# Re-runs the RUN 1 table cells that the fixes invalidated, then prints the
# table in the same 14 columns (paste into Sheets). Temperature stays 0.0.
#
# Which cells (default):
#   * sp30 + diversified40, ALL 7 systems — past 26 tickers the old asset labels
#     became ASSET_[ / ASSET_] ..., so every script (QWEN/REACT/HARNESS too)
#     parsed only 26 allocation keys.
#   * ADAP in all 6 universes — the ADAP row is now ADAP-v2 (--systems adap_v2).
#   * MEMORY, DEBATER, DUAL in tech18/mag7/balanced15/volatile25 —
#       MEMORY + DUAL: re-run without the RiskTuner (RISK_TUNER=off), so every
#         system shares the same fixed risk harness (clean ablation);
#       DEBATER: the shared Debater prompt changed on 2026-09-22 22:57 UTC
#         (b2c9a69); re-run so it is guaranteed to match the code ADAP-v2 uses.
#   Reused unchanged: QWEN / REACT / HARNESS in the 4 small universes
#   (ReAct scripts untouched since 2026-09-17 apart from the label fix, which
#   does not affect universes of <= 26 tickers).
#
# Options (environment variables):
#   RISK_TUNER=off|on   off (default): MEMORY/DUAL/ADAP all run WITHOUT the RiskTuner.
#                       on: memory systems keep the RiskTuner (then disclose it in the
#                       paper); MEMORY/DUAL in the 4 small universes are not re-run.
#                       Note: ADAP-v2's memory freeze also pauses its RiskTuner updates.
#                       A RUN_DIR started with one setting refuses to resume with the other.
#   REUSE_DEBATER=1     do not re-run DEBATER in the 4 small universes — only if job
#                       1706716 ran on a checkout that already contained b2c9a69.
#   FULL=1              all 42 cells, i.e. QWEN/REACT/HARNESS in every universe as well. Replicates
#                       use FULL=1, and summarize_runs needs every run to hold the same cells, so
#                       complete a FULL=0 run by re-submitting it with the same OUT_ROOT and
#                       RUN_LABEL plus FULL=1 (finished cells are skipped; only the rest run).
#   EXTRAS=1            also run the rows that tie the extension to the peer's paper:
#                       REMO (faithful ReMo Alg. 1), AUTOGOV (faithful AutoGovern Alg. 2;
#                       ADAP = AUTOGOV + outcome grounding) and DEBATER+STOP (ADAP's stops
#                       without memory).
#   PREFIX_CACHING=on   on (default): vLLM's prefix caching, as campaign_2024 ran. off: serve with
#                       --no-enable-prefix-caching, which the Stage 1 pilot showed makes a rerun bit-identical
#                       (stage1_2024/determinism). Recorded in RUN_CONFIG, so a RUN_DIR cannot mix the two;
#                       use a new OUT_ROOT (e.g. campaign_2024_nocache) for a deterministic replicate.
#   RUN_LABEL=run1      output subdirectory; use run2 / run3 for replicates (FULL=1).
#   LABEL_SEED=0        0 (default): each universe's canonical ticker order. N > 0: a fixed
#                       shuffle of every universe's tickers (ace_harness/universes.py), i.e. the
#                       same data under different anonymous labels and listing order. Greedy
#                       decoding makes a rerun on identical inputs bit-identical (run1 and run2
#                       of campaign_2024 matched in every cell), so replicates must perturb
#                       something irrelevant: run1 keeps seed 0, run2 / run3 use seeds 2 / 3.
#   ONLY="u:s u:s"      run exactly these cells instead (e.g. ONLY="mag7:adap sp30:qwen"
#                       END_DATE=2024-03-31 for a quick GPU smoke test). Systems: qwen react harness
#                       memory debater dual adap remo autogov debater_stop remo_cal autogov_cal.
#   remo_cal / autogov_cal (ONLY only): REMO and AUTOGOV with the calibrated rubric critic
#                       (ace_harness/critic_cal.py; research/docs/autogov_cal_prereg.md). They need
#                       CRITIC_TAU_FILE=<absolute path of the calibration job's tau.json>, PREFIX_CACHING=off,
#                       RISK_TUNER=off, a clean tree and the campaign's price snapshot in
#                       OUT_ROOT/price_cache; every check runs before anything is written. Their cells
#                       always log requests, vLLM's output goes to RUN_DIR/vllm_<job>.log and it must report
#                       enable_prefix_caching=False. CRITIC_TAU in the RUN_DIR pins the tau file's sha256.
#   LOG_REQUESTS=1      also pass --log_requests to every other ace cell (<stem>_requests.jsonl; logging
#                       never changes a request). Default 0.
#   VLLM_PORT=8000      the port this job's vLLM serves on (default 8000). auto: a free port derived from
#                       SLURM_JOB_ID (python -m ace_harness.vllm_port), so jobs on different GPUs of one
#                       node can run at once. The ReAct scripts (qwen, react, harness) always use 8000, so
#                       their cells refuse any other port.
#   DRY_RUN=1           run every check and print every cell command and the vLLM command line; start
#                       nothing and write nothing (a tau file that does not exist yet is a WARNING).
#   ROOT_DIR=dir        the checkout to run from (default /users/2/cai00317/trading-harness); pass it
#                       inline, never export it. PYTHON=python is the interpreter.
#   BASE_TSV=path       your current RUN 1 table (TSV, same columns): the printed
#                       table merges the new cells into it.
#   OUT_ROOT=dir        default ${ROOT_DIR}/run1_refresh_<jobid>; re-submit with the same
#                       OUT_ROOT to resume (finished cells are skipped). A RUN_DIR remembers its
#                       dates, model and budgets (RUN_CONFIG) and refuses to resume with others.
#                       Prices are downloaded once into OUT_ROOT/price_cache and reused under that
#                       OUT_ROOT: all ace cells of every replicate read one snapshot, and each ReAct
#                       script (QWEN, REACT, HARNESS) reads its own snapshot in every replicate.
#                       RUN_CONFIG also holds the commit: never pull or edit this checkout while a
#                       campaign is running, and never resume a pre-fix OUT_ROOT (refresh_2024).
#
# Submit from the repo root (SLURM writes log/run1_refresh_<jobid>.out there; log/ must exist).
# With the default VLLM_PORT=8000 every job serves on port 8000, so chain the replicates instead of
# running them together; VLLM_PORT=auto lets jobs on different GPUs run at once
# (pass every variable inline: sbatch exports the submitting shell's environment):
#   C=$PWD/campaign_2024
#   j1=$(OUT_ROOT=$C RUN_LABEL=run1 LABEL_SEED=0 FULL=1 EXTRAS=1 sbatch --parsable run_run1_refresh.sh)
#   j2=$(OUT_ROOT=$C RUN_LABEL=run2 LABEL_SEED=2 FULL=1 EXTRAS=1 sbatch --parsable --dependency=afterany:${j1%%;*} run_run1_refresh.sh)
#   OUT_ROOT=$C RUN_LABEL=run3 LABEL_SEED=3 FULL=1 EXTRAS=1 sbatch --dependency=afterany:${j2%%;*} run_run1_refresh.sh
# Check a submission first: DRY_RUN=1 <same variables> bash run_run1_refresh.sh
# After a run: python -m ace_harness.audit_run $C/run1 [$C/run2 ...] checks every cell from its sidecars.

set -euo pipefail

DRY_RUN="${DRY_RUN:-0}"
PYTHON="${PYTHON:-python}"
die() { echo "ERROR: $*" >&2; exit 1; }
abspath() { case "$1" in /*) echo "$1" ;; *) echo "$PWD/$1" ;; esac; }
show() { printf '+'; printf ' %q' "$@"; printf '\n'; }
run() {  # run the command; DRY_RUN=1 only prints it
    if [[ "$DRY_RUN" == "1" ]]; then show "$@"; return 0; fi
    "$@"
}
[[ "$DRY_RUN" == "0" || "$DRY_RUN" == "1" ]] || die "DRY_RUN must be 0 or 1"
if [[ "$DRY_RUN" == "1" ]]; then
    echo "DRY RUN: every check runs; commands are printed, nothing is started or written"
fi

ROOT_DIR="${ROOT_DIR:-/users/2/cai00317/trading-harness}"
REACT_DIR="${ROOT_DIR}/ReAct"
if [[ "$DRY_RUN" == "1" ]]; then
    show mkdir -p "$HOME/log"; show module load gcc/11.3.0; show module load miniforge
    cd "$ROOT_DIR"
    show source "${REACT_DIR}/venv/bin/activate"
else
    mkdir -p "$HOME/log"
    module load gcc/11.3.0
    module load miniforge
    cd "$ROOT_DIR"
    source "${REACT_DIR}/venv/bin/activate"
fi

export HF_HOME="$HOME/hf_cache"
export VLLM_USE_FLASHINFER_SAMPLER=0
unset ACE_TEMPERATURE

MODEL="Qwen/Qwen2.5-32B-Instruct-AWQ"
export REACT_MODEL="$MODEL"
export ACE_SOLVER_MODEL="$MODEL"
export ACE_DEBATER_MODEL="$MODEL"
export ACE_CONSOLIDATOR_MODEL="$MODEL"

INITIAL_CAPITAL=1000000
REBALANCE_DAYS=20
START_DATE="${START_DATE:-2024-01-01}"
END_DATE="${END_DATE:-2024-12-31}"
MAX_TOKENS=800
RISK_TUNER="${RISK_TUNER:-off}"
PREFIX_CACHING="${PREFIX_CACHING:-on}"   # on: vLLM's default (as campaign_2024 ran); off: deterministic serving
[[ "$PREFIX_CACHING" == "on" || "$PREFIX_CACHING" == "off" ]] || { echo "PREFIX_CACHING must be on or off" >&2; exit 1; }
REUSE_DEBATER="${REUSE_DEBATER:-0}"
FULL="${FULL:-0}"
EXTRAS="${EXTRAS:-0}"
RUN_LABEL="${RUN_LABEL:-run1}"
LABEL_SEED="${LABEL_SEED:-0}"
[[ "$LABEL_SEED" =~ ^[0-9]+$ ]] || { echo "LABEL_SEED must be a non-negative integer" >&2; exit 1; }
LOG_REQUESTS="${LOG_REQUESTS:-0}"
[[ "$LOG_REQUESTS" == "0" || "$LOG_REQUESTS" == "1" ]] || die "LOG_REQUESTS must be 0 or 1"
JOB_ID="${SLURM_JOB_ID:-local_$(date +%Y%m%d_%H%M%S)}"
OUT_ROOT="${OUT_ROOT:-${ROOT_DIR}/run1_refresh_${JOB_ID}}"
[[ "$OUT_ROOT" == "/" ]] || OUT_ROOT="${OUT_ROOT%/}"
OUT_ROOT="$(abspath "$OUT_ROOT")"             # absolute: ReAct scripts run from REACT_DIR
RUN_DIR="${OUT_ROOT}/${RUN_LABEL}"
if [[ -n "${BASE_TSV:-}" ]]; then
    [[ -f "$BASE_TSV" ]] || { echo "BASE_TSV not found: $BASE_TSV" >&2; exit 1; }
    BASE_TSV="$(cd "$(dirname "$BASE_TSV")" && pwd)/$(basename "$BASE_TSV")"
fi

case "$RISK_TUNER" in
    off) RT_FLAG="--no_adaptive_risk" ;;
    on)  RT_FLAG="" ;;
    *)   echo "RISK_TUNER must be off or on" >&2; exit 1 ;;
esac
export RISK_TUNER
# one price snapshot per OUT_ROOT: every cell and replicate reads identical data (ace_harness/price_cache.py)
export ACE_PRICE_CACHE="${OUT_ROOT}/price_cache"

SMALL=(tech18 mag7 balanced15 volatile25)
LARGE=(sp30 diversified40)
ALL_UNIVERSES=(tech18 mag7 balanced15 sp30 diversified40 volatile25)
ALL_SYSTEMS=(qwen react harness memory debater dual adap)

# ── Cell list: "universe:system" ─────────────────────────────────────────────
CELLS=()
add() { CELLS+=("$1:$2"); }
if [[ "$FULL" == "1" ]]; then
    for u in "${ALL_UNIVERSES[@]}"; do for s in "${ALL_SYSTEMS[@]}"; do add "$u" "$s"; done; done
else
    for u in "${LARGE[@]}"; do for s in "${ALL_SYSTEMS[@]}"; do add "$u" "$s"; done; done
    for u in "${SMALL[@]}"; do
        add "$u" adap
        if [[ "$RISK_TUNER" == "off" ]]; then add "$u" memory; add "$u" dual; fi
        if [[ "$REUSE_DEBATER" != "1" ]]; then add "$u" debater; fi
    done
fi
if [[ "$EXTRAS" == "1" ]]; then
    for u in "${ALL_UNIVERSES[@]}"; do add "$u" remo; add "$u" autogov; add "$u" debater_stop; done
fi
if [[ -n "${ONLY:-}" ]]; then
    read -ra CELLS <<< "$ONLY"
    for c in "${CELLS[@]}"; do
        [[ "$c" =~ ^(tech18|mag7|balanced15|sp30|diversified40|volatile25):(qwen|react|harness|memory|debater|dual|adap|remo|autogov|debater_stop|remo_cal|autogov_cal)$ ]] \
            || { echo "ONLY: bad cell '$c' (want universe:system)" >&2; exit 1; }
    done
fi
HAS_REACT=0
HAS_CAL=0
ACE_UNIVERSES=()
for c in "${CELLS[@]}"; do
    case "${c##*:}" in
        qwen|react|harness) HAS_REACT=1 ;;
        remo_cal|autogov_cal) HAS_CAL=1; ACE_UNIVERSES+=("${c%%:*}") ;;
        *) ACE_UNIVERSES+=("${c%%:*}") ;;
    esac
done

# ── vLLM port (needs the cell list: the ReAct scripts only talk to port 8000) ──
# The variable is never passed to vLLM itself, which reads VLLM_PORT as its internal base port.
VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_PORT_MODE=fixed
if [[ "$VLLM_PORT" == "auto" ]]; then
    VLLM_PORT_MODE=auto
    [[ -n "${SLURM_JOB_ID:-}" ]] || die "VLLM_PORT=auto needs SLURM_JOB_ID; set VLLM_PORT=<number> outside SLURM"
    VLLM_PORT="$("$PYTHON" -m ace_harness.vllm_port --job_id "$SLURM_JOB_ID")" || die "no free port for VLLM_PORT=auto"
fi
[[ "$VLLM_PORT" =~ ^[0-9]+$ ]] && (( VLLM_PORT >= 1024 && VLLM_PORT <= 65535 )) || die "VLLM_PORT must be auto or 1024-65535"
if [[ "$VLLM_PORT" != "8000" ]] && (( HAS_REACT )); then
    die "ReAct scripts use port 8000 (ReAct/yesharnessgpt.py:48, noharness.py:47, qwen_port.py:48): cells" \
        "qwen/react/harness need VLLM_PORT=8000 (the default), not ${VLLM_PORT}"
fi
export ACE_LLM_BASE_URL="http://127.0.0.1:${VLLM_PORT}/v1"
echo "vLLM port: ${VLLM_PORT} (${VLLM_PORT_MODE})"

# ── Calibrated-critic cells: every check before anything is written ─────────
CRITIC_TAU_SHA256=""
if (( HAS_CAL )); then
    [[ -n "${CRITIC_TAU_FILE:-}" ]] || die "remo_cal/autogov_cal cells need CRITIC_TAU_FILE=<absolute path of tau.json>," \
        "written by the calibration job (JOB=critic_cal ... sbatch run_stage1.sh, OUT_ROOT/critic_cal/tau.json)"
    [[ "$CRITIC_TAU_FILE" == /* ]] || die "CRITIC_TAU_FILE must be an absolute path, got '${CRITIC_TAU_FILE}'"
    [[ "$PREFIX_CACHING" == "off" ]] || die "remo_cal/autogov_cal need PREFIX_CACHING=off (tau was calibrated" \
        "with deterministic serving), got PREFIX_CACHING=${PREFIX_CACHING}"
    [[ "$RISK_TUNER" == "off" ]] || die "remo_cal/autogov_cal need RISK_TUNER=off (the critic describes the" \
        "fixed default harness), got RISK_TUNER=${RISK_TUNER}"
    if [[ -f "$CRITIC_TAU_FILE" ]]; then
        "$PYTHON" -m ace_harness.critic_cal check-tau "$CRITIC_TAU_FILE" --max_rounds 3 \
            || die "CRITIC_TAU_FILE ${CRITIC_TAU_FILE} is not a usable tau.json (reason above)"
        CRITIC_TAU_SHA256="$(sha256sum "$CRITIC_TAU_FILE" | cut -d' ' -f1)"
        echo "tau file: ${CRITIC_TAU_FILE} (sha256 ${CRITIC_TAU_SHA256})"
    elif [[ "$DRY_RUN" == "1" ]]; then
        echo "WARNING: CRITIC_TAU_FILE ${CRITIC_TAU_FILE} does not exist yet (is the calibration job still" \
             "running?); a real run stops here. It will run:"
        show "$PYTHON" -m ace_harness.critic_cal check-tau "$CRITIC_TAU_FILE" --max_rounds 3
    else
        die "CRITIC_TAU_FILE ${CRITIC_TAU_FILE} does not exist; the calibration job writes it" \
            "(JOB=critic_cal ... sbatch run_stage1.sh); submit the arms with --dependency=afterok:<its job id>"
    fi
    GIT_STATUS="$(git status --porcelain --untracked-files=no --ignore-submodules=all)" \
        || die "git status failed in ${ROOT_DIR}"
    [[ -z "$GIT_STATUS" ]] || die "remo_cal/autogov_cal need a clean tree in ${ROOT_DIR} (tau is valid only" \
        "for committed code): commit or stash these changes, or submit from a clean worktree" \
        "(git status --porcelain --untracked-files=no):"$'\n'"${GIT_STATUS}"
    if [[ -f "${RUN_DIR}/CRITIC_TAU" && -n "$CRITIC_TAU_SHA256" ]]; then
        PREV_TAU_SHA="$(cut -d' ' -f1 "${RUN_DIR}/CRITIC_TAU")"
        [[ "$PREV_TAU_SHA" == "$CRITIC_TAU_SHA256" ]] || die "${RUN_DIR} was started with the tau file of" \
            "sha256 ${PREV_TAU_SHA} (${RUN_DIR}/CRITIC_TAU), not ${CRITIC_TAU_SHA256}; resume with that tau.json" \
            "or use a new OUT_ROOT/RUN_LABEL"
    fi
    # a missing ace__*.pkl would be downloaded again: different data from the campaign's snapshot
    if ! "$PYTHON" - "$ACE_PRICE_CACHE" "$START_DATE" "$END_DATE" "$LABEL_SEED" "${ACE_UNIVERSES[@]}" <<'PYEOF'
import datetime, os, sys
from ace_harness.universes import ordered
cache, start, end, seed = sys.argv[1:5]
lo = (datetime.date.fromisoformat(start) - datetime.timedelta(days=365)).isoformat()  # market.py prefetch
hi = (datetime.date.fromisoformat(end) + datetime.timedelta(days=1)).isoformat()
names = sorted({f"ace__{t}__{lo}__{hi}.pkl" for u in sys.argv[5:] for t in ordered(u, int(seed))})
missing = [n for n in names if not os.path.isfile(os.path.join(cache, n))]
if missing:
    print(f"ERROR: {len(missing)} of {len(names)} price files are missing from {cache}: {' '.join(missing)}",
          file=sys.stderr)
    sys.exit(1)
print(f"price snapshot: all {len(names)} ace files present in {cache}")
PYEOF
    then
        die "the price snapshot is incomplete (above); copy the campaign's first: mkdir -p ${OUT_ROOT} &&" \
            "cp -rn <campaign>/price_cache ${OUT_ROOT}/"
    fi
fi
export CRITIC_TAU_SHA256

# ── Consistency with an earlier start of this RUN_DIR (read only) ────────────
if [[ -f "${RUN_DIR}/RISK_TUNER" && "$(cat "${RUN_DIR}/RISK_TUNER")" != "$RISK_TUNER" ]]; then
    echo "ERROR: ${RUN_DIR} was started with RISK_TUNER=$(cat "${RUN_DIR}/RISK_TUNER"); resume with the same" \
         "setting or use a new OUT_ROOT/RUN_LABEL" >&2
    exit 1
fi
COMMIT="$(git rev-parse HEAD)"
RUN_CONFIG="start=${START_DATE} end=${END_DATE} model=${MODEL} max_tokens=${MAX_TOKENS} capital=${INITIAL_CAPITAL} rebalance_days=${REBALANCE_DAYS} commit=${COMMIT}"
[[ "$LABEL_SEED" != "0" ]] && RUN_CONFIG+=" label_seed=${LABEL_SEED}"  # seed 0 keeps earlier RUN_CONFIGs valid
[[ "$PREFIX_CACHING" == "off" ]] && RUN_CONFIG+=" prefix_caching=off"  # "on" keeps earlier RUN_CONFIGs valid
if [[ -f "${RUN_DIR}/RUN_CONFIG" && "$(cat "${RUN_DIR}/RUN_CONFIG")" != "$RUN_CONFIG" ]]; then
    echo "ERROR: ${RUN_DIR} was started with '$(cat "${RUN_DIR}/RUN_CONFIG")', not '${RUN_CONFIG}';" \
         "use a new OUT_ROOT/RUN_LABEL" >&2
    exit 1
fi
DIRTY=0
if [[ -n "$(git status --porcelain --untracked-files=no --ignore-submodules=all)" ]]; then  # nested repos are not run code
    echo "WARNING: working tree has uncommitted changes; manifests will record git_dirty=true" \
         "(diff saved to ${RUN_DIR}/git_diff_${JOB_ID}.patch)"
    DIRTY=1
fi
get_tickers() { "$PYTHON" -m ace_harness.universes "$1" --seed "$LABEL_SEED"; }

# PREFIX_CACHING=off: the flag the Stage 1 pilot verified (stage1_2024/determinism: bit-identical reruns);
# the job stops if the installed vLLM does not list it, before anything is written to RUN_DIR.
CACHE_ARGS=()
if [[ "$PREFIX_CACHING" == "off" ]]; then
    if [[ "$DRY_RUN" == "1" ]] && ! command -v vllm >/dev/null 2>&1; then
        CACHE_ARGS=(--no-enable-prefix-caching)
        echo "vllm is not on PATH (dry run): the job reads the flag from 'vllm serve --help';" \
             "printing --no-enable-prefix-caching as a stand-in"
    else
        VLLM_HELP="$( { vllm serve --help=all 2>&1 || true; vllm serve --help 2>&1 || true; } )"
        if grep -qE -- '(^|[^-[:alnum:]])--no-enable-prefix-caching([^-[:alnum:]]|$)' <<< "$VLLM_HELP"; then
            CACHE_ARGS=(--no-enable-prefix-caching)
            echo "Prefix caching: off (--no-enable-prefix-caching)"
        else
            echo "ERROR: PREFIX_CACHING=off, but 'vllm serve --help' does not list --no-enable-prefix-caching" >&2
            exit 1
        fi
    fi
fi

# ── Writes (after every check) ───────────────────────────────────────────────
if [[ "$DRY_RUN" == "0" ]]; then
    mkdir -p "$RUN_DIR"
    echo "$RISK_TUNER" > "${RUN_DIR}/RISK_TUNER"
    echo "$RUN_CONFIG" > "${RUN_DIR}/RUN_CONFIG"
    if (( HAS_CAL )) && [[ ! -f "${RUN_DIR}/CRITIC_TAU" ]]; then
        echo "${CRITIC_TAU_SHA256} ${CRITIC_TAU_FILE}" > "${RUN_DIR}/CRITIC_TAU"   # compared by sha only
    fi
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) job=${JOB_ID} commit=${COMMIT} risk_tuner=${RISK_TUNER}" \
        | tee -a "${RUN_DIR}/COMMIT"
    if [[ "$DIRTY" == "1" ]]; then
        git diff HEAD --ignore-submodules=all > "${RUN_DIR}/git_diff_${JOB_ID}.patch"
    fi
    {   # software and weights this job ran with
        echo "job=${JOB_ID} host=$(hostname) commit=${COMMIT}"
        nvidia-smi -L 2>/dev/null || true
        echo "model_snapshot=$(cat "${HF_HOME}/hub/models--${MODEL//\//--}/refs/main" 2>/dev/null || echo unknown)"
        pip freeze 2>/dev/null | grep -iE '^(vllm|torch|transformers|openai|yfinance|pandas|numpy)==' || true
    } > "${RUN_DIR}/ENV_${JOB_ID}.txt"
    for u in "${ALL_UNIVERSES[@]}"; do echo "${u}: $(get_tickers "$u")"; done > "${RUN_DIR}/ASSET_ORDER"
else
    [[ -d "$RUN_DIR" ]] || echo "would create ${RUN_DIR}"
    echo "would write ${RUN_DIR}/RISK_TUNER (${RISK_TUNER}) and ${RUN_DIR}/RUN_CONFIG (${RUN_CONFIG})" \
         "$([[ -f "${RUN_DIR}/RUN_CONFIG" ]] && echo "- equal to the existing one")"
    if (( HAS_CAL )); then
        if [[ -f "${RUN_DIR}/CRITIC_TAU" ]]; then
            echo "keeps ${RUN_DIR}/CRITIC_TAU ($(cat "${RUN_DIR}/CRITIC_TAU"))"
        else
            echo "would write ${RUN_DIR}/CRITIC_TAU (${CRITIC_TAU_SHA256:-<sha256 of the tau file>} ${CRITIC_TAU_FILE})"
        fi
    fi
    echo "would append to ${RUN_DIR}/COMMIT (job=${JOB_ID} commit=${COMMIT} risk_tuner=${RISK_TUNER})"
    if [[ "$DIRTY" == "1" ]]; then echo "would write ${RUN_DIR}/git_diff_${JOB_ID}.patch"; fi
    echo "would write ${RUN_DIR}/ENV_${JOB_ID}.txt and ${RUN_DIR}/ASSET_ORDER"
fi

cell_done() {  # 0 = done, 1 = (re)run it, 2 = inconsistent cell: abort
              # done = results exist; ace cells also need a complete manifest with the requested RiskTuner
              # (and, for *_cal cells, the tau file of this job)
    local dir="$1" sys="$2"
    case "$sys" in
        qwen|react|harness) [[ -f "${dir}/PROVENANCE" ]] && compgen -G "${dir}/*_results_raw.json" >/dev/null 2>&1 ;;
        *) "$PYTHON" - "$dir" "$sys" <<'PYEOF'
import glob, json, os, sys
from ace_harness.accounting import sidecar_paths
cell, system = sys.argv[1], sys.argv[2]
files = glob.glob(cell + "/*_results.json")
if not files:
    sys.exit(1)
if len(files) > 1:
    print(f"ERROR: {cell} holds {len(files)} results files; remove the stale one", file=sys.stderr)
    sys.exit(2)
manifest = json.load(open(sidecar_paths(files[0])["manifest"]))
want_rt = os.environ["RISK_TUNER"] == "on" and system in ("memory", "dual", "adap", "remo", "autogov",
                                                          "remo_cal", "autogov_cal")
if manifest.get("status") == "complete" and manifest.get("risk_tuner") != want_rt:
    print(f"ERROR: {cell} was run with risk_tuner={manifest.get('risk_tuner')}; use a new OUT_ROOT", file=sys.stderr)
    sys.exit(2)
if system.endswith("_cal") and manifest.get("status") == "complete":
    got = (manifest.get("critic") or {}).get("tau_file_sha256")
    if got != os.environ.get("CRITIC_TAU_SHA256"):
        print(f"ERROR: {cell} was run with the tau file of sha256 {got}, not {os.environ.get('CRITIC_TAU_SHA256')}"
              f" (CRITIC_TAU_FILE); use the same tau.json or a new OUT_ROOT", file=sys.stderr)
        sys.exit(2)
sys.exit(0 if manifest.get("status") == "complete" else 1)
PYEOF
        ;;
    esac
}

run_cell() {
    local uni="$1" sys="$2"
    local dir="${RUN_DIR}/${uni}/${sys}"
    read -ra TICKERS <<< "$(get_tickers "$uni")"
    local rc=0
    cell_done "$dir" "$sys" || rc=$?
    if (( rc == 0 )); then echo "  [skip] ${uni}/${sys}"; return; fi
    if (( rc == 2 )); then exit 1; fi
    [[ "$DRY_RUN" == "1" ]] || mkdir -p "$dir"
    echo "  [run]  ${uni}/${sys}  (${#TICKERS[@]} tickers)"
    local common=(--tickers "${TICKERS[@]}" --start "$START_DATE" --end "$END_DATE")
    local ace=("$PYTHON" -m ace_harness.run_monthly "${common[@]}" --output_dir "$dir"
               --risk_harness_type conviction --initial_capital "$INITIAL_CAPITAL"
               --fallback_mode equal_weight --max_tokens "$MAX_TOKENS")
    if [[ "$LOG_REQUESTS" == "1" || "$sys" == *_cal ]]; then ace+=(--log_requests); fi
    local react=("${common[@]}" --initial-capital "$INITIAL_CAPITAL" --rebalance-days "$REBALANCE_DAYS"
                 --warmup-days 0 --output "${dir}/${sys}_results_raw.json")
    local react_script=""
    case "$sys" in
        qwen)    react_script=qwen_port.py ;;
        react)   react_script=noharness.py ;;
        harness) react_script=yesharnessgpt.py ;;
    esac
    case "$sys" in
        qwen|react|harness)
            if [[ "$DRY_RUN" == "1" ]]; then
                echo "would remove ${dir}/*.json, run from ${REACT_DIR} and write ${dir}/PROVENANCE:"
                show "$PYTHON" "$react_script" "${react[@]}"
            else
                rm -f "${dir}"/*.json
                (cd "$REACT_DIR" && "$PYTHON" "$react_script" "${react[@]}")
                echo "commit=${COMMIT} script=${react_script} model=${MODEL} date=$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
                    > "${dir}/PROVENANCE"
            fi ;;
        memory)  run "${ace[@]}" --systems memory_only $RT_FLAG ;;
        debater) run "${ace[@]}" --systems intra ;;
        dual)    run "${ace[@]}" --systems dual $RT_FLAG ;;
        adap)    run "${ace[@]}" --systems adap_v2 $RT_FLAG ;;
        remo)    run "${ace[@]}" --systems remo $RT_FLAG ;;
        autogov) run "${ace[@]}" --systems autogov $RT_FLAG ;;
        debater_stop) run "${ace[@]}" --systems debater_stop ;;
        remo_cal|autogov_cal) run "${ace[@]}" --systems "$sys" $RT_FLAG --critic_tau_file "$CRITIC_TAU_FILE" ;;
    esac
}

echo "=========================================="
echo "RUN 1 REFRESH  (${RUN_LABEL})"
echo "Model: ${MODEL}  temperature 0.0  |  RiskTuner: ${RISK_TUNER}  |  FULL=${FULL}  EXTRAS=${EXTRAS}  |  prefix caching: ${PREFIX_CACHING}"
echo "Period: ${START_DATE} -> ${END_DATE}  |  Output: ${RUN_DIR}  |  Prices: ${ACE_PRICE_CACHE}"
echo "Cells (${#CELLS[@]}): ${CELLS[*]}"
echo "Asset order: $([[ "$LABEL_SEED" == "0" ]] && echo canonical || echo "shuffled, LABEL_SEED=${LABEL_SEED}")" \
     "(${RUN_DIR}/ASSET_ORDER)"
echo "=========================================="

# ── vLLM (same server flags as the original runs) ────────────────────────────
# Serve the weights already in HF_HOME without contacting the Hugging Face Hub: its
# unauthenticated API rate-limits the cluster's shared IP (HTTP 429 killed three campaign
# jobs at startup), and offline mode also pins the snapshot every run uses (ENV_<job>.txt).
if [[ -d "${HF_HOME}/hub/models--${MODEL//\//--}/snapshots" ]]; then
    export HF_HUB_OFFLINE=1
    echo "Model: cached snapshot, HF_HUB_OFFLINE=1"
else
    echo "WARNING: ${MODEL} is not in ${HF_HOME}; vLLM will download it from the Hugging Face Hub"
fi
VLLM_LOG=""   # calibrated-critic jobs keep vLLM's output to check its prefix-caching setting
if (( HAS_CAL )); then VLLM_LOG="${RUN_DIR}/vllm_${JOB_ID}.log"; fi
vllm_cmd() {  # the server command line for the current VLLM_PORT
    VLLM_CMD=(env -u VLLM_PORT vllm serve "$MODEL" --host 127.0.0.1 --port "$VLLM_PORT" --tensor-parallel-size 1
              --max-model-len 32768 --gpu-memory-utilization 0.90 --enable-chunked-prefill
              --enable-auto-tool-choice --tool-call-parser hermes ${CACHE_ARGS[@]+"${CACHE_ARGS[@]}"})
}

if [[ "$DRY_RUN" == "1" ]]; then
    vllm_cmd
    echo "── vLLM server${VLLM_LOG:+ (output to ${VLLM_LOG}; it must report enable_prefix_caching=False)}:"
    show "${VLLM_CMD[@]}"
    echo "── cells:"
    for cell in "${CELLS[@]}"; do
        run_cell "${cell%%:*}" "${cell##*:}"
    done
    echo "would write ${RUN_DIR}/price_cache.sha256, then print the table:"
    TABLE_ARGS=(--root "$RUN_DIR" --title "$(echo "$RUN_LABEL" | sed -E 's/^run/RUN /')" --out "${RUN_DIR}/table.tsv"
                --expect "$(for c in "${CELLS[@]}"; do printf '%s ' "$c"; done)")
    if [[ -n "${BASE_TSV:-}" ]]; then TABLE_ARGS+=(--base "$BASE_TSV"); fi
    show "$PYTHON" -m ace_harness.make_table "${TABLE_ARGS[@]}"
    echo "DRY RUN complete: nothing was started or written"
    exit 0
fi

# A chained job can also land on a GPU or port the previous job is still releasing:
# wait for both, and retry a failed start before giving up.
PORT_RERESOLVED=0
wait_for_port() {
    local i old
    for i in $(seq 1 40); do
        curl -fsS "http://127.0.0.1:${VLLM_PORT}/v1/models" >/dev/null 2>&1 || return 0
        if [[ "$VLLM_PORT_MODE" == "auto" && "$PORT_RERESOLVED" == "0" ]]; then
            # another job on this node holds the derived port: take the next free one, once
            PORT_RERESOLVED=1
            old="$VLLM_PORT"
            VLLM_PORT="$("$PYTHON" -m ace_harness.vllm_port --job_id "$SLURM_JOB_ID" --skip "$old")" \
                || die "port ${old} is taken and VLLM_PORT=auto found no other free port"
            [[ "$VLLM_PORT" =~ ^[0-9]+$ ]] || die "ace_harness.vllm_port printed '${VLLM_PORT}', not a port"
            export ACE_LLM_BASE_URL="http://127.0.0.1:${VLLM_PORT}/v1"
            echo "port ${old} already answers (another job's server on this node?); VLLM_PORT=auto now ${VLLM_PORT}"
            continue
        fi
        echo "port ${VLLM_PORT} still answers (a previous server shutting down?); waiting"
        sleep 15
    done
    echo "ERROR: a server is already listening on port ${VLLM_PORT}; refusing to run on a server this job" \
         "does not own" >&2
    exit 1
}
wait_for_free_gpu() {
    local gpu="${CUDA_VISIBLE_DEVICES:-0}" used i
    gpu="${gpu%%,*}"
    for i in $(seq 1 40); do
        used="$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' || true)"
        [[ "$used" =~ ^[0-9]+$ ]] || return 0  # no reading: let vLLM decide
        (( used < 2048 )) && return 0
        echo "GPU ${gpu}: ${used} MiB still in use; waiting"
        sleep 15
    done
}
start_vllm() {  # 0 = serving; 1 = died or timed out
    vllm_cmd
    if [[ -n "$VLLM_LOG" ]]; then
        "${VLLM_CMD[@]}" >> "$VLLM_LOG" 2>&1 &
    else
        "${VLLM_CMD[@]}" &
    fi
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
if [[ -n "$VLLM_LOG" ]]; then : > "$VLLM_LOG"; echo "vLLM output: ${VLLM_LOG}"; fi
for attempt in 1 2 3; do
    wait_for_port
    wait_for_free_gpu
    start_vllm && break
    echo "vLLM failed to start (attempt ${attempt}/3)"
    if [[ -n "$VLLM_LOG" ]]; then tail -n 30 "$VLLM_LOG" || true; fi
    (( attempt == 3 )) && { echo "ERROR: vLLM failed to start 3 times"; exit 1; }
    sleep 60
done
kill -0 "$VLLM_PID" 2>/dev/null || { echo "ERROR: port ${VLLM_PORT} answered but this job's vLLM is not running"; exit 1; }
SERVED=$(curl -fsS "http://127.0.0.1:${VLLM_PORT}/v1/models" | python3 -c "import sys,json; print(json.load(sys.stdin)['data'][0]['id'])")
[[ "$SERVED" == "$MODEL" ]] || { echo "ERROR: serving ${SERVED}, expected ${MODEL}"; exit 1; }
if [[ -n "$VLLM_LOG" ]]; then
    WANT_CACHING=True; [[ "$PREFIX_CACHING" == "off" ]] && WANT_CACHING=False
    GOT_CACHING="$(grep -o 'enable_prefix_caching=[A-Za-z]*' "$VLLM_LOG" | tail -1 | cut -d= -f2 || true)"
    [[ "$GOT_CACHING" == "$WANT_CACHING" ]] || die "asked for prefix caching ${PREFIX_CACHING}, but ${VLLM_LOG}" \
        "reports enable_prefix_caching=${GOT_CACHING:-<not found>}"
    echo "vLLM reports enable_prefix_caching=${GOT_CACHING}"
fi
echo "vLLM online: ${SERVED} (port ${VLLM_PORT})"

for cell in "${CELLS[@]}"; do
    run_cell "${cell%%:*}" "${cell##*:}"
done
if compgen -G "${ACE_PRICE_CACHE}/*.pkl" >/dev/null; then  # the snapshot this run read; audit_run compares runs
    (cd "$ACE_PRICE_CACHE" && sha256sum -- *.pkl) > "${RUN_DIR}/price_cache.sha256"
fi

# ── Table ────────────────────────────────────────────────────────────────────
TITLE="$(echo "$RUN_LABEL" | sed -E 's/^run/RUN /')"
EXPECT="$(for c in "${CELLS[@]}"; do printf '%s ' "$c"; done)"
TABLE_ARGS=(--root "$RUN_DIR" --title "$TITLE" --out "${RUN_DIR}/table.tsv" --expect "$EXPECT")
[[ -n "${BASE_TSV:-}" ]] && TABLE_ARGS+=(--base "$BASE_TSV")
echo ""
echo "=========================================="
echo "TABLE (tab-separated; also written to ${RUN_DIR}/table.tsv)"
echo "=========================================="
"$PYTHON" -m ace_harness.make_table "${TABLE_ARGS[@]}"
