#!/usr/bin/env bash
# Step 0: every CPU-only check on an existing campaign, then the combined report.
#
#   bash research/step0/run_step0.sh CAMPAIGN_DIR [OUT_DIR] [STAGE1_DIR]
#
#   CAMPAIGN_DIR  e.g. $PWD/campaign_2024 (runK/, price_cache/)
#   OUT_DIR       default CAMPAIGN_DIR/../step0_report
#   STAGE1_DIR    optional Stage 1 output dir; divergence.py summarises its determinism/*/ pilots
#
# Environment:
#   PYTHON=python3        interpreter (e.g. ReAct/venv/bin/python on the cluster)
#   SACCT=FILE            sacct output for protocol_cost.py (default: CAMPAIGN_DIR/sacct.txt if present)
#   LOG_DIR=DIR           SLURM/vLLM logs for divergence.py (default: <repo>/log if present)
#   STRICT_GATES=1        refuse to run unless research/step0/gates.md is committed and unchanged
#
# Runs every Step 0 module that exists (0.1 to 0.8 and power), each as
#   $PYTHON -m research.step0.<module> --campaign CAMPAIGN_DIR --out OUT_DIR [options]
# regime_evidence runs three times (all runs; --exclude_runs run1; --info_lag 1); the second and
# third write their outputs with the suffixes _excl_run1 and _lag1. A module that fails does not
# stop the others: its output goes to OUT_DIR/errors/<module>.log. Every module's output is also in
# OUT_DIR/logs/<module>.log. CPU only; no GPU, no network. Works from any directory.

set -u

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
    exit $(( $# < 1 ))
fi

PY="${PYTHON:-python3}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
[[ -d "$1" ]] || { echo "campaign directory not found: $1" >&2; exit 1; }
CAMPAIGN="$(cd "$1" && pwd)"
OUT="${2:-${CAMPAIGN}/../step0_report}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
STAGE1="${3:-}"
if [[ -n "$STAGE1" ]]; then
    [[ -d "$STAGE1" ]] || { echo "Stage 1 directory not found: $STAGE1" >&2; exit 1; }
    STAGE1="$(cd "$STAGE1" && pwd)"
fi
SACCT="${SACCT:-}"
[[ -z "$SACCT" && -f "${CAMPAIGN}/sacct.txt" ]] && SACCT="${CAMPAIGN}/sacct.txt"
LOG_DIR="${LOG_DIR:-}"
[[ -z "$LOG_DIR" && -d "${REPO}/log" ]] && LOG_DIR="${REPO}/log"

cd "$REPO" || exit 1
mkdir -p "$OUT/errors" "$OUT/logs"

GATES="research/step0/gates.md"
if ! git ls-files --error-unmatch "$GATES" >/dev/null 2>&1; then
    GATE_STATE="NOT COMMITTED"
elif ! git diff --quiet HEAD -- "$GATES" 2>/dev/null; then
    GATE_STATE="MODIFIED since its commit"
else
    GATE_STATE="committed ($(git log -1 --format='%h %cI' -- "$GATES"))"
fi
echo "Step 0 on ${CAMPAIGN}"
echo "  output:   ${OUT}"
echo "  python:   $(command -v "$PY") ($("$PY" -c 'import sys; print(sys.version.split()[0])'))"
echo "  gates.md: ${GATE_STATE}"
if [[ "$GATE_STATE" != committed* ]]; then
    echo "  WARNING: gates.md must be committed before any Step 0 output exists; this run will not count" \
         "as pre-registered."
    if [[ "${STRICT_GATES:-0}" == "1" ]]; then
        echo "  STRICT_GATES=1: stopping." >&2
        exit 1
    fi
fi
echo "  expected runtime: a few minutes on the 2024 campaign (CPU only), about a minute on the fixture"

T_START=$(date +%s)
N_OK=0
N_FAIL=0
N_SKIP=0

has_module() { [[ -f "research/step0/$1.py" ]]; }
supports() { "$PY" -m "research.step0.$1" --help 2>/dev/null | grep -q -- "$2"; }

# run_one NAME MODULE OUTDIR [extra args...]: run a module, log it, record failure
run_one() {
    local name="$1" module="$2" dest="$3"
    shift 3
    local log="$OUT/logs/${name}.log" t0 t1 rc
    t0=$(date +%s)
    "$PY" -m "research.step0.${module}" --campaign "$CAMPAIGN" --out "$dest" "$@" >"$log" 2>&1
    rc=$?
    t1=$(date +%s)
    if (( rc == 0 )); then
        rm -f "$OUT/errors/${name}.log"
        N_OK=$((N_OK + 1))
        printf '  [ok]   %-28s %4ds  %s\n' "$name" $((t1 - t0)) "$(tail -n 1 "$log" | cut -c1-110)"
    else
        { echo "exit code $rc: $PY -m research.step0.${module} --campaign $CAMPAIGN --out $dest $*"; cat "$log"; } \
            > "$OUT/errors/${name}.log"
        N_FAIL=$((N_FAIL + 1))
        printf '  [FAIL] %-28s %4ds  see errors/%s.log\n' "$name" $((t1 - t0)) "$name"
    fi
    return $rc
}

# run_module MODULE [extra args...]
run_module() {
    local module="$1"
    shift
    if ! has_module "$module"; then
        printf '  [skip] %-28s (research/step0/%s.py not present)\n' "$module" "$module"
        N_SKIP=$((N_SKIP + 1))
        return 0
    fi
    run_one "$module" "$module" "$OUT" "$@"
}

# run_variant SUFFIX FLAG...: regime_evidence into a staging dir, outputs renamed with _SUFFIX
run_variant() {
    local suffix="$1"
    shift
    local name="regime_evidence_${suffix}" stage="$OUT/.stage_${suffix}" flag
    has_module regime_evidence || return 0
    for flag in "$@"; do
        if [[ "$flag" == --* ]] && ! supports regime_evidence "$flag"; then
            echo "regime_evidence does not accept $flag; variant ${suffix} not run" > "$OUT/errors/${name}.log"
            N_FAIL=$((N_FAIL + 1))
            printf '  [FAIL] %-28s (no %s option)\n' "$name" "$flag"
            return 0
        fi
    done
    rm -rf "$stage"
    mkdir -p "$stage"
    if run_one "$name" regime_evidence "$stage" ${REGIME_OPTS[@]+"${REGIME_OPTS[@]}"} "$@"; then
        local f base stem ext
        for f in "$stage"/*; do
            [[ -f "$f" ]] || continue
            base="$(basename "$f")"
            stem="${base%.*}"
            ext="${base##*.}"
            [[ "$stem" == *"${suffix}"* ]] || stem="${stem}_${suffix}"
            if [[ "$ext" == "json" ]]; then  # keep the check id equal to the file name
                "$PY" - "$f" "$stem" <<'PYEOF'
import json, sys
path, stem = sys.argv[1], sys.argv[2]
with open(path) as fh:
    data = json.load(fh)
if isinstance(data, dict) and data.get("check") not in (None, stem):
    data.setdefault("variant_of", data["check"])
    data["check"] = stem
    with open(path, "w") as fh:
        json.dump(data, fh, indent=1)
PYEOF
            fi
            mv -f "$f" "$OUT/${stem}.${ext}"
        done
    fi
    rm -rf "$stage"
}

DIV_OPTS=()
[[ -n "$STAGE1" ]] && DIV_OPTS+=(--stage1 "$STAGE1")
[[ -n "$LOG_DIR" ]] && DIV_OPTS+=(--logs "$LOG_DIR")
PC_OPTS=()
[[ -n "$SACCT" ]] && PC_OPTS+=(--sacct "$SACCT")
REGIME_OPTS=()
if has_module regime_evidence; then
    supports regime_evidence --boot && REGIME_OPTS+=(--boot 1999)
    supports regime_evidence --perm && REGIME_OPTS+=(--perm 2000)
fi

echo "Running checks:"
run_module integrity
run_module fallback_audit
run_module divergence ${DIV_OPTS[@]+"${DIV_OPTS[@]}"}
run_module ladder
run_module memory_mechanism
run_module lesson_backtest
run_module regime_evidence ${REGIME_OPTS[@]+"${REGIME_OPTS[@]}"}
run_variant excl_run1 --exclude_runs run1
run_variant lag1 --info_lag 1
run_module same_state_noise
run_module protocol_cost ${PC_OPTS[@]+"${PC_OPTS[@]}"}
run_module power

"$PY" -m research.step0.report "$OUT" --campaign "$CAMPAIGN" >"$OUT/logs/report.log" 2>&1 \
    || { echo "report.py failed: see $OUT/logs/report.log" >&2; cat "$OUT/logs/report.log" >&2; exit 1; }
T_END=$(date +%s)
echo "Done in $((T_END - T_START))s: ${N_OK} ok, ${N_FAIL} failed, ${N_SKIP} not present."
echo "$OUT/REPORT.md"
