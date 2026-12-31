#!/usr/bin/env bash
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --mem=64gb
#SBATCH --output=log/stage1_%j.out
#SBATCH --error=log/stage1_%j.out
#SBATCH --job-name=ACE_STAGE1
#SBATCH --gres=gpu:a40:1
#SBATCH --partition=interactive-gpu

# Stage 1 GPU jobs on 2024 (research/docs/plan_full.md, section 3, Stage 1). Exploratory diagnostics.
# Temperature stays 0.0. Model, decoding, prompts and vLLM flags are the campaign's
# (run_run1_refresh.sh); the only server option is PREFIX_CACHING below.
#
# Jobs (JOB, space-separated; they always run in this order, whatever order JOB lists them in):
#   determinism  Prefix-caching pilot on mag7, run1 ticker order, 2024-01-01..2024-06-30, every LLM request
#                logged. One server with prefix caching ON runs A1 (HARNESS+DEBATER, --systems intra),
#                then B1 (HARNESS+MEMORY, --systems memory_only), then A2 (A1 again). A fresh server with
#                caching OFF runs A3, B3, A4. Then research.stage1.determinism_compare on (A1,A2), (A3,A4),
#                (A1,A3) and (B1,B3), plus gate stage1_pilot (research/step0/gates.md: A3 vs A4 must be
#                bit-identical; the other pairs are information only) -> OUT_ROOT/determinism/report.md and
#                report_summary.json. The pilot does not choose the caching setting (gate 0.3 does); it is the
#                precondition for any job served with caching off. This job runs its own two servers whatever
#                PREFIX_CACHING says. If a server's group of three cells is unfinished, the whole group is moved
#                aside (<cell>.stale.<time>) and run again, so the three cells always share one server.
#   memlog       HARNESS+MEMORY rerun with memory logging and request hashes (--systems memory_only
#                --log_requests) for every run and universe -> OUT_ROOT/runK/<universe>/memlog; then
#                research.stage1.compare_memlog against CAMPAIGN/runK/<universe>/memory
#                -> OUT_ROOT/memlog_compare.md.
#   base         BASE (--systems baseline --log_requests) -> OUT_ROOT/runK/<universe>/base; then
#                research.stage1.summarize_base, next to the campaign's HARNESS row, with gate stage1_base
#                -> OUT_ROOT/base_summary.md (numbers and the registered rule's outcome only).
#   shadows      none / real / placebo memory shadows at every logged memlog state (research.stage1.shadows;
#                stops at once unless every requested memlog cell has finished) -> OUT_ROOT/shadows/;
#                research.stage1.analyze_shadows -> OUT_ROOT/shadows/analysis.md (exploratory).
#   study2       Reflector outcome-bias factorial (registered: the annotated tag study2-prereg exists, HEAD
#                contains it, research/study2/PREREG.md equals the tagged text and is unchanged): the prompt
#                dry run (before any server starts; its prompt set must be the registered one), the run, the
#                analysis -> OUT_ROOT/study2/ (analysis.md).
#   critic_cal   tau calibration of the rubric critic of AUTOGOV-cal / REMO-cal (research.stage1.calibrate_critic;
#                registered: the annotated tag autogov-cal-prereg exists, HEAD contains it,
#                research/docs/autogov_cal_prereg.md is in the tagged commit, unchanged, its template_sha256
#                line is this code's, and critic_cal.REGISTERED_CODE_PATHS are unchanged since the tag; the scope
#                is the registered set: LABEL_SEEDS "0 2 3" and all six UNIVERSES). Rescores the logged 2024
#                round-1 proposals of CAMPAIGN's debater, debater_stop and adap cells (adap only where the critic
#                saw no memory) once each, no outcomes read -> OUT_ROOT/critic_cal/ (tau.json, calibration.md).
#                Runs alone (JOB=critic_cal) and only with PREFIX_CACHING=off (so a passed stage1_pilot,
#                PILOT_SUMMARY). CAL_LIMIT=K stops after K critic calls (exit 4; resubmit to resume); with
#                CAL_LIMIT set a registration problem is only a WARNING, and the tau it writes is unusable
#                (load_tau refuses it). Exit 3: parse rate < 0.90 (status failed, no tau).
#
# Options (environment variables; sbatch exports the submitting shell's environment):
#   JOB="determinism"   any of: determinism memlog base shadows study2 critic_cal (critic_cal only alone).
#   CAMPAIGN=dir        default ${ROOT_DIR}/campaign_2024. Only read, never written.
#   OUT_ROOT=dir        default ${ROOT_DIR}/stage1_2024. Submit again with the same variables to resume:
#                       finished cells and shadow rows are skipped.
#   PREFIX_CACHING=on   on (default): the campaign's server setting (vLLM's default). off: adds vLLM's flag
#                       that disables prefix caching, found in 'vllm serve --help' (for example
#                       --no-enable-prefix-caching); the job stops if the installed vLLM has none. Applies to
#                       memlog, base, shadows and study2, and is recorded per job: a job that resumes its own
#                       outputs with another setting is refused, other jobs may differ. With off, gate
#                       stage1_pilot must have passed (PILOT_SUMMARY, default
#                       OUT_ROOT/determinism/report_summary.json, says gate "pass"), or the job stops.
#   REQUIRE_CLEAN=1     1 (default): stop when tracked files have uncommitted changes. 0: run anyway; the
#                       diff is saved to OUT_ROOT/git_diff_<job>.patch and manifests record git_dirty=true.
#   UNIVERSES="..."     default all six: tech18 mag7 balanced15 sp30 diversified40 volatile25.
#   LABEL_SEEDS="0 2 3" ticker-order seeds (ace_harness/universes.py): 0 -> run1, N -> runN, as in
#                       campaign_2024 (run1 seed 0 canonical order, run2 seed 2, run3 seed 3).
#   MAX_TOKENS=800      Solver output budget (the campaign's). With another value memlog is not a rerun of
#                       the campaign cells, and compare_memlog lists the setting.
#   DRY_RUN=1           run every check, print every command and the vLLM command lines; start nothing and
#                       write nothing.
#   ALLOW_ENV_MISMATCH=0  1: let memlog run although the weights snapshot or vLLM version differs from the
#                       campaign's ENV files (always a warning for the other jobs).
#   ROOT_DIR=dir        the checkout to run from (default: the cluster path below). PYTHON=python is the
#                       interpreter used after the venv is activated. HF_HOME is always $HOME/hf_cache, as in
#                       run_run1_refresh.sh (STAGE1_HF_HOME overrides it for the tests only).
#   VLLM_PORT=8000      the vLLM port: 8000 (default), a number in 1024-65535, or auto. auto (needs SLURM_JOB_ID)
#                       takes python -m ace_harness.vllm_port --job_id $SLURM_JOB_ID: 8100 + job id % 800, or the
#                       next free port. VLLM_PORT=auto lets jobs on different GPUs run at once (two jobs on one node
#                       get different ports); if the chosen port answers before this job's server starts, it is
#                       re-resolved once, skipping that port.
#   CAL_LIMIT=K         critic_cal only: at most K critic calls in this job (a smoke test; see critic_cal above).
#
# Integrity:
#   * OUT_ROOT/RUN_CONFIG: its first line holds the commit, model, max_tokens, window and campaign path
#     shared by memlog, base, shadows and study2; then one line per job, prefix_caching.<job>=on|off.
#     OUT_ROOT/determinism/RUN_CONFIG holds the pilot's (prefix_caching=on_then_off). A job whose values
#     differ refuses to start: use a new OUT_ROOT. These files (and runK/RUN_CONFIG, runK/ASSET_ORDER)
#     are written only after every pre-flight check and the server's checks have passed, just before the
#     first cell or step runs, so a job that stopped early locks nothing. Never pull or edit this
#     checkout while a chain is running.
#   * Serving software: the weights snapshot (HF_HOME refs/main) and the vLLM version ('vllm --version')
#     are compared with model_snapshot= and vllm== in CAMPAIGN/runK/ENV_*.txt. A difference stops memlog
#     (a rerun of the campaign's cells) unless ALLOW_ENV_MISMATCH=1, and is a warning for the other jobs.
#     A vLLM older than 0.8 (V0 engine: prefix caching off by default) stops any job that asks for caching
#     on, before a server starts.
#   * Prices: CAMPAIGN/price_cache is copied once into OUT_ROOT/price_cache and checked against every
#     CAMPAIGN/runK/price_cache.sha256 present; every cell reads only that copy (ACE_PRICE_CACHE). A job
#     stops if a price file it needs is missing instead of downloading it. The pilot's shorter window is
#     cut from the same frames (determinism_compare derive-snapshot), never downloaded.
#   * Each run's ticker order is rebuilt with python -m ace_harness.universes and must equal
#     CAMPAIGN/runK/ASSET_ORDER byte for byte.
#   * vLLM's startup log (OUT_ROOT/vllm_<job>_<server>.log) must show the requested enable_prefix_caching
#     value; its prefix-cache counters are saved when each server stops (vllm_metrics_*.txt).
#
# Submit from the repo root (log/ must exist). Every job serves vLLM on VLLM_PORT (default 8000): with the
# default, chain the jobs with --dependency and never run two at once; with VLLM_PORT=auto, jobs on different
# GPUs may run at once. afterany keeps the chain going after a timeout; shadows checks
# for finished memlog cells itself:
#   C=$PWD/campaign_2024; O=$PWD/stage1_2024
#   j1=$(JOB=determinism CAMPAIGN=$C OUT_ROOT=$O sbatch --parsable run_stage1.sh)
#   j2=$(JOB=memlog CAMPAIGN=$C OUT_ROOT=$O sbatch --parsable --dependency=afterany:${j1%%;*} run_stage1.sh)
#   j3=$(JOB=base CAMPAIGN=$C OUT_ROOT=$O sbatch --parsable --dependency=afterany:${j2%%;*} run_stage1.sh)
#   j4=$(JOB=shadows CAMPAIGN=$C OUT_ROOT=$O sbatch --parsable --dependency=afterany:${j3%%;*} run_stage1.sh)
#   JOB=study2 CAMPAIGN=$C OUT_ROOT=$O sbatch --dependency=afterany:${j4%%;*} run_stage1.sh
# memlog reruns the campaign's cells, so it is served as the campaign was (PREFIX_CACHING=on). For base,
# shadows and study2 the setting comes from gate 0.3 in the Step 0 report ("every new run uses
# --no-enable-prefix-caching" only on its first branch); with PREFIX_CACHING=off they need a passed
# stage1_pilot (OUT_ROOT/determinism/report.md). Each job records its own setting, so memlog served on and
# shadows served off can share one OUT_ROOT.
# Check a chain before submitting it: DRY_RUN=1 JOB="determinism memlog base shadows study2" bash run_stage1.sh
#
# Rough cost, scaled from the plan's token estimates and 2024's throughput (about 6.5M tokens per 24 h job,
# conservative; maybe twice that). Measure with sacct and the token sidecars (Step 0.8):
#   determinism  6 short mag7 cells          ~0.6M tokens   ~1-3 h (two server starts included)
#   memlog       18 cells                    ~3-4M tokens   ~8-15 h
#   base         18 cells                    ~1.3M tokens   ~3-5 h
#   shadows      198 states x <= 3 Solvers   ~3.5-4M tokens ~8-15 h
#   study2       800 Reflector calls         ~3M tokens     ~6-12 h
# Submit each as its own job; a job that hits the time limit resumes when submitted again.
#
# Outputs (OUT_ROOT): RUN_CONFIG, COMMIT, ENV_<job>.txt, git_diff_<job>.patch (REQUIRE_CLEAN=0 only),
# price_cache/, runK/{ASSET_ORDER,RUN_CONFIG,COMMIT,price_cache.sha256}, runK/<universe>/{memlog,base}/,
# memlog_compare.{md,json}, base_summary.{md,json}, determinism/{A1,B1,A2,A3,B3,A4}/,
# determinism/report.{md,json}, determinism/report_summary.json, shadows/ (manifest.json records the
# serving setting), study2/, critic_cal/ (selection.json, rows/, manifest.json, tau.json, calibration.md),
# vllm_<job>_<server>.log, vllm_metrics_*.txt.
# The analysis steps (compare_memlog, summarize_base, determinism_compare, analyze_shadows,
# analyze_study2) are CPU only and can be rerun by hand from the repo root with the same arguments.

set -euo pipefail

DRY_RUN="${DRY_RUN:-0}"
ROOT_DIR="${ROOT_DIR:-/users/2/cai00317/trading-harness}"
REACT_DIR="${ROOT_DIR}/ReAct"
PYTHON="${PYTHON:-python}"

die() { echo "ERROR: $*" >&2; exit 1; }
[[ "$DRY_RUN" == "0" || "$DRY_RUN" == "1" ]] || die "DRY_RUN must be 0 or 1"
show() { printf '+'; printf ' %q' "$@"; printf '\n'; }
run() {  # print the command; run it unless DRY_RUN=1
    show "$@"
    [[ "$DRY_RUN" == "1" ]] && return 0
    "$@"
}
[[ "$DRY_RUN" == "1" ]] && echo "DRY RUN: every check runs; commands are printed, nothing is started or written"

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

export HF_HOME="${STAGE1_HF_HOME:-$HOME/hf_cache}"   # as run_run1_refresh.sh; STAGE1_HF_HOME is for the tests
export VLLM_USE_FLASHINFER_SAMPLER=0
unset ACE_TEMPERATURE
unset ACE_REQUEST_LOG   # every step writes its own request logs

MODEL="Qwen/Qwen2.5-32B-Instruct-AWQ"
VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_PORT_MODE=fixed
if [[ "$VLLM_PORT" == "auto" ]]; then
    VLLM_PORT_MODE=auto
    [[ -n "${SLURM_JOB_ID:-}" ]] || die "VLLM_PORT=auto needs SLURM_JOB_ID; set VLLM_PORT=<number> outside SLURM"
    VLLM_PORT="$("$PYTHON" -m ace_harness.vllm_port --job_id "$SLURM_JOB_ID")" || die "no free port for VLLM_PORT=auto"
    echo "VLLM_PORT=auto: job ${SLURM_JOB_ID} serves on port ${VLLM_PORT}"
fi
[[ "$VLLM_PORT" =~ ^[0-9]+$ ]] && (( VLLM_PORT >= 1024 && VLLM_PORT <= 65535 )) || die "VLLM_PORT must be auto or 1024-65535"
export -n VLLM_PORT   # only --port: vLLM reads an exported VLLM_PORT as its internal base port (VLLM_PORT=auto via sbatch)
PORT_RERESOLVED=0
export REACT_MODEL="$MODEL"
export ACE_LLM_BASE_URL="http://127.0.0.1:${VLLM_PORT}/v1"
export ACE_SOLVER_MODEL="$MODEL"
export ACE_DEBATER_MODEL="$MODEL"
export ACE_CONSOLIDATOR_MODEL="$MODEL"

INITIAL_CAPITAL=1000000
REBALANCE_DAYS=20
START_DATE="2024-01-01"
END_DATE="2024-12-31"
DET_END="2024-06-30"       # pilot window: Feb..Jun decisions
DET_UNIVERSE="mag7"
DET_SEED=0                 # run1 order
MAX_TOKENS="${MAX_TOKENS:-800}"
JOB="${JOB:-determinism}"
PREFIX_CACHING="${PREFIX_CACHING:-on}"
REQUIRE_CLEAN="${REQUIRE_CLEAN:-1}"
UNIVERSES="${UNIVERSES:-tech18 mag7 balanced15 sp30 diversified40 volatile25}"
LABEL_SEEDS="${LABEL_SEEDS:-0 2 3}"
ALLOW_ENV_MISMATCH="${ALLOW_ENV_MISMATCH:-0}"
JOB_ID="${SLURM_JOB_ID:-local_$(date +%Y%m%d_%H%M%S)}"

abspath() { case "$1" in /*) echo "$1" ;; *) echo "$PWD/$1" ;; esac; }
CAMPAIGN="$(abspath "${CAMPAIGN:-${ROOT_DIR}/campaign_2024}")"
OUT_ROOT="$(abspath "${OUT_ROOT:-${ROOT_DIR}/stage1_2024}")"
DET_DIR="${OUT_ROOT}/determinism"
PILOT_SUMMARY_SET=""
[[ -z "${PILOT_SUMMARY:-}" ]] || PILOT_SUMMARY_SET="$(abspath "$PILOT_SUMMARY")"

# ── Validate the variables ───────────────────────────────────────────────────
ALL_JOBS=(determinism memlog base shadows study2 critic_cal)
read -ra JOB_LIST <<< "$JOB"
(( ${#JOB_LIST[@]} > 0 )) || die "JOB is empty; choose from: ${ALL_JOBS[*]}"
for j in "${JOB_LIST[@]}"; do
    [[ " ${ALL_JOBS[*]} " == *" $j "* ]] || die "JOB: unknown job '$j' (choose from: ${ALL_JOBS[*]})"
done
has_job() { [[ " ${JOB_LIST[*]} " == *" $1 "* ]]; }
[[ "$PREFIX_CACHING" == "on" || "$PREFIX_CACHING" == "off" ]] || die "PREFIX_CACHING must be on or off"
if has_job critic_cal; then
    # one shared server has one caching setting (memlog wants it on), and tau must come from one job alone
    [[ "${#JOB_LIST[@]}" == "1" ]] || die "critic_cal runs alone (JOB=critic_cal), not with: ${JOB}"
    [[ "$PREFIX_CACHING" == "off" ]] || die "critic_cal: tau must be served deterministically (PREFIX_CACHING=off)"
    [[ -z "${CAL_LIMIT:-}" || "$CAL_LIMIT" =~ ^[0-9]+$ ]] || die "CAL_LIMIT must be a non-negative integer"
fi
[[ "$REQUIRE_CLEAN" == "0" || "$REQUIRE_CLEAN" == "1" ]] || die "REQUIRE_CLEAN must be 0 or 1"
[[ "$ALLOW_ENV_MISMATCH" == "0" || "$ALLOW_ENV_MISMATCH" == "1" ]] || die "ALLOW_ENV_MISMATCH must be 0 or 1"
if has_job memlog && [[ "$PREFIX_CACHING" == "off" ]]; then
    echo "WARNING: memlog with PREFIX_CACHING=off is not served as the campaign was; compare_memlog then tests" \
         "logging and the caching change together"
fi
[[ "$MAX_TOKENS" =~ ^[0-9]+$ ]] || die "MAX_TOKENS must be a positive integer"
[[ "$MAX_TOKENS" == "800" ]] || echo "WARNING: MAX_TOKENS=${MAX_TOKENS}, not the campaign's 800; memlog is then not" \
                                     "a rerun of the campaign cells"
read -ra UNIVERSE_LIST <<< "$UNIVERSES"
(( ${#UNIVERSE_LIST[@]} > 0 )) || die "UNIVERSES is empty"
read -ra SEED_LIST <<< "$LABEL_SEEDS"
(( ${#SEED_LIST[@]} > 0 )) || die "LABEL_SEEDS is empty"
run_name() {  # label seed -> run directory name, campaign_2024's convention
    [[ "$1" =~ ^[0-9]+$ ]] || die "LABEL_SEEDS: '$1' is not a non-negative integer"
    if [[ "$1" == "0" ]]; then echo run1
    elif [[ "$1" == "1" ]]; then die "LABEL_SEEDS: seed 1 has no run directory (campaign_2024: run1 0, run2 2, run3 3)"
    else echo "run$1"
    fi
}
RUN_LIST=()
for s in "${SEED_LIST[@]}"; do RUN_LIST+=("$(run_name "$s")"); done
[[ -d "$CAMPAIGN" ]] || die "CAMPAIGN=${CAMPAIGN} is not a directory"
NEEDS_PRICES=0
for j in determinism memlog base shadows critic_cal; do has_job "$j" && NEEDS_PRICES=1; done
SHARED_JOBS=0
for j in memlog base shadows study2 critic_cal; do has_job "$j" && SHARED_JOBS=1; done
CELL_JOBS=0
for j in memlog base shadows critic_cal; do has_job "$j" && CELL_JOBS=1; done

# ── Git ──────────────────────────────────────────────────────────────────────
COMMIT="$(git rev-parse HEAD)" || die "${ROOT_DIR} is not a git checkout"
DIRTY=0
if [[ -n "$(git status --porcelain --untracked-files=no --ignore-submodules=all)" ]]; then  # nested repos are not run code
    DIRTY=1
    [[ "$REQUIRE_CLEAN" == "1" ]] && die "the working tree has uncommitted changes to tracked files (REQUIRE_CLEAN=1);" \
        "commit them, or set REQUIRE_CLEAN=0 to run anyway with git_dirty=true"
    echo "WARNING: working tree has uncommitted changes; manifests will record git_dirty=true" \
         "(diff saved to ${OUT_ROOT}/git_diff_${JOB_ID}.patch)"
fi
if has_job study2; then  # the registration, checked as research/study2/run_study2.sh does
    PREREG=research/study2/PREREG.md
    REG_TAG=study2-prereg
    git rev-parse -q --verify "refs/tags/${REG_TAG}^{commit}" >/dev/null \
        || die "tag ${REG_TAG} not found. Register first: commit the reviewed ${PREREG}," \
               "git tag -a ${REG_TAG} -m 'Study 2 registration' <commit>, git push origin ${REG_TAG}; here: git fetch --tags"
    git merge-base --is-ancestor "${REG_TAG}" HEAD || die "HEAD does not contain the registration commit (tag ${REG_TAG})"
    git diff --quiet "${REG_TAG}" HEAD -- "$PREREG" \
        || die "${PREREG} at HEAD differs from the registered version (tag ${REG_TAG})"
    git diff --quiet HEAD -- "$PREREG" || die "${PREREG} has uncommitted changes"
    echo "Study 2 registration: tag ${REG_TAG} = $(git rev-parse "${REG_TAG}^{commit}"), ${PREREG} unchanged"
fi
if has_job critic_cal; then  # the AUTOGOV-cal registration (research/docs/autogov_cal_prereg.md); every message
    # names the command that fixes it. The tag is made and pushed by hand on the commit the job runs from.
    CAL_PREREG=research/docs/autogov_cal_prereg.md
    CAL_TAG=autogov-cal-prereg
    CAL_TAG_CMD="git tag -a ${CAL_TAG} -m \"AUTOGOV-cal registration: ${CAL_PREREG} at this commit\" HEAD && git push origin ${CAL_TAG}"
    cal_prereg_problem() {
        if [[ -n "${CAL_LIMIT:-}" ]]; then
            echo "WARNING: $* (CAL_LIMIT=${CAL_LIMIT} is set, so the job runs anyway; the tau it writes is unusable:" \
                 "load_tau refuses it)"
        else
            die "$*"
        fi
    }
    CAL_RETAG="git tag -f -a ${CAL_TAG} -m \"AUTOGOV-cal registration: ${CAL_PREREG} at this commit\" HEAD && git push -f origin ${CAL_TAG}"
    if ! git rev-parse -q --verify "refs/tags/${CAL_TAG}^{commit}" >/dev/null; then
        cal_prereg_problem "tag ${CAL_TAG} not found in ${ROOT_DIR}. If it is on GitHub: git fetch --tags origin." \
            "Otherwise register on the commit you run (in ${ROOT_DIR}): ${CAL_TAG_CMD}"
    else
        CAL_TAG_COMMIT="$(git rev-parse "${CAL_TAG}^{commit}")"
        CAL_REG_OK=1
        if ! git merge-base --is-ancestor "${CAL_TAG}" HEAD; then
            CAL_REG_OK=0
            cal_prereg_problem "HEAD ($(git rev-parse HEAD)) does not contain the registration commit (tag ${CAL_TAG} =" \
                "${CAL_TAG_COMMIT}). Run from the tagged commit: git -C ${ROOT_DIR} checkout --detach ${CAL_TAG};" \
                "or, if no calibration has used the tag yet, move it to this commit (in ${ROOT_DIR}): ${CAL_RETAG}"
        fi
        if ! git cat-file -e "${CAL_TAG}:${CAL_PREREG}" 2>/dev/null; then
            CAL_REG_OK=0
            cal_prereg_problem "${CAL_PREREG} is not in the tagged commit (tag ${CAL_TAG} = ${CAL_TAG_COMMIT}); commit" \
                "the doc, then, before any calibration, move the tag (in ${ROOT_DIR}): ${CAL_RETAG}"
        elif [[ ! -f "$CAL_PREREG" ]]; then
            CAL_REG_OK=0
            cal_prereg_problem "${CAL_PREREG} is missing from the working tree; restore it: git checkout ${CAL_TAG} -- ${CAL_PREREG}"
        elif ! git diff --quiet "${CAL_TAG}" HEAD -- "$CAL_PREREG"; then
            CAL_REG_OK=0
            cal_prereg_problem "${CAL_PREREG} at HEAD differs from the registered version (tag ${CAL_TAG}); see it with" \
                "git diff ${CAL_TAG} HEAD -- ${CAL_PREREG}. Restore the registered text: git checkout ${CAL_TAG} --" \
                "${CAL_PREREG} && git commit -m 'Restore the registered AUTOGOV-cal doc' -- ${CAL_PREREG}; or, if no" \
                "calibration has used the tag yet, register this text (in ${ROOT_DIR}): ${CAL_RETAG}"
        elif ! git diff --quiet HEAD -- "$CAL_PREREG"; then
            CAL_REG_OK=0
            cal_prereg_problem "${CAL_PREREG} has uncommitted changes; see them with git diff -- ${CAL_PREREG} and" \
                "discard them with git checkout -- ${CAL_PREREG}"
        else  # the tagged doc's template_sha256 line must be this code's (the doc calls it the authority)
            CAL_SHA="$("$PYTHON" -m ace_harness.critic_cal template-sha --hex)" \
                || die "critic_cal: python -m ace_harness.critic_cal template-sha failed in ${ROOT_DIR}"
            CAL_TAGGED_DOC="$(git show "${CAL_TAG}:${CAL_PREREG}")"
            if ! grep -qx "template_sha256: ${CAL_SHA}" <<< "$CAL_TAGGED_DOC"; then
                CAL_REG_OK=0
                cal_prereg_problem "the template_sha256 line of ${CAL_PREREG} at the tag (git show" \
                    "${CAL_TAG}:${CAL_PREREG} | grep template_sha256) is not this code's ${CAL_SHA} (python -m" \
                    "ace_harness.critic_cal template-sha). Put the printed line in the doc and commit it, then, before" \
                    "any calibration, move the tag (in ${ROOT_DIR}): ${CAL_RETAG}"
            fi
        fi
        # the registered code (prompts, parsing, decision rule, governance, harness, wiring, tau rule, selection)
        CAL_CODE_PATHS="$("$PYTHON" -c 'from ace_harness import critic_cal as c; print(" ".join(c.REGISTERED_CODE_PATHS))')" \
            || die "critic_cal: cannot read critic_cal.REGISTERED_CODE_PATHS in ${ROOT_DIR}"
        read -ra CAL_CODE <<< "$CAL_CODE_PATHS"
        if ! git diff --quiet "${CAL_TAG}" HEAD -- "${CAL_CODE[@]}" || ! git diff --quiet "${CAL_TAG}" -- "${CAL_CODE[@]}"; then
            CAL_REG_OK=0
            cal_prereg_problem "registered code changed since the tag ${CAL_TAG}; see it with git diff ${CAL_TAG} --" \
                "${CAL_CODE_PATHS}. Run the tagged code: git -C ${ROOT_DIR} checkout --detach ${CAL_TAG}; or, if no" \
                "calibration has used the tag yet, add a dated entry to the doc's Deviations section, commit, and" \
                "move the tag (in ${ROOT_DIR}): ${CAL_RETAG}"
        fi
        if [[ "$CAL_REG_OK" == "1" ]]; then
            echo "AUTOGOV-cal registration: tag ${CAL_TAG} = ${CAL_TAG_COMMIT}, ${CAL_PREREG} unchanged," \
                 "template_sha256 ${CAL_SHA}, registered code unchanged"
        fi
    fi
    # the registered calibration set (prereg section 5.1); load_tau refuses a tau from any other scope
    if [[ "${RUN_LIST[*]}" != "run1 run2 run3" || "${UNIVERSE_LIST[*]}" != "tech18 mag7 balanced15 sp30 diversified40 volatile25" ]]; then
        cal_prereg_problem "critic_cal: the registered calibration set is runs run1 run2 run3 x universes tech18 mag7" \
            "balanced15 sp30 diversified40 volatile25, and load_tau refuses a tau calibrated on any other (this job:" \
            "runs ${RUN_LIST[*]}, universes ${UNIVERSE_LIST[*]}); submit with both unset: unset UNIVERSES LABEL_SEEDS," \
            "then sbatch again"
    fi
    if [[ "$DIRTY" == "1" ]]; then  # load_tau refuses a tau.json whose calibration ran from a dirty tree
        cal_prereg_problem "critic_cal: the working tree has uncommitted changes to tracked files, and load_tau" \
            "refuses a tau calibrated from such a tree; commit or stash them (git status) first"
    fi
fi

# ── Run configs: checked now, written just before the first cell or step runs ─
# (a job that stops in a pre-flight check or at server start locks nothing)
# Groups: det (the pilot's file, flushed at its first cell), shared (OUT_ROOT/RUN_CONFIG and runK/RUN_CONFIG,
# flushed at the first memlog/base cell or shadows/study2 step, after the shared server's checks), any
# (ASSET_ORDER copies, equal to the campaign's: flushed by either).
PENDING_PATHS=()
PENDING_TEXTS=()
PENDING_MODES=()
PENDING_GROUPS=()
WRITE_GROUP=""
queue_write() {  # group, file, exact content, write|append
    PENDING_GROUPS+=("$1"); PENDING_PATHS+=("$2"); PENDING_TEXTS+=("$3"); PENDING_MODES+=("$4")
}
flush_writes() {  # group: write its queued files (and the "any" ones) once
    local i
    for i in "${!PENDING_PATHS[@]}"; do
        [[ "${PENDING_GROUPS[$i]}" == "$1" || "${PENDING_GROUPS[$i]}" == "any" ]] || continue
        if [[ "$DRY_RUN" == "1" ]]; then
            echo "would ${PENDING_MODES[$i]} ${PENDING_PATHS[$i]}: $(printf '%s' "${PENDING_TEXTS[$i]}" | head -n 1)"
        else
            mkdir -p "$(dirname "${PENDING_PATHS[$i]}")"
            if [[ "${PENDING_MODES[$i]}" == "append" ]]; then printf '%s' "${PENDING_TEXTS[$i]}" >> "${PENDING_PATHS[$i]}"
            else printf '%s' "${PENDING_TEXTS[$i]}" > "${PENDING_PATHS[$i]}"
            fi
        fi
        PENDING_GROUPS[$i]=done
    done
}
check_config() {  # group, file, expected content (one line): refuse a different one; queue the write
    if [[ -f "$2" ]]; then
        [[ "$(cat "$2")" == "$3" ]] || die "$2 holds '$(cat "$2")', not '$3'; use a new OUT_ROOT"
    else
        queue_write "$1" "$2" "$3"$'\n' write
    fi
}
BASE_CONFIG="model=${MODEL} max_tokens=${MAX_TOKENS} capital=${INITIAL_CAPITAL} rebalance_days=${REBALANCE_DAYS} campaign=${CAMPAIGN} commit=${COMMIT}"
SHARED_CONFIG="start=${START_DATE} end=${END_DATE} ${BASE_CONFIG}"
DET_CONFIG="start=${START_DATE} end=${DET_END} universe=${DET_UNIVERSE} label_seed=${DET_SEED} ${BASE_CONFIG} prefix_caching=on_then_off"
check_shared_config() {  # OUT_ROOT/RUN_CONFIG: the shared first line, then prefix_caching.<job>=on|off per job
    local f="${OUT_ROOT}/RUN_CONFIG" j line
    if [[ -f "$f" ]]; then
        [[ "$(head -n 1 "$f")" == "$SHARED_CONFIG" ]] \
            || die "$f holds '$(head -n 1 "$f")', not '${SHARED_CONFIG}'; use a new OUT_ROOT"
    else
        queue_write shared "$f" "${SHARED_CONFIG}"$'\n' write
    fi
    for j in memlog base shadows study2 critic_cal; do
        has_job "$j" || continue
        line="$( { grep -E "^prefix_caching\.${j}=" "$f" 2>/dev/null || true; } | tail -n 1)"
        if [[ -z "$line" ]]; then
            queue_write shared "$f" "prefix_caching.${j}=${PREFIX_CACHING}"$'\n' append
        elif [[ "$line" != "prefix_caching.${j}=${PREFIX_CACHING}" ]]; then
            die "$f says ${line}: ${j} has outputs in this OUT_ROOT served with that setting; resubmit ${j} with" \
                "PREFIX_CACHING=${line#*=} or use a new OUT_ROOT"
        fi
    done
}
if [[ "$DRY_RUN" == "0" ]]; then
    mkdir -p "$OUT_ROOT"
    OUT_ROOT="$(cd "$OUT_ROOT" && pwd)"
    DET_DIR="${OUT_ROOT}/determinism"
fi
PILOT_SUMMARY="${PILOT_SUMMARY_SET:-${DET_DIR}/report_summary.json}"
(( SHARED_JOBS )) && check_shared_config
has_job determinism && check_config det "${DET_DIR}/RUN_CONFIG" "$DET_CONFIG"

# ── Ticker orders: rebuilt with ace_harness.universes, must equal the campaign's ─
declare -A TICKERS=()
prepare_order() {  # run, seed
    local run="$1" seed="$2" camp="${CAMPAIGN}/$1/ASSET_ORDER" text="" u line camp_text="" source
    # campaign_2024/run1 predates ASSET_ORDER: its order is rebuilt from the run's own cell manifests
    # (research.stage1.asset_order, which also checks that every cell agrees) and then checked exactly
    # like a file
    if [[ -f "$camp" ]]; then
        camp_text="$(cat "$camp")"
        source="$camp"
    else
        echo "NOTE: ${camp} is missing (the run predates ASSET_ORDER); rebuilding ${run}'s ticker order" \
             "from its cell manifests"
        camp_text="$("$PYTHON" -m research.stage1.asset_order "$CAMPAIGN" "$run")" \
            || die "${camp} is missing and ${run}'s ticker order could not be rebuilt from its cells (see above)"
        source="${run}'s cell manifests (no ${camp})"
    fi
    local cfg="${CAMPAIGN}/${run}/RUN_CONFIG"
    if [[ -f "$cfg" ]]; then
        local cseed
        cseed="$(grep -o 'label_seed=[0-9]*' "$cfg" | head -1 | cut -d= -f2 || true)"
        [[ "${cseed:-0}" == "$seed" ]] || die "${cfg} says label_seed=${cseed:-0}, not ${seed}"
    else
        echo "WARNING: ${cfg} is missing; ${run}'s label seed is checked through its ASSET_ORDER only"
    fi
    while IFS= read -r line; do
        [[ -n "$line" ]] || continue
        u="${line%%:*}"
        text+="${u}: $("$PYTHON" -m ace_harness.universes "$u" --seed "$seed")"$'\n'
    done <<< "$camp_text"
    if [[ "$text" != "$camp_text"$'\n' ]]; then
        echo "--- ${source}"; printf '%s\n' "$camp_text"; echo "--- python -m ace_harness.universes, seed ${seed}"
        printf '%s' "$text"
        die "${run}: the ticker order rebuilt with seed ${seed} differs from ${source}"
    fi
    while IFS= read -r line; do
        [[ -n "$line" ]] || continue
        TICKERS["${run}:${line%%:*}"]="$(echo "${line#*:}" | xargs)"
    done <<< "$camp_text"
    local out="${OUT_ROOT}/${run}/ASSET_ORDER"
    if [[ -f "$out" ]]; then
        [[ "$(cat "$out")" == "$camp_text" ]] || die "${out} differs from ${source}"
    else
        queue_write any "$out" "$text" write
    fi
}
tickers_of() {  # run, universe
    local key="$1:$2"
    [[ -n "${TICKERS[$key]+x}" ]] || die "universe $2 is not in ${CAMPAIGN}/$1/ASSET_ORDER"
    echo "${TICKERS[$key]}"
}
if (( CELL_JOBS )); then
    for i in "${!RUN_LIST[@]}"; do
        prepare_order "${RUN_LIST[$i]}" "${SEED_LIST[$i]}"
        for u in "${UNIVERSE_LIST[@]}"; do tickers_of "${RUN_LIST[$i]}" "$u" >/dev/null; done
        # per-run RUN_CONFIG in the campaign's format (research.common.campaign.read_run); the serving
        # setting of each job is in OUT_ROOT/RUN_CONFIG and in runK/COMMIT
        rc="start=${START_DATE} end=${END_DATE} model=${MODEL} max_tokens=${MAX_TOKENS} capital=${INITIAL_CAPITAL} rebalance_days=${REBALANCE_DAYS} commit=${COMMIT}"
        if [[ "${SEED_LIST[$i]}" != "0" ]]; then rc+=" label_seed=${SEED_LIST[$i]}"; fi
        check_config shared "${OUT_ROOT}/${RUN_LIST[$i]}/RUN_CONFIG" "$rc"
    done
fi
if has_job determinism; then
    if [[ -z "${TICKERS[run1:${DET_UNIVERSE}]+x}" ]]; then prepare_order run1 "$DET_SEED"; fi
    tickers_of run1 "$DET_UNIVERSE" >/dev/null
    read -ra DET_TICKERS <<< "$(tickers_of run1 "$DET_UNIVERSE")"
fi

# ── Price snapshot: one copy of the campaign's, verified, never downloaded into ─
SNAP="${OUT_ROOT}/price_cache"
day_shift() { date -u -d "$1 $2" +%Y-%m-%d; }
LOOKBACK_START="$(day_shift "$START_DATE" "-365 days")"
DOWNLOAD_END="$(day_shift "$END_DATE" "+1 day")"
if (( NEEDS_PRICES )); then
    [[ -d "${CAMPAIGN}/price_cache" ]] || die "${CAMPAIGN}/price_cache is missing"
    if [[ ! -d "$SNAP" ]]; then
        echo "Copying ${CAMPAIGN}/price_cache -> ${SNAP} (once)"
        run cp -a "${CAMPAIGN}/price_cache" "${SNAP}.tmp.$$"
        run mv "${SNAP}.tmp.$$" "$SNAP"
    fi
    CHECK_DIR="$SNAP"
    [[ -d "$SNAP" ]] || CHECK_DIR="${CAMPAIGN}/price_cache"   # dry run before the first copy: check the source
    SHA_RUNS=("${RUN_LIST[@]}")
    has_job determinism && SHA_RUNS+=(run1)
    n_sha=0
    for run in $(printf '%s\n' "${SHA_RUNS[@]}" | sort -u); do
        sha="${CAMPAIGN}/${run}/price_cache.sha256"
        [[ -f "$sha" ]] || continue
        (cd "$CHECK_DIR" && sha256sum --quiet -c "$sha") \
            || die "${CHECK_DIR} does not match ${sha}"
        n_sha=$((n_sha + 1))
    done
    if (( n_sha == 0 )); then
        echo "WARNING: no CAMPAIGN/runK/price_cache.sha256; comparing the copy with ${CAMPAIGN}/price_cache byte by byte"
        if [[ "$CHECK_DIR" == "$SNAP" ]]; then
            for f in "${CAMPAIGN}"/price_cache/*.pkl; do
                cmp -s "$f" "${SNAP}/$(basename "$f")" || die "${SNAP}/$(basename "$f") differs from ${f}"
            done
        fi
    else
        echo "Price snapshot ${CHECK_DIR}: matches ${n_sha} campaign price_cache.sha256 file(s)"
    fi
    missing=()
    need_file() { [[ -f "${CHECK_DIR}/ace__${1}__${2}__${3}.pkl" ]] || missing+=("ace__${1}__${2}__${3}.pkl"); }
    if (( CELL_JOBS )); then
        for run in "${RUN_LIST[@]}"; do for u in "${UNIVERSE_LIST[@]}"; do
            for t in $(tickers_of "$run" "$u"); do need_file "$t" "$LOOKBACK_START" "$DOWNLOAD_END"; done
        done; done
    fi
    if has_job determinism; then
        for t in "${DET_TICKERS[@]}"; do need_file "$t" "$LOOKBACK_START" "$DOWNLOAD_END"; done
    fi
    (( ${#missing[@]} == 0 )) || die "${#missing[@]} price file(s) missing from ${CHECK_DIR} (this job never downloads)," \
        "for example: $(printf '%s\n' "${missing[@]}" | sort -u | head -n 20 | tr '\n' ' ')"
    export ACE_PRICE_CACHE="$SNAP"
fi

# ── Serving software: the campaign's weights snapshot and vLLM version ───────
LOCAL_SNAPSHOT="$(cat "${HF_HOME}/hub/models--${MODEL//\//--}/refs/main" 2>/dev/null || echo unknown)"
LOCAL_VLLM=unknown
if command -v vllm >/dev/null 2>&1; then  # the binary that will serve
    LOCAL_VLLM="$( { vllm --version 2>/dev/null || true; } | grep -Eo '^[0-9]+\.[0-9]+[^[:space:]]*' | tail -n 1 || true)"
    [[ -n "$LOCAL_VLLM" ]] || LOCAL_VLLM=unknown
fi
check_serving_env() {  # runs...: compare with model_snapshot= / vllm== in CAMPAIGN/runK/ENV_*.txt; exit 3 = differs
    "$PYTHON" - "$CAMPAIGN" "$LOCAL_SNAPSHOT" "$LOCAL_VLLM" "$@" <<'PYEOF'
import glob, os, sys
camp, snap, vllm, runs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
bad = 0
for run in runs:
    rec = {"model_snapshot": set(), "vllm": set()}
    for path in sorted(glob.glob(os.path.join(camp, run, "ENV_*.txt"))):
        with open(path, errors="replace") as f:
            for line in f:
                line = line.strip()
                if line.startswith("model_snapshot="):
                    value = line.split("=", 1)[1]
                    if value and value != "unknown":
                        rec["model_snapshot"].add(value)
                elif line.lower().startswith("vllm=="):
                    rec["vllm"].add(line.split("==", 1)[1])
    for key, here in (("model_snapshot", snap), ("vllm", vllm)):
        seen = sorted(rec[key])
        if not seen:
            print(f"  {run}: the campaign's ENV files record no {key}; not compared")
        elif here in seen:
            print(f"  {run}: {key} {here} = campaign" + (f" (campaign files list several: {seen})" if len(seen) > 1 else ""))
        else:
            bad += 1
            print(f"  {run}: {key} DIFFERS: here {here}, campaign {seen}")
sys.exit(3 if bad else 0)
PYEOF
}
ENV_RUNS=()
(( CELL_JOBS || SHARED_JOBS )) && ENV_RUNS+=("${RUN_LIST[@]}")
has_job determinism && ENV_RUNS+=(run1)
mapfile -t ENV_RUNS < <(printf '%s\n' "${ENV_RUNS[@]}" | sort -u)
echo "Serving software: model_snapshot=${LOCAL_SNAPSHOT} vllm=${LOCAL_VLLM}; compared with ${CAMPAIGN}/runK/ENV_*.txt"
ENV_CHECK=match
ENV_RC=0
check_serving_env "${ENV_RUNS[@]}" || ENV_RC=$?
if (( ENV_RC == 3 )); then
    ENV_CHECK=differs
    if has_job memlog && [[ "$ALLOW_ENV_MISMATCH" != "1" ]]; then
        die "memlog reruns the campaign's cells, but the weights snapshot or vLLM version differs from the" \
            "campaign's (above); a divergence would not be attributable to logging. Fix the environment, or set" \
            "ALLOW_ENV_MISMATCH=1 to run anyway"
    fi
    echo "WARNING: the weights snapshot or vLLM version differs from the campaign's (above); recorded in ENV_${JOB_ID}.txt"
elif (( ENV_RC != 0 )); then
    die "the serving-software check failed (exit ${ENV_RC})"
fi
# vLLM before 0.8 (the V0 engine by default) serves with prefix caching off unless asked; the campaign's
# servers reported enable_prefix_caching=True without a flag. Stop before any GPU time if this vLLM's
# default is not what a server of this job asks for.
VLLM_DEFAULT_CACHING="$("$PYTHON" -c "import re,sys; m=re.match(r'(\d+)\.(\d+)', sys.argv[1]); print('unknown' if not m else ('off' if (int(m.group(1)), int(m.group(2))) < (0, 8) else 'on'))" "$LOCAL_VLLM")"
if [[ "$VLLM_DEFAULT_CACHING" == "off" ]] && { has_job determinism || { (( SHARED_JOBS )) && [[ "$PREFIX_CACHING" == "on" ]]; }; }; then
    die "vLLM ${LOCAL_VLLM} (before 0.8) serves with prefix caching off by default, so a server of this job" \
        "asked for caching on would not have the campaign's setting; use the campaign's vLLM"
fi
echo "vLLM ${LOCAL_VLLM}: prefix caching by default ${VLLM_DEFAULT_CACHING} (the startup log is checked as well)"

# ── Provenance ───────────────────────────────────────────────────────────────
if [[ "$DRY_RUN" == "0" ]]; then
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) job=${JOB_ID} commit=${COMMIT} jobs=${JOB// /,} prefix_caching=${PREFIX_CACHING}" \
        | tee -a "${OUT_ROOT}/COMMIT"
    [[ "$DIRTY" == "1" ]] && git diff HEAD --ignore-submodules=all > "${OUT_ROOT}/git_diff_${JOB_ID}.patch"
    {   # software and weights this job ran with
        echo "job=${JOB_ID} host=$(hostname) commit=${COMMIT} jobs=${JOB} prefix_caching=${PREFIX_CACHING}"
        echo "vllm_port=${VLLM_PORT} vllm_port_mode=${VLLM_PORT_MODE}"
        nvidia-smi -L 2>/dev/null || true
        echo "model_snapshot=${LOCAL_SNAPSHOT}"
        echo "vllm_version=${LOCAL_VLLM}"
        echo "campaign_env_check=${ENV_CHECK} allow_env_mismatch=${ALLOW_ENV_MISMATCH}"
        pip freeze 2>/dev/null | grep -iE '^(vllm|torch|transformers|openai|yfinance|pandas|numpy|scipy)==' || true
    } > "${OUT_ROOT}/ENV_${JOB_ID}.txt"
else
    echo "would append to ${OUT_ROOT}/COMMIT and write ${OUT_ROOT}/ENV_${JOB_ID}.txt"
fi

# ── vLLM (the campaign's server flags; prefix caching per server) ────────────
VLLM_ARGS=(serve "$MODEL" --host 127.0.0.1 --port "$VLLM_PORT" --tensor-parallel-size 1
           --max-model-len 32768 --gpu-memory-utilization 0.90 --enable-chunked-prefill
           --enable-auto-tool-choice --tool-call-parser hermes)
NO_CACHE_CANDIDATES=(--no-enable-prefix-caching)
NO_CACHE_FLAG=""
detect_no_cache_flag() {
    local help="" cand
    if ! command -v vllm >/dev/null 2>&1; then
        if [[ "$DRY_RUN" == "1" ]]; then
            NO_CACHE_FLAG="${NO_CACHE_CANDIDATES[0]}"
            echo "vllm is not on PATH (dry run): the job reads the flag from 'vllm serve --help';" \
                 "printing ${NO_CACHE_FLAG} as a stand-in"
            return 0
        fi
        die "vllm is not on PATH"
    fi
    help="$( { vllm serve --help=all 2>&1 || true; vllm serve --help 2>&1 || true; } )"
    for cand in "${NO_CACHE_CANDIDATES[@]}"; do
        if grep -qE -- "(^|[^-[:alnum:]])${cand}([^-[:alnum:]]|$)" <<< "$help"; then
            NO_CACHE_FLAG="$cand"
            echo "Prefix caching off: 'vllm serve --help' lists ${NO_CACHE_FLAG}"
            return 0
        fi
    done
    die "prefix caching must be turned off, but 'vllm serve --help' lists none of: ${NO_CACHE_CANDIDATES[*]}"
}
if has_job determinism || { (( SHARED_JOBS )) && [[ "$PREFIX_CACHING" == "off" ]]; }; then
    detect_no_cache_flag
fi
cache_flags() { [[ "$1" == "off" ]] && echo "$NO_CACHE_FLAG"; return 0; }

# gates.md stage1_pilot: a campaign served with --no-enable-prefix-caching needs a bit-identical pilot first
check_pilot_gate() {
    (( SHARED_JOBS )) && [[ "$PREFIX_CACHING" == "off" ]] || return 0
    if [[ ! -f "$PILOT_SUMMARY" ]]; then
        if [[ "$DRY_RUN" == "1" ]] && has_job determinism; then
            echo "would check gate stage1_pilot in ${PILOT_SUMMARY} (written by this job's determinism step)"
            return 0
        fi
        die "PREFIX_CACHING=off needs a passed stage1_pilot (research/step0/gates.md), and ${PILOT_SUMMARY} does not" \
            "exist: run JOB=determinism first, or set PILOT_SUMMARY to its report_summary.json"
    fi
    local gate
    gate="$("$PYTHON" -c "import json,sys; print(json.load(open(sys.argv[1])).get('gate') or '')" "$PILOT_SUMMARY")" \
        || die "cannot read ${PILOT_SUMMARY}"
    [[ "$gate" == "pass" ]] || die "PREFIX_CACHING=off: ${PILOT_SUMMARY} says stage1_pilot gate '${gate:-none}', not" \
        "'pass'; by gates.md no campaign may run with --no-enable-prefix-caching (take the 0.3 branch instead)"
    echo "Gate stage1_pilot: ${PILOT_SUMMARY} says pass; serving with prefix caching off is allowed"
}
has_job determinism || check_pilot_gate   # with determinism in this job, checked again after it ran

# Study 2's prompts first, without the model: they must be the registered prompt set (as run_study2.sh)
if has_job study2; then
    run env ACE_REQUEST_LOG_FULL="${ACE_REQUEST_LOG_FULL:-1}" "$PYTHON" -m research.study2.run_study2 \
        --out "${OUT_ROOT}/study2" --dry_run
    if [[ "$DRY_RUN" == "0" ]]; then
        MATCH="$("$PYTHON" -c "import json,sys; print(json.load(open(sys.argv[1])).get('matches_prereg_prompt_set'))" \
            "${OUT_ROOT}/study2/dry_run/manifest.json")"
        [[ "$MATCH" == "True" ]] || die "the generated Study 2 prompt set is not the one registered in" \
            "research/study2/PREREG.md (see ${OUT_ROOT}/study2/dry_run); no server was started"
    fi
fi

# Serve the weights already in HF_HOME without contacting the Hugging Face Hub (rate limits killed
# campaign jobs at startup; offline mode also pins the snapshot recorded in ENV_<job>.txt).
if [[ -d "${HF_HOME}/hub/models--${MODEL//\//--}/snapshots" ]]; then
    export HF_HUB_OFFLINE=1
    echo "Model: cached snapshot, HF_HUB_OFFLINE=1"
else
    echo "WARNING: ${MODEL} is not in ${HF_HOME}; vLLM will download it from the Hugging Face Hub"
fi
# A chained job can land on a GPU or port the previous job is still releasing: wait for both, and retry
# a failed start before giving up.
set_port() {  # port: this job's server port everywhere it is used
    local i
    VLLM_PORT="$1"
    export ACE_LLM_BASE_URL="http://127.0.0.1:${VLLM_PORT}/v1"
    for i in "${!VLLM_ARGS[@]}"; do
        if [[ "${VLLM_ARGS[$i]}" == "--port" ]]; then VLLM_ARGS[$((i + 1))]="$VLLM_PORT"; fi
    done
}
wait_for_port() {
    local i old new
    for i in $(seq 1 40); do
        curl -fsS "http://127.0.0.1:${VLLM_PORT}/v1/models" >/dev/null 2>&1 || return 0
        if [[ "$VLLM_PORT_MODE" == "auto" && "$PORT_RERESOLVED" == "0" ]]; then  # another job's server on this node
            PORT_RERESOLVED=1
            old="$VLLM_PORT"
            new="$("$PYTHON" -m ace_harness.vllm_port --job_id "$SLURM_JOB_ID" --skip "$old")" \
                || die "port ${old} is taken and VLLM_PORT=auto found no other free port"
            [[ "$new" =~ ^[0-9]+$ ]] || die "ace_harness.vllm_port printed '${new}', not a port"
            set_port "$new"
            echo "port ${old} already answers (another server on this node?); VLLM_PORT=auto re-resolved to ${VLLM_PORT}"
            echo "vllm_port_reresolved=${VLLM_PORT} (was ${old})" >> "${OUT_ROOT}/ENV_${JOB_ID}.txt"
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
        # '|| true': under set -e -o pipefail a missing or failing nvidia-smi must reach the fallback below
        used="$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' || true)"
        [[ "$used" =~ ^[0-9]+$ ]] || return 0  # no reading: let vLLM decide
        (( used < 2048 )) && return 0
        echo "GPU ${gpu}: ${used} MiB still in use; waiting"
        sleep 15
    done
}
VLLM_PID=""
VLLM_LOG=""
SERVED_CACHING=unknown   # enable_prefix_caching as the current server's startup log reported it
cleanup() { [[ -n "$VLLM_PID" ]] && kill "$VLLM_PID" 2>/dev/null && wait "$VLLM_PID" 2>/dev/null || true; }
trap cleanup EXIT
start_vllm() {  # extra flags...; 0 = serving; 1 = died or timed out
    vllm "${VLLM_ARGS[@]}" "$@" >> "$VLLM_LOG" 2>&1 &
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
serve() {  # name, on|off: start this job's server and check what it serves
    local name="$1" caching="$2" attempt want got
    local flags=()
    read -ra flags <<< "$(cache_flags "$caching")"
    VLLM_LOG="${OUT_ROOT}/vllm_${JOB_ID}_${name}.log"
    echo "── vLLM server '${name}': prefix caching ${caching} (log ${VLLM_LOG})"
    if [[ "$DRY_RUN" == "1" ]]; then
        show vllm "${VLLM_ARGS[@]}" ${flags[@]+"${flags[@]}"}
        SERVED_CACHING=unknown
        return 0
    fi
    : > "$VLLM_LOG"
    for attempt in 1 2 3; do
        wait_for_port
        wait_for_free_gpu
        start_vllm ${flags[@]+"${flags[@]}"} && break
        echo "vLLM failed to start (attempt ${attempt}/3); last log lines:"
        tail -n 30 "$VLLM_LOG" || true
        (( attempt == 3 )) && die "vLLM failed to start 3 times"
        sleep 60
    done
    kill -0 "$VLLM_PID" 2>/dev/null || die "port ${VLLM_PORT} answered but this job's vLLM is not running"
    local served
    served=$(curl -fsS "http://127.0.0.1:${VLLM_PORT}/v1/models" | python3 -c "import sys,json; print(json.load(sys.stdin)['data'][0]['id'])")
    [[ "$served" == "$MODEL" ]] || die "serving ${served}, expected ${MODEL}"
    want=True; [[ "$caching" == "off" ]] && want=False
    got="$(grep -o 'enable_prefix_caching=[A-Za-z]*' "$VLLM_LOG" | tail -1 | cut -d= -f2 || true)"
    if [[ -z "$got" ]]; then
        echo "WARNING: the vLLM log does not show enable_prefix_caching; cannot confirm caching ${caching}"
    elif [[ "$got" != "$want" ]]; then
        die "asked for prefix caching ${caching} but vLLM reports enable_prefix_caching=${got}"
    fi
    SERVED_CACHING="${got:-unknown}"
    echo "vLLM online: ${served} (enable_prefix_caching=${SERVED_CACHING}; flags: ${flags[*]:-none})"
}
stop_server() {  # name, metrics file: save the prefix-cache counters, then stop the server
    local name="$1" metrics="$2"
    if [[ "$DRY_RUN" == "1" ]]; then echo "── stop vLLM server '${name}' (prefix-cache counters -> ${metrics})"; return 0; fi
    mkdir -p "$(dirname "$metrics")"
    { curl -fsS "http://127.0.0.1:${VLLM_PORT}/metrics" 2>/dev/null | grep -iE 'prefix_cache' || true; } > "$metrics"
    echo "vLLM '${name}' prefix-cache counters (${metrics}):"; cat "$metrics" || true
    cleanup
    VLLM_PID=""
}

# ── Cells ────────────────────────────────────────────────────────────────────
cell_done() {  # dir, system: 0 = finished, 1 = (re)run it, 2 = inconsistent cell: stop
    "$PYTHON" - "$1" "$2" "$MAX_TOKENS" <<'PYEOF'
import glob, json, os, sys
cell, system, max_tokens = sys.argv[1], sys.argv[2], int(sys.argv[3])
files = glob.glob(os.path.join(cell, "*_results.json"))
if not files:
    sys.exit(1)
if len(files) > 1:
    print(f"ERROR: {cell} holds {len(files)} results files; remove the stale one", file=sys.stderr)
    sys.exit(2)
path = files[0][:-len("_results.json")] + "_manifest.json"
if not os.path.exists(path):
    sys.exit(1)
with open(path) as f:
    m = json.load(f)
if m.get("status") != "complete":
    sys.exit(1)
args = m.get("args") or {}
problems = []
if m.get("system") != system:
    problems.append(f"system {m.get('system')}, expected {system}")
if m.get("risk_tuner"):
    problems.append("ran with the RiskTuner")
if int(m.get("info_lag") or args.get("info_lag") or 0):
    problems.append("ran at info_lag > 0")
if args.get("max_tokens") != max_tokens:
    problems.append(f"max_tokens {args.get('max_tokens')}, expected {max_tokens}")
if not m.get("request_log"):
    problems.append("no request log (--log_requests)")
if problems:
    print(f"ERROR: {cell} is a finished cell from a different setup ({'; '.join(problems)}); use a new OUT_ROOT",
          file=sys.stderr)
    sys.exit(2)
sys.exit(0)
PYEOF
}
STATE=""
cell_state() {  # dir, system -> STATE=done|todo; stops the job on an inconsistent cell
    local rc=0
    cell_done "$1" "$2" || rc=$?
    if (( rc == 2 )); then exit 1; fi
    if (( rc == 0 )); then STATE=done; else STATE=todo; fi
}
run_ace_cell() {  # dir, system, end, tickers...
    local dir="$1" system="$2" end="$3"
    shift 3
    local flags=(--systems "$system")
    [[ "$system" == "memory_only" || "$system" == "baseline" ]] && flags+=(--no_adaptive_risk)
    flush_writes "$WRITE_GROUP"   # every check and the server's checks have passed: lock the configs now
    [[ "$DRY_RUN" == "1" ]] || mkdir -p "$dir"
    run "$PYTHON" -m ace_harness.run_monthly "${flags[@]}" --risk_harness_type conviction \
        --fallback_mode equal_weight --max_tokens "$MAX_TOKENS" --initial_capital "$INITIAL_CAPITAL" \
        --log_requests --tickers "$@" --start "$START_DATE" --end "$end" --output_dir "$dir"
}
grid_cells() {  # sysdir, system: every requested run x universe
    local sysdir="$1" system="$2" run u dir
    for run in "${RUN_LIST[@]}"; do for u in "${UNIVERSE_LIST[@]}"; do
        dir="${OUT_ROOT}/${run}/${u}/${sysdir}"
        cell_state "$dir" "$system"
        if [[ "$STATE" == "done" ]]; then echo "  [skip] ${run}/${u}/${sysdir}"; continue; fi
        read -ra tk <<< "$(tickers_of "$run" "$u")"
        echo "  [run]  ${run}/${u}/${sysdir}  (${#tk[@]} tickers)"
        run_ace_cell "$dir" "$system" "$END_DATE" "${tk[@]}"
    done; done
}
TODO=0
count_todo() {  # sysdir, system -> TODO = requested cells not finished
    local run u
    TODO=0
    for run in "${RUN_LIST[@]}"; do for u in "${UNIVERSE_LIST[@]}"; do
        cell_state "${OUT_ROOT}/${run}/${u}/$1" "$2"
        if [[ "$STATE" != "done" ]]; then TODO=$((TODO + 1)); fi
    done; done
}
SCOPE=(--runs "${RUN_LIST[@]}" --universes "${UNIVERSE_LIST[@]}")
CAL_RC=0   # critic_cal's exit code: the job exits with it after the server has stopped

echo "=========================================="
echo "STAGE 1  jobs: ${JOB}   (job id ${JOB_ID})"
echo "Model: ${MODEL}  temperature 0.0  max_tokens ${MAX_TOKENS}  |  prefix caching (shared server): ${PREFIX_CACHING}"
echo "Campaign: ${CAMPAIGN}  |  Output: ${OUT_ROOT}  |  Prices: ${SNAP}"
echo "Runs: ${RUN_LIST[*]} (label seeds ${SEED_LIST[*]})  |  Universes: ${UNIVERSE_LIST[*]}"
echo "=========================================="

# ── determinism: two servers of its own ──────────────────────────────────────
det_group() {  # server name, on|off, cell names (intra / memory_only / intra)
    local name="$1" caching="$2" c done_all=1
    shift 2
    local cells=("$@")
    for c in "${cells[@]}"; do
        cell_state "${DET_DIR}/${c}" "$(det_system "$c")"
        if [[ "$STATE" != "done" ]]; then done_all=0; fi
    done
    if (( done_all )); then echo "  [skip] ${cells[*]} (finished on one server)"; return 0; fi
    local stamp
    stamp="$(date -u +%Y%m%dT%H%M%SZ)"
    for c in "${cells[@]}"; do  # the three cells must share one server: rerun the whole group
        if [[ -e "${DET_DIR}/${c}" ]]; then run mv "${DET_DIR}/${c}" "${DET_DIR}/${c}.stale.${stamp}"; fi
    done
    serve "det_${name}" "$caching"
    WRITE_GROUP=det
    for c in "${cells[@]}"; do
        echo "  [run]  determinism/${c}  ($(det_system "$c"), prefix caching ${caching})"
        run_ace_cell "${DET_DIR}/${c}" "$(det_system "$c")" "$DET_END" "${DET_TICKERS[@]}"
    done
    stop_server "det_${name}" "${DET_DIR}/vllm_metrics_${name}.txt"
}
det_system() { case "$1" in A*) echo intra ;; B*) echo memory_only ;; esac; }
if has_job determinism; then
    echo "── determinism: ${DET_UNIVERSE} (run1 order), ${START_DATE}..${DET_END}"
    run "$PYTHON" -m research.stage1.determinism_compare derive-snapshot --src "$SNAP" --dst "$SNAP" \
        --tickers "${DET_TICKERS[@]}" --start "$START_DATE" --end "$DET_END"
    det_group on on A1 B1 A2
    det_group off off A3 B3 A4
    R="${DET_DIR}/report.md"
    run "$PYTHON" -m research.stage1.determinism_compare "${DET_DIR}/A1" "${DET_DIR}/A2" \
        --label "A1 vs A2 (prefix caching on, same server, B1 in between)" --out "$R"
    run "$PYTHON" -m research.stage1.determinism_compare "${DET_DIR}/A3" "${DET_DIR}/A4" \
        --label "A3 vs A4 (prefix caching off, same server, B3 in between)" --out "$R" --append
    run "$PYTHON" -m research.stage1.determinism_compare "${DET_DIR}/A1" "${DET_DIR}/A3" \
        --label "A1 vs A3 (intra cell, prefix caching on vs off)" --out "$R" --append
    run "$PYTHON" -m research.stage1.determinism_compare "${DET_DIR}/B1" "${DET_DIR}/B3" \
        --label "B1 vs B3 (memory cell, prefix caching on vs off)" --out "$R" --append
    run "$PYTHON" -m research.stage1.determinism_compare pilot-summary "$R"
fi

# ── memlog / base / shadows / study2: one shared server ──────────────────────
if (( SHARED_JOBS )); then
    if has_job shadows && ! has_job memlog; then
        count_todo memlog memory_only
        (( TODO == 0 )) || die "shadows needs finished memlog cells; ${TODO} of the requested memlog cells are not" \
                               "finished (run JOB=memlog first)"
    fi
    need=0
    if has_job memlog; then count_todo memlog memory_only; (( TODO == 0 )) || need=1; fi
    if has_job base; then count_todo base baseline; (( TODO == 0 )) || need=1; fi
    if has_job shadows || has_job study2 || has_job critic_cal; then need=1; fi
    if (( need )); then
        check_pilot_gate   # PREFIX_CACHING=off: stage1_pilot must have passed (after this job's pilot, if any)
        serve shared "$PREFIX_CACHING"
        WRITE_GROUP=shared
    else
        echo "Every requested cell is finished: no server needed"
    fi

    if has_job memlog; then
        echo "── memlog: HARNESS+MEMORY rerun with memory logging"
        grid_cells memlog memory_only
        run "$PYTHON" -m research.stage1.compare_memlog --stage1 "$OUT_ROOT" --campaign "$CAMPAIGN" "${SCOPE[@]}" \
            --out "${OUT_ROOT}/memlog_compare.md"
    fi
    if has_job base; then
        echo "── base: BASE (--systems baseline)"
        grid_cells base baseline
        run "$PYTHON" -m research.stage1.summarize_base --stage1 "$OUT_ROOT" --campaign "$CAMPAIGN" "${SCOPE[@]}" \
            --out "${OUT_ROOT}/base_summary.md"
    fi
    if has_job shadows; then
        echo "── shadows: none / real / placebo memory at every logged memlog state"
        if [[ "$DRY_RUN" == "0" ]]; then
            count_todo memlog memory_only
            (( TODO == 0 )) || die "shadows needs finished memlog cells; ${TODO} are not finished"
        fi
        flush_writes shared
        run "$PYTHON" -m research.stage1.shadows --stage1 "$OUT_ROOT" --out "${OUT_ROOT}/shadows" "${SCOPE[@]}" \
            --prefix_caching "$PREFIX_CACHING" --vllm_log_prefix_caching "$SERVED_CACHING"
        run "$PYTHON" -m research.stage1.analyze_shadows "${OUT_ROOT}/shadows"
    fi
    if has_job study2; then
        echo "── study2: Reflector outcome-bias factorial (research/study2/PREREG.md; prompts checked above)"
        flush_writes shared
        run env ACE_REQUEST_LOG_FULL="${ACE_REQUEST_LOG_FULL:-1}" "$PYTHON" -m research.study2.run_study2 \
            --out "${OUT_ROOT}/study2"
        run "$PYTHON" -m research.study2.analyze_study2 "${OUT_ROOT}/study2"
    fi
    if has_job critic_cal; then
        echo "── critic_cal: tau of the rubric critic (research/docs/autogov_cal_prereg.md), round-1 proposals of" \
             "debater, debater_stop and adap (no memory shown), caching off"
        flush_writes shared
        run env ACE_REQUEST_LOG_FULL="${ACE_REQUEST_LOG_FULL:-1}" "$PYTHON" -m research.stage1.calibrate_critic \
            --campaign "$CAMPAIGN" --out "${OUT_ROOT}/critic_cal" --price_cache "$SNAP" "${SCOPE[@]}" --max_rounds 3 \
            --prefix_caching "$PREFIX_CACHING" --vllm_log_prefix_caching "$SERVED_CACHING" \
            ${CAL_LIMIT:+--limit "$CAL_LIMIT"} || CAL_RC=$?
        case "$CAL_RC" in
            0) if [[ "$DRY_RUN" == "0" ]]; then echo "critic_cal: ${OUT_ROOT}/critic_cal/tau.json is complete"; fi ;;
            3) echo "ERROR: critic_cal: parse rate below 0.90; tau.json says status failed and has no tau" \
                    "(${OUT_ROOT}/critic_cal/calibration.md)" >&2 ;;
            4) echo "critic_cal: stopped by CAL_LIMIT or rows incomplete (${OUT_ROOT}/critic_cal/progress.json);" \
                    "submit the same command again to continue" >&2 ;;
            *) echo "ERROR: critic_cal failed (exit ${CAL_RC}); see the log above" >&2 ;;
        esac
    fi
    if (( need )); then stop_server shared "${OUT_ROOT}/vllm_metrics_${JOB_ID}_shared.txt"; fi
fi

# the snapshot each run read (audit tools compare runs by it) and the commit line per run
if (( CELL_JOBS )) && [[ "$DRY_RUN" == "0" ]] && compgen -G "${SNAP}/*.pkl" >/dev/null; then
    for run in "${RUN_LIST[@]}"; do
        mkdir -p "${OUT_ROOT}/${run}"
        (cd "$SNAP" && sha256sum -- *.pkl) > "${OUT_ROOT}/${run}/price_cache.sha256"
        echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) job=${JOB_ID} commit=${COMMIT} risk_tuner=off jobs=${JOB// /,}" \
             "prefix_caching=${PREFIX_CACHING}" >> "${OUT_ROOT}/${run}/COMMIT"
    done
fi
(( CAL_RC == 0 )) || exit "$CAL_RC"
echo "STAGE 1 jobs finished: ${JOB}"
