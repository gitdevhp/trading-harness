# Cluster runbook: Step 0 and Stage 1 on the 2024 campaign

This is what you run on the cluster, in order. Every command is meant to be
copied as it is. The cluster checkout is `/users/2/cai00317/trading-harness`,
the campaign is `campaign_2024` inside it, and the branch is
`claude/adoring-thompson-rqygpz`.

Step 0 is CPU only and reads the existing 2024 logs. Stage 1 is a chain of GPU
jobs (`run_stage1.sh`). Background: `research/docs/plan_full.md` section 3,
`research/step0/README.md`, `research/stage1/README.md`,
`research/study2/PREREG.md`.

## Rules that hold the whole time

- Never `git fetch`, `git pull`, `git checkout` or edit files in the cluster
  checkout while one of your jobs is queued or running there
  (`squeue -u $USER` must show none). Jobs record the commit they start on,
  and a resumed job refuses to continue on a different commit.
- Never commit in the cluster checkout while a Stage 1 chain is unfinished,
  for the same reason. Reports go back through a second clone (section 6).
- Run one GPU job at a time. Every job serves vLLM on port 8000, so chain them
  with `--dependency`, never submit two that can run together.
- Never write into `campaign_2024`. Step 0 and Stage 1 only read it.
- Temperature stays 0.0. Do not change the model, `MAX_TOKENS` (800) or any
  prompt. The only server option is `PREFIX_CACHING`, and section 4 says how to
  set it.
- If anything stops with an error you do not understand, do not work around
  it. Send the error text and the job's `log/stage1_<jobid>.out` back.

## 1. Update the checkout (only when nothing is running)

First check that nothing is running and that no tracked file is modified:

```
cd /users/2/cai00317/trading-harness
squeue -u $USER                 # must list no job that uses this checkout
git status --short              # lines starting with "??" are fine; " M" lines are not
```

Untracked directories (`campaign_2024/`, `log/`, later `step0_report/` and
`stage1_2024/`) are fine. A modified tracked file is not: `run_stage1.sh`
refuses to start on a dirty tree, and the checkout below may fail. If the only
modified file is `run_run1_refresh.sh` and its only change is the
`#SBATCH --time` line (the run 1 change), save it and undo it:

```
git diff > ~/run1_local_change.patch
git checkout -- run_run1_refresh.sh
```

For any other modified file, stop and send `git status` and `git diff --stat`
back. Then update:

```
git fetch origin
git fetch --tags origin
git checkout claude/adoring-thompson-rqygpz
git pull --ff-only origin claude/adoring-thompson-rqygpz
git log -1 --format='%H %cI'                              # the commit you will run
git log -1 --format='%H %cI' -- research/step0/gates.md   # when the Step 0 rules were registered
mkdir -p log
```

Register Study 2 now, while nothing is running (once; the tag's date is the
registration time, and no Study 2 call may happen before it). The registered
text is `research/study2/PREREG.md` at commit
`55999b39bc4d761c3570dfac9b315003e7b9db42`. A tag changes no file in the
checkout:

```
git tag -a study2-prereg -m "Study 2 registration: research/study2/PREREG.md at this commit is the registered text" 55999b39bc4d761c3570dfac9b315003e7b9db42
git push origin study2-prereg     # if this fails, the local tag is enough for the job; say so when you send reports back
git tag -l study2-prereg          # must print study2-prereg
```

Skip these lines if `git tag -l study2-prereg` already prints the tag.

Optional check of the cluster venv (about 2 minutes, CPU, no GPU or network):

```
ReAct/venv/bin/python -m research.tests.test_common
```

It ends with `ALL research.common TESTS PASSED`.

## 2. Step 0 on campaign_2024 (CPU, a few minutes)

Collect the campaign's SLURM accounting first (the job ids are in the
`ENV_<jobid>.txt` file names), then run the driver. `STRICT_GATES=1` makes it
stop if `research/step0/gates.md` is not the committed version.

```
cd /users/2/cai00317/trading-harness
ids=$(ls campaign_2024/run*/ENV_*.txt | sed 's#.*/ENV_##; s#\.txt$##' | sort -u | paste -sd, -)
echo "$ids"
mkdir -p step0_inputs
sacct -j "$ids" --format=JobID,Elapsed,Start,End --parsable2 > step0_inputs/sacct.txt
STRICT_GATES=1 PYTHON=ReAct/venv/bin/python SACCT=$PWD/step0_inputs/sacct.txt LOG_DIR=$PWD/log \
    bash research/step0/run_step0.sh $PWD/campaign_2024 $PWD/step0_report
```

It prints the path of `step0_report/REPORT.md` and a line per check
(`[ok]` or `[FAIL]`). It is light enough for a login node if your cluster
allows short CPU work there; otherwise run the same lines inside an
interactive CPU session.

What it writes into `step0_report/` (a few MB in total): `REPORT.md` (header,
gate table, one section per check), `<id>.json` and `<id>.md` for 0.1 to 0.8
and power (0.6 in three variants: `0.6_regimes`, `0.6_regimes_excl_run1`,
`0.6_regimes_lag1`), `logs/` (console output per module) and `errors/` (only
for a module that failed). Running it again into the same directory first
moves the earlier outputs to `step0_report/previous_<time>/`.

Send `step0_report` back now (section 6). You can start section 3 at the same
time: the first two Stage 1 jobs do not depend on Step 0.

## 3. Stage 1, part A: determinism pilot and the logged memory rerun

Check the chain without starting anything (prints every command and the vLLM
command lines):

```
cd /users/2/cai00317/trading-harness
source ReAct/venv/bin/activate
DRY_RUN=1 JOB="determinism memlog" bash run_stage1.sh
deactivate
```

Then submit, from the repository root:

```
cd /users/2/cai00317/trading-harness
C=$PWD/campaign_2024; O=$PWD/stage1_2024
j1=$(JOB=determinism CAMPAIGN=$C OUT_ROOT=$O sbatch --parsable run_stage1.sh)
j2=$(JOB=memlog CAMPAIGN=$C OUT_ROOT=$O PREFIX_CACHING=on sbatch --parsable --dependency=afterany:${j1%%;*} run_stage1.sh)
echo "$j1 $j2"
```

- `determinism` (about 1 to 3 hours, about 0.6M tokens): the mag7 HARNESS+DEBATER
  cell and the mag7 HARNESS+MEMORY cell (January to June 2024, run 1 order),
  every request logged. One server with prefix caching on runs A1, B1, A2; a
  fresh server with caching off runs A3, B3, A4. Output:
  `stage1_2024/determinism/report.md`, `report.json`, `report_summary.json`.
  Gate stage1_pilot reads only A3 vs A4: `report_summary.json` says
  `"gate": "pass"` when they are bit-identical.
- `memlog` (about 8 to 15 hours, about 3 to 4M tokens): HARNESS+MEMORY rerun on
  all 18 cells (3 runs x 6 universes) with memory logging and request hashes,
  served as the campaign was (caching on). Output:
  `stage1_2024/runK/<universe>/memlog/` and `stage1_2024/memlog_compare.md`
  (does the rerun reproduce the campaign's memory cells month by month).

A job that hits the 24-hour limit resumes when you submit the same line again
(same `CAMPAIGN`, `OUT_ROOT` and `PREFIX_CACHING`); finished cells are skipped.

When `determinism` has finished, run Step 0 again with the Stage 1 directory,
so check 0.3 includes the pilot (CPU only; it only reads, so it can run while
`memlog` is running):

```
cd /users/2/cai00317/trading-harness
STRICT_GATES=1 PYTHON=ReAct/venv/bin/python SACCT=$PWD/step0_inputs/sacct.txt LOG_DIR=$PWD/log \
    bash research/step0/run_step0.sh $PWD/campaign_2024 $PWD/step0_report $PWD/stage1_2024
```

## 4. Decide PREFIX_CACHING for the remaining jobs (a registered rule, not a choice)

Read the two outcomes:

```
cd /users/2/cai00317/trading-harness
ReAct/venv/bin/python -c "import json; print(json.load(open('step0_report/0.3_determinism.json'))['gate']['decision'])"
ReAct/venv/bin/python -c "import json; print(json.load(open('stage1_2024/determinism/report_summary.json'))['gate'])"
```

- If the 0.3 decision starts with "No pair shows an identical-history
  divergence" and the pilot prints `pass`: use `PREFIX_CACHING=off`.
- In every other case (0.3 says some comparison shows an identical-history
  divergence, or "not applicable", or the pilot prints `fail` or
  `incomplete`): use `PREFIX_CACHING=on` and tell the lead. The other branch
  of 0.3 asks for a duplicate BASE cell in every study, which `run_stage1.sh`
  does not run yet.

`run_stage1.sh` refuses `PREFIX_CACHING=off` unless the pilot passed, so a
mistake here stops the job before it serves anything.

## 5. Stage 1, part B: BASE, the memory shadows and Study 2

Set `P` from section 4. If `memlog` is still queued or running, keep the
dependency on it; if it has already finished, drop the first `--dependency`.

```
cd /users/2/cai00317/trading-harness
C=$PWD/campaign_2024; O=$PWD/stage1_2024; P=off      # or P=on, from section 4
j3=$(JOB=base CAMPAIGN=$C OUT_ROOT=$O PREFIX_CACHING=$P sbatch --parsable --dependency=afterany:${j2%%;*} run_stage1.sh)
j4=$(JOB=shadows CAMPAIGN=$C OUT_ROOT=$O PREFIX_CACHING=$P sbatch --parsable --dependency=afterany:${j3%%;*} run_stage1.sh)
git tag -l study2-prereg      # submit the next line only if this prints the tag
JOB=study2 CAMPAIGN=$C OUT_ROOT=$O PREFIX_CACHING=$P sbatch --dependency=afterany:${j4%%;*} run_stage1.sh
```

- `base` (about 3 to 5 hours, about 1.3M tokens): BASE (`--systems baseline`)
  on all 18 cells. Output: `stage1_2024/runK/<universe>/base/` and
  `stage1_2024/base_summary.md` (BASE next to the campaign's HARNESS row, and
  the registered stage1_base rule's outcome).
- `shadows` (about 8 to 15 hours, about 3.5 to 4M tokens): at every logged
  memlog state, the Solver again with no memory, with the logged memory, and
  with a length-matched placebo memory from another universe at the same date.
  It stops at once unless every memlog cell has finished; then resubmit
  `memlog` first and `shadows` after it. Output: `stage1_2024/shadows/`
  (`analysis.md`, `analysis.json`, `manifest.json`). Exploratory.
- `study2` (about 6 to 12 hours, about 3M tokens): the registered Reflector
  outcome-bias experiment, 800 calls. It refuses to start unless the annotated
  tag `study2-prereg` exists, HEAD contains it and `PREREG.md` equals the
  tagged text. It first checks the prompt set against the registered hash,
  before any server starts. Output: `stage1_2024/study2/` (`analysis.md`,
  `analysis.json`, `manifest.json`, `results.jsonl`). Until all 800 cells have
  a row, the analysis writes only a quality summary. Resubmit the same line to
  resume.

Rough disk use of `stage1_2024`: a copy of `campaign_2024/price_cache` (check
its size with `du -sh campaign_2024/price_cache`), well under 1 MB per cell
for the 36 memlog and base cells plus their request logs, a few MB for the
shadows and for Study 2 (which keeps the full messages in `requests.jsonl`),
and the vLLM logs (`vllm_*.log`), which can be the largest part.

## 6. What to send back, and how

Only small report files go back, never the cells, the price caches, request
logs or vLLM logs. Use a second clone so the run checkout never changes:

```
R=/users/2/cai00317/trading-harness
git clone --branch claude/adoring-thompson-rqygpz "$(git -C $R remote get-url origin)" ~/trading-harness-reports   # once
cd ~/trading-harness-reports
git pull --ff-only origin claude/adoring-thompson-rqygpz
```

Step 0 (after section 2, and again after the rerun in section 3):

```
cd ~/trading-harness-reports
R=/users/2/cai00317/trading-harness
mkdir -p research/results/step0_2024
cp $R/step0_report/*.md $R/step0_report/*.json research/results/step0_2024/
if [ -d $R/step0_report/errors ]; then cp -r $R/step0_report/errors research/results/step0_2024/; fi
du -sh research/results/step0_2024
git add -f research/results/step0_2024
git commit -m "Step 0 report on campaign_2024"
git push origin claude/adoring-thompson-rqygpz
```

Stage 1 (after each job, or once at the end; missing files are fine, `cp`
says which):

```
cd ~/trading-harness-reports
R=/users/2/cai00317/trading-harness; S=$R/stage1_2024; D=research/results/stage1_2024
mkdir -p $D/determinism $D/shadows $D/study2
cp $S/RUN_CONFIG $S/COMMIT $S/ENV_*.txt $S/memlog_compare.* $S/base_summary.* $D/
cp $S/determinism/report.md $S/determinism/report.json $S/determinism/report_summary.json $S/determinism/RUN_CONFIG $D/determinism/
cp $S/shadows/analysis.md $S/shadows/analysis.json $S/shadows/manifest.json $D/shadows/
cp $S/study2/analysis.md $S/study2/analysis.json $S/study2/manifest.json $S/study2/results.jsonl $D/study2/
for f in $R/log/stage1_*.out; do [ -f "$f" ] && tail -n 200 "$f" > $D/$(basename "$f" .out).tail.txt; done
du -sh $D
git add -f $D
git commit -m "Stage 1 reports on 2024"
git push origin claude/adoring-thompson-rqygpz
```

If `du -sh` shows more than about 20 MB, do not commit; send the list of files
and their sizes instead. If the cluster cannot push to GitHub, copy
`research/results/` from the second clone to your own machine (for example
with `scp -r`) and commit and push it from there.

## 7. Things this runbook does not cover

- Runs with `--info_lag 1`. If you ever run them, give them their own output
  directory: a lag-1 results file next to a lag-0 one in the same cell
  directory breaks `make_table` and `audit_run`.
- The ReAct scripts (QWEN, REACT, HARNESS) have no info-lag option.
- A concurrency pilot (one cell alone vs alongside 3 others). It is not run,
  so by rule stage1_pilot nothing is served concurrently.
