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
logs or vLLM logs. Use a second clone so the run checkout never changes (the
`git clone` line only once; skip it if `~/trading-harness-reports` exists):

```
R=/users/2/cai00317/trading-harness
git clone --branch claude/adoring-thompson-rqygpz "$(git -C $R remote get-url origin)" ~/trading-harness-reports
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

## 8. AUTOGOV-cal and REMO-cal: the tau calibration, then the arms

Background: `research/docs/autogov_cal_prereg.md` (the registration: critic,
tau rule, calibration set, run set, cut order, registered analysis),
`research/stage1/calibrate_critic.py`, and the headers of `run_stage1.sh` and
`run_run1_refresh.sh`. Deadline: every GPU run finished by Jan 2-3.

Cluster facts this section relies on: the partition `interactive-gpu` allows at
most 24 h per job, and both scripts ask for `--time=24:00:00`. The checkout is
`/users/2/cai00317/trading-harness` (`$M` below), its venv is `ReAct/venv`.
Your earlier nocache submissions were refused ("Requested time limit is
invalid") because that checkout was at 2f11b92; the 24 h limit came in
8360f64, so pull before submitting anything (8.1). Your shell is zsh: the code
blocks below have no comment lines and no loop that relies on word splitting,
so they paste as they are (zsh does not treat `#` as a comment at the prompt
unless `setopt interactivecomments` is on). Cell names are written `${u}:remo_cal`,
with braces: in zsh an unbraced `$u:r...` or `$u:a...` applies the `:r` / `:a`
modifier (`"$u:remo_cal"` becomes `tech18emo_cal`, `"$u:autogov_cal"` an
absolute path), and the script then refuses the cell. `$u:$s` is safe.

Rules for this section, on top of the ones at the top of this file:

- The calibrated arms run from a separate worktree `$W`; the nocache chain
  keeps running from `$M`. Outputs go under `$M` as untracked directories
  (safe: the dirty check ignores untracked files). The SLURM logs of every
  job submitted from `$W` (`log/stage1_<job>.out`, `log/run1_refresh_<job>.out`)
  are written to `$W/log`: copy them before any `git worktree remove --force $W`
  (`mkdir -p $M/log_cal && cp -r $W/log/. $M/log_cal/`).
- Pass `ROOT_DIR` inline on each command; never `export` it.
- Never update `$M` or `$W` (pull, checkout, edit) while one of their jobs is
  queued or running: Python is read when a job starts, and `RUN_CONFIG`
  records the commit.
- After the tag (8.3) nothing in the registration changes. A deviation is
  logged as a dated entry in the prereg doc's "Deviations" section.
- Blind monitoring until every arm has finished: look only at completeness,
  parse failures, truncations, crashes and tokens.
- The cal jobs use `VLLM_PORT=auto` (a port 8100-8899 from the job id), so they
  do not collide with the nocache chain's port 8000. Whether two GPU jobs may
  run at once is a QOS question (8.4).
- This takes several days and several login shells. Every block below starts
  by setting the variables it needs (paste the `M=...` lines again in a new
  shell; they are the same everywhere). Every job id is appended to
  `$M/cal_jobs.txt` as `name=id`, so `source $M/cal_jobs.txt` brings the ids
  back in a new shell (the last line for a name wins).

The variables, for reference (each block repeats the ones it uses):

```
M=/users/2/cai00317/trading-harness
W=/users/2/cai00317/trading-harness-cal
B=claude/adoring-thompson-rqygpz
J=$M/cal_jobs.txt
PILOT=$M/stage1_2024/determinism/report_summary.json
CALOUT=$M/critic_cal_2024
TAU=$CALOUT/critic_cal/tau.json
CAL=$M/campaign_2024_cal
```

### 8.1 The nocache chain (if it is not submitted yet), from `$M`

```
M=/users/2/cai00317/trading-harness
B=claude/adoring-thompson-rqygpz
J=$M/cal_jobs.txt
cd $M
squeue -u $USER
git status --short
git pull --ff-only origin $B
git log -1 --format='%H %cI'
mkdir -p log
C=$M/campaign_2024_nocache
mkdir -p $C && cp -rn campaign_2024/price_cache $C/
CELLS=""; for u in tech18 mag7 balanced15 sp30 diversified40 volatile25; do for s in debater debater_stop dual adap; do CELLS+="${u}:${s} "; done; done
j1=$(OUT_ROOT=$C RUN_LABEL=run1 LABEL_SEED=0 PREFIX_CACHING=off ONLY="$CELLS" sbatch --parsable run_run1_refresh.sh); j1=${j1%%;*}; echo "j1=$j1" >> $J; echo $j1
j2=$(OUT_ROOT=$C RUN_LABEL=run2 LABEL_SEED=2 PREFIX_CACHING=off ONLY="$CELLS" sbatch --parsable --dependency=afterany:${j1} run_run1_refresh.sh); j2=${j2%%;*}; echo "j2=$j2" >> $J; echo $j2
j3=$(OUT_ROOT=$C RUN_LABEL=run3 LABEL_SEED=3 PREFIX_CACHING=off ONLY="$CELLS" sbatch --parsable --dependency=afterany:${j2} run_run1_refresh.sh); j3=${j3%%;*}; echo "j3=$j3" >> $J; echo $j3
```

`squeue` must list no job that uses `$M`, and `git status --short` must show
no ` M` line before the pull. `sbatch: error: Setting account: mhong` is an
information line; if `echo $j1` prints no job id, the submission failed: stop
and send the message. From here on, do not touch `$M`'s files until `$j3` has
finished (the worktree and fetch commands below change neither `$M`'s HEAD nor
its files; `$M/cal_jobs.txt` and the output directories are untracked).

### 8.2 Worktree and CPU checks (about 20 minutes)

```
M=/users/2/cai00317/trading-harness
W=/users/2/cai00317/trading-harness-cal
B=claude/adoring-thompson-rqygpz
cd $M && git fetch origin && git fetch --tags origin
git worktree add $W origin/$B
cd $W
ln -s $M/ReAct/venv ReAct/venv
mkdir -p log
git status --porcelain --untracked-files=no
source ReAct/venv/bin/activate
python -m ace_harness.tests.test_core && python -m ace_harness.tests.test_v2 && python -m ace_harness.tests.test_protocol
python -m ace_harness.tests.test_critic_cal && python -m ace_harness.tests.test_cal_wiring
python -m research.tests.test_common && python -m research.tests.test_stage1 && python -m research.tests.test_critic_calibration && python -m research.tests.test_analyze_cal
python -m research.stage1.calibrate_critic --campaign $M/campaign_2024 --price_cache $M/campaign_2024/price_cache --out $M/critic_cal_check --check_only
python -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['ok'], d['n_selected'], d['counts']['by_sysdir'])" $M/critic_cal_check/check.json
python -m ace_harness.critic_cal template-sha
grep '^template_sha256:' research/docs/autogov_cal_prereg.md
python -m research.stage1.audit_critic_2024 --campaign $M/campaign_2024 --out $M/audit_critic_2024.md
```

What each must show:
- `git status --porcelain --untracked-files=no` prints nothing.
- Every test suite ends with its `PASSED` line.
- The `--check_only` pass makes no LLM call; it prints `all checks pass` and
  about 549 records selected; the `python -c` line prints `True`, the number
  selected (about 549) and `{'debater': 198, 'debater_stop': 198, 'adap': ...}`
  (adap about 153).
  Any `FAILED` line: stop and send `$M/critic_cal_check/check.json`.
- The two `template_sha256:` lines are identical.

If `git worktree add` says `$W` already exists, it is from an earlier attempt:
if no job runs from it, copy its logs and remove it (from `$M`):
`mkdir -p $M/log_cal && cp -r $W/log/. $M/log_cal/` (skip if `$W/log` does not
exist), then `git worktree remove --force $W`, and repeat.

### 8.3 Registration (you make and push the tag; it must be on the commit you run)

```
M=/users/2/cai00317/trading-harness
W=/users/2/cai00317/trading-harness-cal
PILOT=$M/stage1_2024/determinism/report_summary.json
cd $W && source ReAct/venv/bin/activate
git tag -a autogov-cal-prereg -m "AUTOGOV-cal registration: research/docs/autogov_cal_prereg.md at this commit" HEAD
git push origin autogov-cal-prereg
git tag -l autogov-cal-prereg
git merge-base --is-ancestor autogov-cal-prereg HEAD && echo registered
python -c "import json,sys; print(json.load(open(sys.argv[1]))['gate'])" $PILOT
```

The last line must print `pass` (the stage1_pilot gate that allows serving
with prefix caching off). If `git push` fails, the local tag is enough for the
job (the worktree shares `$M`'s tags); say so when you send results back. The
calibration job checks the registration before it serves anything: the tag
exists and HEAD contains it, the prereg doc is in the tagged commit and
unchanged, its `template_sha256` line is this code's, the registered code
(`critic_cal.REGISTERED_CODE_PATHS`) is unchanged since the tag, and the scope
is the registered calibration set (all three runs, all six universes; do not
set `UNIVERSES` or `LABEL_SEEDS`). Each refusal message names the command
that fixes it.

### 8.4 Can two GPU jobs run at once?

```
scontrol show partition interactive-gpu | grep -Eo 'MaxTime=[^ ]+|QoS=[^ ]+'
sacctmgr -nP show assoc user=$USER format=account,partition,qos,maxjobs,grptres
sacctmgr -nP show qos format=name,maxjobspu,maxtrespu,maxwall
```

If two or more GPU jobs per user may run, use the "parallel" lines below: the
calibration starts at once and the three arm jobs run side by side after it.
If only one may run, use the "one job at a time" lines: everything is chained
after the nocache chain's last job `$j3`. The nocache chain, the calibration
and the three arm jobs then need about 35-52 h in a row (6.7-10 h, 3-4 h and
4-6 h per job; legacy pair not counted), so they finish by Jan 2-3 only if all
are submitted on Dec 31 and nothing else of yours waits ahead of them;
otherwise follow the cut order (8.8). Either way, the legacy pair (8.7) waits
for all three arm jobs, so it can never take a GPU ahead of an AUTOGOV-cal or
REMO-cal job.

### 8.5 Calibration (about 3-4 h on one GPU)

Check the command first (nothing is started or written):

```
M=/users/2/cai00317/trading-harness
W=/users/2/cai00317/trading-harness-cal
J=$M/cal_jobs.txt
PILOT=$M/stage1_2024/determinism/report_summary.json
CALOUT=$M/critic_cal_2024
cd $W && source ReAct/venv/bin/activate
DRY_RUN=1 JOB=critic_cal ROOT_DIR=$W CAMPAIGN=$M/campaign_2024 OUT_ROOT=$CALOUT PILOT_SUMMARY=$PILOT PREFIX_CACHING=off VLLM_PORT=auto SLURM_JOB_ID=1 bash run_stage1.sh
```

It must exit 0, print `AUTOGOV-cal registration: tag autogov-cal-prereg = ...
registered code unchanged`, and print, after the `would write` lines, a
`+ env ACE_REQUEST_LOG_FULL=1 python -m research.stage1.calibrate_critic ...`
line; it ends with `STAGE 1 jobs finished: critic_cal`. Then submit one of
(in the same shell; otherwise set the variables above again):

Parallel:
```
jcal=$(JOB=critic_cal ROOT_DIR=$W CAMPAIGN=$M/campaign_2024 OUT_ROOT=$CALOUT PILOT_SUMMARY=$PILOT PREFIX_CACHING=off VLLM_PORT=auto sbatch --parsable run_stage1.sh); jcal=${jcal%%;*}; echo "jcal=$jcal" >> $J; echo $jcal
```

One job at a time (after the nocache chain):
```
source $J
jcal=$(JOB=critic_cal ROOT_DIR=$W CAMPAIGN=$M/campaign_2024 OUT_ROOT=$CALOUT PILOT_SUMMARY=$PILOT PREFIX_CACHING=off VLLM_PORT=auto sbatch --parsable --dependency=afterany:${j3} run_stage1.sh); jcal=${jcal%%;*}; echo "jcal=$jcal" >> $J; echo $jcal
```

When it has finished:

```
M=/users/2/cai00317/trading-harness
W=/users/2/cai00317/trading-harness-cal
TAU=$M/critic_cal_2024/critic_cal/tau.json
cd $W && source ReAct/venv/bin/activate
cat $M/critic_cal_2024/critic_cal/calibration.md
python -m ace_harness.critic_cal check-tau $TAU --max_rounds 3
```

`check-tau` must print `ok tau=...`. The job's exit code says what happened:
0 tau.json is complete; 3 fewer than 90% of the replies parsed (status
"failed", no tau; the arms cannot run: send the report back, do not retune);
4 the rows are incomplete, for example after the time limit: submit the same
`jcal=...` line again, it resumes from the stored rows (a resume with another
commit, caching setting or selection is refused). Do not run a GPU smoke test
(`CAL_LIMIT`) before the tag; the `--check_only` pass in 8.2 replaces it. The
job's log is `$W/log/stage1_<jcal>.out`.

### 8.6 The calibrated arms (about 4-6 h per run job)

```
M=/users/2/cai00317/trading-harness
W=/users/2/cai00317/trading-harness-cal
J=$M/cal_jobs.txt
TAU=$M/critic_cal_2024/critic_cal/tau.json
CAL=$M/campaign_2024_cal
cd $W && source ReAct/venv/bin/activate
source $J
mkdir -p $CAL && cp -rn $M/campaign_2024/price_cache $CAL/
CELLS=""; for u in tech18 mag7 balanced15 sp30 diversified40 volatile25; do CELLS+="${u}:autogov_cal ${u}:remo_cal "; done
DRY_RUN=1 ROOT_DIR=$W OUT_ROOT=$CAL RUN_LABEL=run1 LABEL_SEED=0 PREFIX_CACHING=off VLLM_PORT=auto SLURM_JOB_ID=1 CRITIC_TAU_FILE=$TAU ONLY="$CELLS" bash run_run1_refresh.sh
```

The dry run prints the 12 cell commands (each with `--critic_tau_file` and
`--log_requests`) and the `vllm serve ... --port N` line; before the
calibration has finished, the tau check is a WARNING. Then submit one group
(same shell):

Parallel:
```
ja1=$(ROOT_DIR=$W OUT_ROOT=$CAL RUN_LABEL=run1 LABEL_SEED=0 PREFIX_CACHING=off VLLM_PORT=auto CRITIC_TAU_FILE=$TAU ONLY="$CELLS" sbatch --parsable --dependency=afterok:${jcal} run_run1_refresh.sh); ja1=${ja1%%;*}; echo "ja1=$ja1" >> $J; echo $ja1
ja2=$(ROOT_DIR=$W OUT_ROOT=$CAL RUN_LABEL=run2 LABEL_SEED=2 PREFIX_CACHING=off VLLM_PORT=auto CRITIC_TAU_FILE=$TAU ONLY="$CELLS" sbatch --parsable --dependency=afterok:${jcal} run_run1_refresh.sh); ja2=${ja2%%;*}; echo "ja2=$ja2" >> $J; echo $ja2
ja3=$(ROOT_DIR=$W OUT_ROOT=$CAL RUN_LABEL=run3 LABEL_SEED=3 PREFIX_CACHING=off VLLM_PORT=auto CRITIC_TAU_FILE=$TAU ONLY="$CELLS" sbatch --parsable --dependency=afterok:${jcal} run_run1_refresh.sh); ja3=${ja3%%;*}; echo "ja3=$ja3" >> $J; echo $ja3
```

One job at a time:
```
ja1=$(ROOT_DIR=$W OUT_ROOT=$CAL RUN_LABEL=run1 LABEL_SEED=0 PREFIX_CACHING=off VLLM_PORT=auto CRITIC_TAU_FILE=$TAU ONLY="$CELLS" sbatch --parsable --dependency=afterok:${jcal} run_run1_refresh.sh); ja1=${ja1%%;*}; echo "ja1=$ja1" >> $J; echo $ja1
ja2=$(ROOT_DIR=$W OUT_ROOT=$CAL RUN_LABEL=run2 LABEL_SEED=2 PREFIX_CACHING=off VLLM_PORT=auto CRITIC_TAU_FILE=$TAU ONLY="$CELLS" sbatch --parsable --dependency=afterok:${jcal},afterany:${ja1} run_run1_refresh.sh); ja2=${ja2%%;*}; echo "ja2=$ja2" >> $J; echo $ja2
ja3=$(ROOT_DIR=$W OUT_ROOT=$CAL RUN_LABEL=run3 LABEL_SEED=3 PREFIX_CACHING=off VLLM_PORT=auto CRITIC_TAU_FILE=$TAU ONLY="$CELLS" sbatch --parsable --dependency=afterok:${jcal},afterany:${ja2} run_run1_refresh.sh); ja3=${ja3%%;*}; echo "ja3=$ja3" >> $J; echo $ja3
```

### 8.7 The legacy pair under the same serving (lowest priority)

Each legacy job waits for all three arm jobs (`afterany`), in both the
parallel and the one-job case, so it never runs ahead of an AUTOGOV-cal or
REMO-cal job (the registered cut order drops the legacy pair first). Same
shell as 8.6, or set `M`, `W`, `J`, `CAL` again and `source $J`:

```
LEG=""; for u in tech18 mag7 balanced15 sp30 diversified40 volatile25; do LEG+="${u}:autogov ${u}:remo "; done
jl1=$(ROOT_DIR=$W OUT_ROOT=$CAL RUN_LABEL=run1 LABEL_SEED=0 PREFIX_CACHING=off VLLM_PORT=auto LOG_REQUESTS=1 ONLY="$LEG" sbatch --parsable --dependency=afterany:${ja1}:${ja2}:${ja3} run_run1_refresh.sh); jl1=${jl1%%;*}; echo "jl1=$jl1" >> $J; echo $jl1
jl2=$(ROOT_DIR=$W OUT_ROOT=$CAL RUN_LABEL=run2 LABEL_SEED=2 PREFIX_CACHING=off VLLM_PORT=auto LOG_REQUESTS=1 ONLY="$LEG" sbatch --parsable --dependency=afterany:${ja1}:${ja2}:${ja3} run_run1_refresh.sh); jl2=${jl2%%;*}; echo "jl2=$jl2" >> $J; echo $jl2
jl3=$(ROOT_DIR=$W OUT_ROOT=$CAL RUN_LABEL=run3 LABEL_SEED=3 PREFIX_CACHING=off VLLM_PORT=auto LOG_REQUESTS=1 ONLY="$LEG" sbatch --parsable --dependency=afterany:${ja1}:${ja2}:${ja3} run_run1_refresh.sh); jl3=${jl3%%;*}; echo "jl3=$jl3" >> $J; echo $jl3
```

### 8.8 Watching, failures and the cut order

```
M=/users/2/cai00317/trading-harness
source $M/cal_jobs.txt
squeue -u $USER -o "%.10i %.20j %.8T %R"
```

- A calibration that ends with exit 1, 3 or 4 leaves the arm jobs PENDING
  with reason `DependencyNeverSatisfied`, and the legacy jobs waiting on them.
  Cancel the legacy jobs first (cancelling an arm job satisfies their
  `afterany`), then the arm jobs:
  `scancel $jl1 $jl2 $jl3` and then `scancel $ja1 $ja2 $ja3`.
  - Exit 4 (rows incomplete, same commit): submit the `jcal=...` line of 8.5
    again (same `CALOUT`; it resumes), then the arm lines of 8.6 and the
    legacy lines of 8.7 against the new `$jcal`.
  - After a code fix (a new commit): only when no job runs from `$W`, update
    it (`cd $W && git fetch origin && git checkout --detach origin/$B`); the
    fix comes with a dated Deviations entry in the prereg doc; move the tag
    (`git tag -f -a autogov-cal-prereg -m "AUTOGOV-cal registration:
    research/docs/autogov_cal_prereg.md at this commit" HEAD && git push -f
    origin autogov-cal-prereg`); then calibrate into a NEW output directory
    (`CALOUT=$M/critic_cal_2024b`, and `TAU=$CALOUT/critic_cal/tau.json` in
    8.6): the old `$M/critic_cal_2024` refuses a new commit (its `RUN_CONFIG`
    and the resume check record the commit). Give the arms a new `CAL` as well
    (for example `CAL=$M/campaign_2024_cal_b`, with the price snapshot copied
    as in 8.6) if any arm job already started: its `RUN_CONFIG` and
    `CRITIC_TAU` pin the old commit and tau, and the script refuses others.
- An arm job that hits the time limit resumes when its line is submitted
  again with the same variables (finished cells are skipped).
- Cut order if time runs out (registered): 1. drop the legacy pair (8.7:
  `scancel $jl1 $jl2 $jl3`) and use campaign_2024's REMO/AUTOGOV as the
  reference, labelled with the serving difference; 2. drop REMO-cal run3;
  3. drop REMO-cal entirely. Never drop the calibration or AUTOGOV-cal in any
  of the three runs. To drop REMO-cal from a run, submit that run with `CELLS`
  built from `${u}:autogov_cal` only.
- Job logs: `$W/log/stage1_<id>.out` (calibration) and
  `$W/log/run1_refresh_<id>.out` (arms and legacy pair).

### 8.9 After every arm has finished

```
M=/users/2/cai00317/trading-harness
W=/users/2/cai00317/trading-harness-cal
CAL=$M/campaign_2024_cal
cd $W && source ReAct/venv/bin/activate
python -m research.stage1.analyze_cal --root $CAL --reference $M/campaign_2024
mkdir -p $M/log_cal && cp -r $W/log/. $M/log_cal/
```

It writes `$CAL/cal_analysis.md` and `.json` (exploratory, reported whatever
it shows). Send back, through the second clone of section 6 (never commit in
`$M` or `$W`):

```
M=/users/2/cai00317/trading-harness
CAL=$M/campaign_2024_cal
cd ~/trading-harness-reports
git pull --ff-only origin claude/adoring-thompson-rqygpz
D=research/results/cal_2024
mkdir -p $D
cp $M/critic_cal_check/check.json $D/
cp $M/critic_cal_2024/critic_cal/tau.json $M/critic_cal_2024/critic_cal/calibration.md $M/critic_cal_2024/critic_cal/manifest.json $D/
cp $M/critic_cal_2024/RUN_CONFIG $M/critic_cal_2024/COMMIT $D/
cp $CAL/cal_analysis.md $CAL/cal_analysis.json $D/
cp $M/audit_critic_2024.md $D/
du -sh $D
git add -f $D
git commit -m "AUTOGOV-cal / REMO-cal reports on 2024"
git push origin claude/adoring-thompson-rqygpz
```

Skip a `cp` whose file does not exist (for example `audit_critic_2024.md`),
and say which ones were missing. If the calibration was redone into
`$M/critic_cal_2024b` (8.8), copy from there instead.
