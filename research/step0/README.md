# research/step0

Step 0 of the research plan (`research/docs/plan_full.md`, section 3): cheap
checks on the logs the 2024 campaign already wrote. CPU only. No LLM call, no
GPU, no network. Every check applies a decision rule that was written down in
`gates.md` before any output existed.

## Order of work

1. Commit `research/step0/gates.md` and note its hash and time:
   `git log -1 --format='%H %cI' -- research/step0/gates.md`.
   The rules may not change after outputs exist; a change is a dated, disclosed
   amendment at the end of the file. (The 2026-12-05 edits described in its
   header were made before any Step 0 output on campaign_2024 existed and
   before this registration commit.)
2. Run everything:

   ```
   bash research/step0/run_step0.sh CAMPAIGN_DIR [OUT_DIR] [STAGE1_DIR]
   ```

   `OUT_DIR` defaults to `CAMPAIGN_DIR/../step0_report`. The script works from
   any directory and under `sbatch` (it finds the repository from its own
   path, then `$SLURM_SUBMIT_DIR`, then the git checkout holding the current
   directory, or `REPO_DIR`, and changes to it). It runs every module that
   exists, keeps going when one fails, writes `OUT_DIR/REPORT.md` and prints
   its path. It warns when `gates.md` is not committed or has changed since
   its commit; `STRICT_GATES=1` makes that an error. Outputs of an earlier run
   in `OUT_DIR` (`*.json`, `*.md`, `errors/`, `logs/`) are first moved to
   `OUT_DIR/previous_<UTC time>/`, so a module that fails now cannot leave a
   stale decision for the report or for `power.py` to read.
3. Read `OUT_DIR/REPORT.md`: header, gate-outcome table, one section per check,
   then the checks that failed to run. A check whose module exited with an
   error is marked FAILED in the gate table and in its section.

On the cluster (the venv has numpy and pandas; scipy is optional, statsmodels
is not needed):

```
cd ~/trading-harness
sacct -j <job ids> --format=JobID,Elapsed,Start,End --parsable2 > campaign_2024/sacct.txt
PYTHON=ReAct/venv/bin/python LOG_DIR=$PWD/log bash research/step0/run_step0.sh $PWD/campaign_2024
```

Environment variables: `PYTHON` (default `python3`), `SACCT` (sacct output;
default `CAMPAIGN_DIR/sacct.txt` when it exists), `LOG_DIR` (SLURM and vLLM
logs; default `<repo>/log` when it exists), `STRICT_GATES=1`, `REPO_DIR`.
Relative `PYTHON`, `SACCT` and `LOG_DIR` paths are taken against the directory
the script was started from.

## Checks

| id | module | what it measures | gate (gates.md) |
|---|---|---|---|
| 0.1_integrity | `integrity.py` | files and lines each `git_diff_<job>.patch` changes (both sides of a rename); git_dirty per SLURM job; RUN_CONFIG, COMMIT and manifest commits; price_cache.sha256 against the files; asset order and run-1 label positions | exclude a run whose patch touches run code; a dirty job without its own patch makes the run unverifiable |
| 0.2_fallbacks | `fallback_audit.py` | REACT and QWEN equal-weight months; HARNESS months within 0.5 pp L1 of `react_apply(EW)` on its own snapshot; ace critic parse failures, Solver 100/N proposals, truncated and unparsed replies by role | REACT relabel at >= 90%; HARNESS partly H(EW) above 20% |
| 0.3_determinism | `divergence.py` | first divergence of debater vs debater_stop, remo vs autogov, adap vs debater_stop (before memory is shown), memlog vs memory; inputs and history at that point; request logs when present; jobs, hosts, vLLM version and prefix-caching setting; the Stage 1 pilot | prefix caching off and a pilot, or a duplicate BASE twin; stage1_pilot |
| 0.4_ladder | `ladder.py` (other engineer) | OVERLAY, SELECTION, DEBATE; lambda sweep | framing of HARNESS; substitution |
| 0.5_memory | `memory_mechanism.py` (other engineer) | memory gap split; ADAP exposure; critic; truncations; confirmation rate | de-risking vs selection; Study 2 motivation; max_tokens |
| 0.5b_lesson_backtest | `lesson_backtest.py` (other engineer) | final bullets as rules, pre-sample and 2024 | "no new information" |
| 0.6_regimes, _excl_run1, _lag1 | `regime_evidence.py` (other engineer) | pairs, regimes, placebo, noise, position bias, in three variants | inference method; moderator sign; run-1 effect |
| 0.7_same_state_noise | `same_state_noise.py` | one-month net return of each round's harnessed proposal at the same state; sigma_shadow = SD of round 1 minus round 2 | 2 extra streams above 1.4 pp/month |
| 0.8_protocol_cost | `protocol_cost.py` | EW and H(EW) at info lag 0 and 1 per universe; tokens per hour by system and job; tokens per GPU-hour from sacct; 24-hour jobs per budget block at the rule's rate, with the sacct rate as a conservative bound | report; job plan |
| power | `power.py` (other engineer) | MDE for H1 from the measured noise | 2 more baskets above 0.30 pp/month |

`report.py` builds `REPORT.md`. Each module can also run alone:

```
python3 -m research.step0.<module> --campaign C --out OUT [options]
python3 -m research.step0.report OUT [--campaign C]
```

Module options: `divergence --stage1 DIR --logs DIR`, `protocol_cost --sacct FILE`,
`regime_evidence --exclude_runs RUN... --info_lag 1 --boot B --perm P`,
`ladder|memory_mechanism|lesson_backtest --exclude_runs RUN... --integrity FILE`,
`same_state_noise --integrity FILE`, `power --from DIR`.

Run selection from 0.1 (gates.md 0.1). `ladder`, `memory_mechanism`,
`lesson_backtest` and `same_state_noise` read the run verdicts from
`OUT/0.1_integrity.json` (the driver runs integrity first; `--integrity FILE`
points elsewhere) through `ladder.select_runs`: a run with verdict `exclude`
leaves the primary numbers; a run kept but flagged (`keep_flagged`, or
`unverifiable`, which also gets a "read by hand" sentence) stays in, and the
analysis is repeated without it and shown alongside (`gate.outcome.alongside`
with `runs`, `without`, the alongside outcome and decisions, and
`decisions_differ`; the decision text says whether the alongside decision is
the same). Without a 0.1 output, runs that saved a `git_diff` patch count as
flagged. An explicit `--exclude_runs` drops those runs, shows nothing
alongside and suffixes the id (for example `0.4_ladder_excl_run1`).
`regime_evidence` is run by the driver in three variants instead (see below).
`power` picks the primary 0.6 variant from the same 0.1 verdicts.

Missing values. `research.common.stats` refuses NaN and infinite inputs. Every
caller here drops non-finite values first (a missing price or cell) and
reports how many it dropped (`n_dropped_nonfinite`).

`divergence --stage1 DIR` reads the layout `run_stage1.sh JOB=determinism`
writes: one cell per directory, `DIR/determinism/{A1,B1,A2,A3,B3,A4}/`, plus
`report.json` and `report_summary.json`. The stage1_pilot verdict is
`research.stage1.determinism_compare.pilot_summary` on `report.json` (or on
`compare_files` over the pairs A1/A2, A3/A4, A1/A3, B1/B3 when `report.json`
is missing); `report_summary.json` is used only when that module cannot be
imported. `*.stale.*` directories are ignored. The gate reads A3 vs A4 (the
same cell twice with prefix caching off): bit-identical means a campaign may
start with `--no-enable-prefix-caching`; not bit-identical means the 0.3
duplicate-BASE branch. A directory under `determinism/` that itself holds two
or more cells (an older layout) gets the built-in bit-identity test.
`run_step0.sh` passes `--boot 1999 --perm 2000` to `regime_evidence` when it
accepts them, and runs its two variants into a staging directory, then moves
their files into `OUT` with the suffixes `_excl_run1` and `_lag1` (unless the
module already put the variant in the name). The JSON's `check` is set to the
new id and `variant_of` keeps the original.

## Output convention (every module)

`OUT/<id>.json`:

```
{"check": "<id>", "title": "...",
 "gate": {"rule": "<quoted from gates.md>", "outcome": {...measured values...},
          "decision": "<what the rule says now, or 'not applicable: ...'>"},
 "results": {"campaign": "<abs path>", ...full numbers...}}
```

and `OUT/<id>.md`, a summary of at most about 60 lines. A module that cannot
run part of its analysis names the missing pieces in its JSON instead of
crashing. `run_step0.sh` writes each module's console output to
`OUT/logs/<module>.log`, and to `OUT/errors/<module>.log` when it exits
non-zero; `REPORT.md` lists those.

`report.py` exports helpers any Step 0 module can use:

- `gate_rule(check_id)`: the quoted rule (the `>` lines under `## <id>` in
  gates.md; a variant id such as `0.6_regimes_lag1` falls back to `0.6_regimes`).
- `load_gates()`, `gates_info()` (sha256, commit, whether the working copy
  matches it), `amendments()`.
- `write_check(out, id, title, outcome, decision, results, md_lines)`: writes
  both files with the rule taken from gates.md, NaN and numpy values made JSON-safe.
- `list_cells_safe(campaign, problems, **filters)`: `campaign.list_cells`, but a
  cell directory it cannot read (for example two results files and no default
  one) is named in `problems` instead of stopping the module.
- `jsonable(obj)`, `fnum(x, nd)`, `md_table(headers, rows)`.

The report marks with (*) any check whose `gate.rule` is not a verbatim quote
of its gates.md rule, and marks FAILED any check whose module has an
`errors/<module>.log` (`failed_modules`). It states the primary 0.6 variant
(all runs, `_excl_run1` when 0.1 excludes run 1, or undetermined when 0.1
could not apply its rule to run 1) and lists every sub-decision that differs
between a check and its variants (`decision_parts` splits a decision into
"Label: ...: action" parts and compares the actions).

## Definitions used by the modules in this package

- Units: weights in percent, keyed by anonymous label plus CASH (ReAct
  `target_allocations` are keyed by ticker and converted with the run's
  ASSET_ORDER). Returns in pp. Fee 0.15% of value times turnover, cash excluded.
- One-month net return at a state: `campaign.net_return(target, pre_weights,
  period_returns(d_k, d_k+1))`, with d_k+1 the engine's next decision date
  (from the trading calendar, not from the cell's next logged decision); the
  last decision is held to the last trading day.
- 0.1: run code is the eight ace_harness files of the rule and any `.py` file
  directly in `ReAct/`; a `.py` file deeper in `ReAct/` is other code, read by
  hand. Every path a diff header names (both sides, rename and copy lines) is
  classified. git_dirty is counted per `env.SLURM_JOB_ID`; a job with dirty
  manifests and no `git_diff_<job>.patch` makes the run unverifiable, even
  when another job's patch is harmless. ReAct cells record neither, so they
  are covered only through the run's patches. The decision names every other
  file a kept run's patches touch.
- 0.2: an equal-weight month has equity spread < 0.01 pp and CASH < 0.01 pp; a
  Solver fallback is a proposal within 1e-4 pp of 100/N (the logs cannot tell
  the fallback from a genuine 100/N answer).
- 0.3: inputs are the state the prompts show (value to the cent, weights to
  0.1 pp, the `info_*` fields at lag 1), the memory shown (`playbook_snapshot`
  when logged; for 2024 logs, memory size, added and rewritten ids and the
  Reflector's token counts as proxies), the previous round's feedback (the
  logged 300-character prefix unless `feedback_full` exists) and the price data
  hash. Per-role token counts (calls, prompt, completion) fingerprint the
  requests the decision log does not record. Stop rules (fewer rounds, skipped
  terminal review), the REMO and AUTOGOV storage rules and AUTOGOV's freeze are
  by design: not divergences, but the histories differ afterwards. An executed
  difference is by design only when the stop rules changed the submitted
  proposal (a different `governance.submitted_round`, or a round only one cell
  ran); otherwise executed is compared normally, with the risk params as an
  input. The slow loop (Reflector) reads the memory the previous month left,
  so its input memory counts as identical while every earlier month matched.
  ADAP records without `governance.n_visible` make the ADAP pair undetermined.
  vLLM logs are read only up to the first served request; the version and
  `enable_prefix_caching` value are extracted explicitly.
- 0.7: rounds without `harnessed` are replayed with ConvictionHarness on the
  ace snapshot; the JSON reports the replay error on rounds that were logged.
  Cells whose manifest status is not `complete` are included (each logged
  state is a valid one-month measurement) and named in the notes, the outcome
  and the decision. Runs follow the 0.1 verdicts as described above: the
  rule's "every run" means every run 0.1 keeps, because 0.1 covers all 2024
  inference.
- 0.8: LLM time is `finished_utc - started_utc` of each ace cell; ReAct cells
  record no tokens, so job-level rates count ace tokens only. The job plan
  uses ace tokens per hour of LLM time, as the rule says (a campaign job
  serves one cell at a time). With sacct, a second plan at tokens per
  GPU-hour (jobs = tokens / (rate x GPUs per job x 24)) is a conservative
  bound: sacct time also covers vLLM startup and the ReAct cells. The rate was
  measured with the campaign's prefix-caching setting.

## Tests

```
python3 -m research.tests.test_step0_a [--fixture DIR]
```

Builds the fixture campaign (`research.common.fixture`) in a temporary
directory, runs every module here and `run_step0.sh` on it, and checks the
JSON schema, the planted features (REACT equal-weight months, HARNESS H(EW)
months, the run-1 patch touching no run code, a run-code rename, a dirty job
without its own patch), planted nondeterminism (including a slow-loop reply),
the Stage 1 pilot in the run_stage1.sh layout, the gate thresholds, H(EW)
against the real engine at lag 0 and 1, holding periods of a cell that
stopped early, throughput arithmetic, sacct parsing, that REPORT.md lists
every produced check, that a rerun into the same OUT_DIR cannot report a
stale decision, and that the driver works as an sbatch spool copy with
relative paths.
