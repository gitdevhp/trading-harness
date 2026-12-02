# research/step0

Step 0 of the research plan (`research/docs/plan_full.md`, section 3): cheap
checks on the logs the 2024 campaign already wrote. CPU only. No LLM call, no
GPU, no network. Every check applies a decision rule that was written down in
`gates.md` before any output existed.

## Order of work

1. Commit `research/step0/gates.md` and note its hash and time:
   `git log -1 --format='%H %cI' -- research/step0/gates.md`.
   The rules may not change after outputs exist; a change is a dated, disclosed
   amendment at the end of the file.
2. Run everything:

   ```
   bash research/step0/run_step0.sh CAMPAIGN_DIR [OUT_DIR] [STAGE1_DIR]
   ```

   `OUT_DIR` defaults to `CAMPAIGN_DIR/../step0_report`. The script works from
   any directory (it changes to the repository root itself), runs every module
   that exists, keeps going when one fails, writes `OUT_DIR/REPORT.md` and
   prints its path. It warns when `gates.md` is not committed or has changed
   since its commit; `STRICT_GATES=1` makes that an error.
3. Read `OUT_DIR/REPORT.md`: header, gate-outcome table, one section per check,
   then the checks that failed to run.

On the cluster (the venv has numpy and pandas; scipy is optional, statsmodels
is not needed):

```
cd ~/trading-harness
sacct -j <job ids> --format=JobID,Elapsed,Start,End --parsable2 > campaign_2024/sacct.txt
PYTHON=ReAct/venv/bin/python LOG_DIR=$PWD/log bash research/step0/run_step0.sh $PWD/campaign_2024
```

Environment variables: `PYTHON` (default `python3`), `SACCT` (sacct output;
default `CAMPAIGN_DIR/sacct.txt` when it exists), `LOG_DIR` (SLURM and vLLM
logs; default `<repo>/log` when it exists), `STRICT_GATES=1`.

## Checks

| id | module | what it measures | gate (gates.md) |
|---|---|---|---|
| 0.1_integrity | `integrity.py` | files and lines each `git_diff_<job>.patch` changes; RUN_CONFIG, COMMIT and manifest commits; price_cache.sha256 against the files; asset order and run-1 label positions | exclude a run whose patch touches run code |
| 0.2_fallbacks | `fallback_audit.py` | REACT and QWEN equal-weight months; HARNESS months within 0.5 pp L1 of `react_apply(EW)` on its own snapshot; ace critic parse failures, Solver 100/N proposals, truncated and unparsed replies by role | REACT relabel at >= 90%; HARNESS partly H(EW) above 20% |
| 0.3_determinism | `divergence.py` | first divergence of debater vs debater_stop, remo vs autogov, adap vs debater_stop (before memory is shown), memlog vs memory; inputs and history at that point; request logs when present; jobs, hosts, vLLM flags; Stage 1 pilots | prefix caching off and a pilot, or a duplicate BASE twin |
| 0.4_ladder | `ladder.py` (other engineer) | OVERLAY, SELECTION, DEBATE; lambda sweep | framing of HARNESS; substitution |
| 0.5_memory | `memory_mechanism.py` (other engineer) | memory gap split; ADAP exposure; critic; truncations; confirmation rate | de-risking vs selection; Study 2 motivation; max_tokens |
| 0.5b_lesson_backtest | `lesson_backtest.py` (other engineer) | final bullets as rules, pre-sample and 2024 | "no new information" |
| 0.6_regimes, _excl_run1, _lag1 | `regime_evidence.py` (other engineer) | pairs, regimes, placebo, noise, position bias, in three variants | inference method; moderator sign; run-1 effect |
| 0.7_same_state_noise | `same_state_noise.py` | one-month net return of each round's harnessed proposal at the same state; sigma_shadow = SD of round 1 minus round 2 | 2 extra streams above 1.4 pp/month |
| 0.8_protocol_cost | `protocol_cost.py` | EW and H(EW) at info lag 0 and 1 per universe; tokens per hour by system and job; tokens per GPU-hour from sacct; 24-hour jobs per budget block | report; job plan |
| power | `power.py` (other engineer) | MDE for H1 from the measured noise | 2 more baskets above 0.30 pp/month |

`report.py` builds `REPORT.md`. Each module can also run alone:

```
python3 -m research.step0.<module> --campaign C --out OUT [options]
python3 -m research.step0.report OUT [--campaign C]
```

Module options: `divergence --stage1 DIR --logs DIR`, `protocol_cost --sacct FILE`.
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
of its gates.md rule. It states the primary 0.6 variant (all runs, or
`_excl_run1` when 0.1 excludes run 1) and lists every sub-decision that
differs between a check and its variants (`decision_parts` splits a decision
into "Label: ...: action" parts and compares the actions).

## Definitions used by the modules in this package

- Units: weights in percent, keyed by anonymous label plus CASH (ReAct
  `target_allocations` are keyed by ticker and converted with the run's
  ASSET_ORDER). Returns in pp. Fee 0.15% of value times turnover, cash excluded.
- One-month net return at a state: `campaign.net_return(target, pre_weights,
  period_returns(d_k, d_k+1))`; the last decision is held to the last trading
  day.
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
  by design: not divergences, but the histories differ afterwards.
- 0.7: rounds without `harnessed` are replayed with ConvictionHarness on the
  ace snapshot; the JSON reports the replay error on rounds that were logged.
- 0.8: LLM time is `finished_utc - started_utc` of each ace cell; ReAct cells
  record no tokens, so job-level rates count ace tokens only.

## Tests

```
python3 -m research.tests.test_step0_a [--fixture DIR]
```

Builds the fixture campaign (`research.common.fixture`) in a temporary
directory, runs every module here and `run_step0.sh` on it, and checks the
JSON schema, the planted features (REACT equal-weight months, HARNESS H(EW)
months, the run-1 patch touching no run code), planted nondeterminism, the
gate thresholds, H(EW) against the real engine at lag 0 and 1, throughput
arithmetic, sacct parsing, and that REPORT.md lists every produced check.
