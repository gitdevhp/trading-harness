# Stage 1: GPU diagnostics on 2024

Stage 1 of the research plan (`research/docs/plan_full.md`, section 3). Everything here is exploratory: these are mechanism checks, and none of them selects a method. Temperature stays 0.0, and model, decoding, prompts and vLLM flags are the campaign's. The one server option is prefix caching. Gate 0.3_determinism (Step 0) decides whether new runs use `--no-enable-prefix-caching`; the determinism pilot is gate stage1_pilot, the precondition for any campaign that does.

Run modules from the repo root with `python3 -m research.stage1.<module>`. They need numpy and pandas only (`research.common.stats` uses scipy when it is installed and has a fallback when it is not).

## The job driver: `run_stage1.sh` (repo root)

One SLURM script runs every Stage 1 job. Its header has the full usage block: variables, chaining, cost estimates and outputs. In short:

```
C=$PWD/campaign_2024; O=$PWD/stage1_2024
j1=$(JOB=determinism CAMPAIGN=$C OUT_ROOT=$O sbatch --parsable run_stage1.sh)
j2=$(JOB=memlog CAMPAIGN=$C OUT_ROOT=$O sbatch --parsable --dependency=afterany:${j1%%;*} run_stage1.sh)
j3=$(JOB=base CAMPAIGN=$C OUT_ROOT=$O sbatch --parsable --dependency=afterany:${j2%%;*} run_stage1.sh)
j4=$(JOB=shadows CAMPAIGN=$C OUT_ROOT=$O sbatch --parsable --dependency=afterany:${j3%%;*} run_stage1.sh)
JOB=study2 CAMPAIGN=$C OUT_ROOT=$O sbatch --dependency=afterany:${j4%%;*} run_stage1.sh
```

Every job serves vLLM on port 8000, so chain them and never run two at once. `DRY_RUN=1 JOB="determinism memlog base shadows study2" bash run_stage1.sh` runs every check and prints every command and vLLM command line without starting or writing anything.

| JOB | What it runs | Output (under OUT_ROOT) |
|---|---|---|
| determinism | mag7, run1 order, 2024-01-01..2024-06-30, every request logged. Server 1 (prefix caching on): A1 = intra, B1 = memory_only, A2 = intra. Server 2 (caching off): A3, B3, A4. Then `determinism_compare` on (A1,A2), (A3,A4), (A1,A3), (B1,B3) and `pilot-summary` (gate stage1_pilot: A3 vs A4). | `determinism/{A1,B1,A2,A3,B3,A4}/`, `determinism/report.md`, `determinism/report_summary.json` |
| memlog | `run_monthly --systems memory_only --no_adaptive_risk --log_requests` with the campaign flags, every run and universe; then `compare_memlog` | `runK/<u>/memlog/`, `memlog_compare.md` |
| base | the same with `--systems baseline`; then `summarize_base` (with gate stage1_base) | `runK/<u>/base/`, `base_summary.md` |
| shadows | `shadows`, then `analyze_shadows` (needs every requested memlog cell finished) | `shadows/`, `shadows/analysis.md` |
| study2 | the registration check, `research.study2.run_study2 --dry_run` before any server starts, the run, `analyze_study2` | `study2/` |

Jobs always run in the order of this table, whatever order `JOB` lists them in. What the script checks before it starts a server:

- Uncommitted changes to tracked files stop the job (`REQUIRE_CLEAN=1`, the default).
- `OUT_ROOT/RUN_CONFIG`: its first line holds the commit, model, max_tokens, window and campaign path shared by memlog, base, shadows and study2. Then each job has its own line `prefix_caching.<job>=on|off`. A job that resumes its own outputs with another prefix-caching setting is refused; other jobs may use another setting, so memlog served with caching on and shadows served with it off can share one OUT_ROOT. The pilot keeps its own `determinism/RUN_CONFIG` (`prefix_caching=on_then_off`). A different shared line refuses the job: use a new OUT_ROOT.
- These files, `runK/RUN_CONFIG` and `runK/ASSET_ORDER` are written only after every pre-flight check and the server's checks have passed, just before the first cell or step runs. A job that stops early locks nothing.
- Each run's `ASSET_ORDER` is rebuilt with `python -m ace_harness.universes <u> --seed N` for every universe the campaign's file lists. It must equal `CAMPAIGN/runK/ASSET_ORDER` byte for byte. `runK/RUN_CONFIG` in the campaign must carry the same label seed. Seeds map to runs as in campaign_2024: 0 to run1, N to runN.
- `CAMPAIGN/price_cache` is copied once into `OUT_ROOT/price_cache` and checked against every `CAMPAIGN/runK/price_cache.sha256` present (byte comparison when there is none). Every needed `ace__<T>__2023-01-01__2025-01-01.pkl` must exist, because the job never downloads. `ACE_PRICE_CACHE` points at the copy. The campaign directory is only read.
- Serving software: `HF_HOME` is always `$HOME/hf_cache`, as in `run_run1_refresh.sh` (`STAGE1_HF_HOME` overrides it for the tests only). The weights snapshot (`refs/main`) and the vLLM version (`vllm --version`) are compared with `model_snapshot=` and `vllm==` in `CAMPAIGN/runK/ENV_*.txt`. A difference stops memlog, a rerun of the campaign's cells, unless `ALLOW_ENV_MISMATCH=1`; for the other jobs it is a warning. Both values and the outcome go into `ENV_<job>.txt`.
- A vLLM older than 0.8 (the V0 engine, whose default is prefix caching off) stops any job that would ask a server for caching on.
- `PREFIX_CACHING=off` (and the pilot's second server) uses the flag found in `vllm serve --help=all` / `--help` (`--no-enable-prefix-caching`). The job stops if the installed vLLM lists none.
- `PREFIX_CACHING=off` for memlog, base, shadows or study2 also needs a passed stage1_pilot: `PILOT_SUMMARY` (default `OUT_ROOT/determinism/report_summary.json`) must say `"gate": "pass"`. When the pilot runs in the same job, this is checked after it, before the shared server starts. memlog with caching off gets a warning, because it is then not served as the campaign was.
- study2: the annotated tag `study2-prereg` must exist, HEAD must contain it, and `research/study2/PREREG.md` must equal the tagged text with no uncommitted changes (as `research/study2/run_study2.sh`). The prompt dry run then runs before any server, and its prompt set must be the registered one.
- After a server starts, its log must report the requested `enable_prefix_caching` value (the job stops on a contradiction and warns when the log does not say). The served model must be the campaign's. When a server stops, its prefix-cache counters from `/metrics` are saved to `vllm_metrics_*.txt`.
- A finished cell from a different setup (other system, RiskTuner on, info_lag > 0, other max_tokens, no request log) stops the job. Unfinished cells are rerun from scratch, and finished ones are skipped. If any cell of a pilot server group is unfinished, the whole group of three is moved aside (`<cell>.stale.<time>`) and rerun, so the three always share one server.

Variables: `JOB`, `CAMPAIGN` (default `${ROOT_DIR}/campaign_2024`), `OUT_ROOT` (default `${ROOT_DIR}/stage1_2024`), `PREFIX_CACHING=on|off`, `REQUIRE_CLEAN=1|0`, `UNIVERSES`, `LABEL_SEEDS` (default `0 2 3`), `MAX_TOKENS` (800), `DRY_RUN`, `PILOT_SUMMARY`, `ALLOW_ENV_MISMATCH=0|1`, `ROOT_DIR` (default the cluster checkout), `PYTHON` (default `python`).

## Modules

### `shadows.py`: open-loop memory shadows

```
python3 -m research.stage1.shadows --stage1 OUT_ROOT --out OUT_ROOT/shadows
    [--runs run1 ...] [--universes mag7 ...] [--price_cache DIR] [--limit K]
    [--prefix_caching on|off] [--vllm_log_prefix_caching VALUE]
```

For every decision of every memlog cell, the Solver is asked again at the logged state with three memory texts:

- **none**: `playbook_text=None`, so there is no memory block, as BASE sees it.
- **real**: the logged `playbook_snapshot`.
- **placebo**: the snapshot logged at the same date, in the same run, by a donor universe, cut at a bullet boundary to at most the real snapshot's length. The specified donor is the next universe in the fixed rotation tech18, mag7, balanced15, sp30, diversified40, volatile25 (wrapping round). When the real snapshot is the empty-memory line, the placebo is that same line. Only a donor record with exactly the decision's date is ever read, so no donor snapshot dated after t can enter.

Two construction deviations are recorded on the row and kept out of the primary analysis. When the next universe has no usable same-date bullet, the following universe is tried (`donor_rank > 1`). When no donor bullet fits, the first donor's first bullet is used (rule `over_length`, `length_ok=false`), which is longer than the real snapshot. With no same-date donor at all, the placebo is unavailable for that decision.

Construction follows `run_monthly.run_system`. The universe is `run_monthly.build_universe(ASSET_ORDER tickers, start, end)` on the snapshot, and its `anon_map` and `data_hash` must equal the cell manifest's. The Solver is built with `include_screener_tool=True, fallback_mode="equal_weight", max_tokens=<manifest, 800>, truncate_context=False, prompt_style="monthly"`. `portfolio_state` comes from the record (`portfolio_value`, `allocations_pct = pre_weights`, `cash_pct = pre_weights["CASH"]`, `cash = value * cash_pct / 100`; the `info_*` fields at info_lag 1). The harness is `ConvictionHarness(universe, params=risk_params)`, and replaying the logged `pre_harness` through it must give the logged executed weights. Each proposal is harnessed at t and held to the next decision date, with the last decision held to the last trading day. The return is net of the fee on the turnover from the logged pre-trade weights. Shadows are never executed.

The real variant records `reproduces_pre_harness` (exact equality with the logged proposal) and `pre_harness_l1`. When the memlog cell has a request log, it also records whether its Solver requests and replies equal the logged ones by hash. When two variants have the same text, the second reuses the first's result (`reused_from`) without a new call.

Serving: `--prefix_caching` (what the job asked vLLM for; `run_stage1.sh` passes `PREFIX_CACHING`) and `--vllm_log_prefix_caching` (what the vLLM startup log reported) go into `OUT/manifest.json`. A resume with a different `--prefix_caching` is refused, so the rows of one output directory come from one serving setting.

Outputs: `OUT/<run>/<universe>.jsonl` (one row per decision and variant; resumable: finished rows are skipped after their memory-text hash is checked, and an unfinished last line is dropped), `OUT/<run>/<universe>_requests.jsonl` (request log of the shadow calls, appended per session), `OUT/<run>/<universe>.cell.json` (inputs, hashes, checks) and `OUT/manifest.json` (sessions). Returns are decimals. Weights are percent keyed by anonymous label plus CASH.

Public helpers: `bullet_cuts`, `n_bullets`, `has_bullets`, `truncate_at_bullet`, `rotation_for`, `build_placebo(real_text, date, donors)`, `donor_snapshots(cells)`, `load_memlog`, `build_cell_universe`, `make_solver`, `decision_state`, `run_cell`, `check_serving`, `run`, `EMPTY_MEMORY_LINE`.

### `analyze_shadows.py`: presence vs content (exploratory)

```
python3 -m research.stage1.analyze_shadows OUT_ROOT/shadows [--boot 9999] [--seed 0]
```

Per decision, in percentage points of one-month net return: presence = r(placebo) - r(none), content = r(real) - r(placebo), total = r(real) - r(none).

The decision sets were fixed before any shadow output existed:

- **Primary** (pooled, per universe and per run): decisions whose real snapshot holds at least one bullet and whose placebo is the specified one: next universe in the rotation (`donor_rank` 1), same date, at most the real length (rule `same_date`, `length_ok`).
- **Sensitivity "every placebo"**: every decision with memory bullets and all three variants, later donors and over-length placebos included.
- **Sensitivity "reproduced"**: the primary set where the real variant reproduced the logged proposal.
- **First decision** (empty-memory line vs no block): reported separately, clustered by universe because every first decision is in February.

Each set gets the mean, sd, CR1 se and the restricted wild cluster bootstrap p value and CI (`research.common.stats.wild_cluster_bootstrap_mean`, Webb weights), with clusters = decision month. With fewer than 4 clusters only the mean and sd are given. Also reported: the real variant's reproduction rate, L1 and request and reply matches; r(real) - r(logged), a measure of serving noise on the same prompt; how the placebos were built and how many decisions fall outside the primary set, by reason; and, per cell, the decisions with all three variants, in the primary set and outside it. A rows file may end in one unfinished line, which is skipped and named in the report; an unparseable line anywhere else stops the analysis. Writes `analysis.json` and `analysis.md`.

### `determinism_compare.py`: call-by-call request logs

```
python3 -m research.stage1.determinism_compare A B [--label TEXT] [--out FILE.md] [--append]
python3 -m research.stage1.determinism_compare pilot-summary FILE.md
python3 -m research.stage1.determinism_compare derive-snapshot --src DIR --dst DIR --tickers ... --start S --end E
```

A and B are `*_requests.jsonl` files or cell directories holding exactly one. Calls are compared by position. The report gives the first call whose request hash matches and whose reply differs (nondeterminism), the first call whose request differs (the histories diverged), the counts, and the decision dates of those calls (from `tokens.calls` in the `decisions.jsonl` next to the log). It also gives the first decision with different executed weights, both final NAVs and whether the daily NAV is identical. The verdict is one of IDENTICAL, NONDETERMINISTIC (a reply changed before any request did), INPUTS DIFFER (a request changed although every earlier call matched), PREFIX or EMPTY.

`pilot-summary` reports gate stage1_pilot as registered in `research/step0/gates.md`, and quotes the rule with the file's SHA-256. Only "A3 vs A4" (the same intra cell twice on one server with prefix caching off) enters the gate. It passes when that pair is bit-identical (`bit_identical()`: identical request and reply hashes for every call, identical executed weights in every decision, identical daily NAV). Then a campaign may run with `--no-enable-prefix-caching`. If not, do not start that campaign and take the 0.3 branch for identical-history divergence (a duplicate BASE cell in every study, its gap reported as the noise floor). "A1 vs A2", "A1 vs A3" and "B1 vs B3" are information only. The pilot does not choose the caching setting for new runs: gate 0.3 does. `report_summary.json` holds the code (`off_only`, `both` and `off_alone` all pass; `fails`; `incomplete`), the gate outcome (`pass`, `fail` or `incomplete`), the lines and the quoted rule. `research/step0/divergence.py` reads the same codes.

`derive-snapshot` writes the price files of a shorter window, cut from the full-year frames (rows before the shorter window's download end, so the same values). It never downloads, and it refuses an existing file that differs from the cut. The pilot uses it for 2024-01-01..2024-06-30.

Functions: `compare(a_records, b_records, dates_a=None, dates_b=None)`, `compare_files(a, b, label=None)`, `verdict`, `read_log`, `resolve_log`, `call_dates`, `compare_decisions`, `to_markdown`, `write_report`, `bit_identical`, `pilot_summary(results)`, `write_pilot_summary`, `gate_rule(gate_id)`, `derive_snapshot`, `PILOT_GATE`.

### `compare_memlog.py`: does the logged rerun reproduce the campaign?

```
python3 -m research.stage1.compare_memlog --stage1 OUT_ROOT --campaign CAMPAIGN [--runs ...] [--universes ...] [--out FILE.md]
```

The pairs compared are the requested grid (`expected_grid`): `--runs` x `--universes`. Without `--runs` it takes every run of the campaign and of OUT_ROOT; without `--universes`, every universe in that run's ASSET_ORDER. A requested pair with no memlog directory is a row with status `missing`, never left out. For each memlog cell and its campaign memory cell, it reports the following:

- months with identical executed weights and identical pre-harness proposals (exact equality);
- the first divergence date and the L1 distance there;
- the final NAVs, the total return difference in pp and the largest daily NAV gap;
- whether the final playbook text is identical;
- the LLM call counts, the price data hash, and any differing settings.

Cell status is `identical`, `diverged`, `incomplete`, `missing` or `no_campaign`. The overall verdict is REPRODUCED ("logging and serving reproduce the campaign", every requested pair identical), NOT REPRODUCED, INCOMPLETE or NO DATA. Default output `OUT_ROOT/memlog_compare.md` plus `.json`.

### `summarize_base.py`: BASE next to HARNESS, and gate stage1_base

```
python3 -m research.stage1.summarize_base --stage1 OUT_ROOT --campaign CAMPAIGN [--runs ...] [--universes ...] [--out FILE.md]
```

For each requested (run, universe) (the same grid as `compare_memlog`), it puts the BASE cell next to the campaign's HARNESS cell (ReAct/yesharnessgpt.py). Both get total return, annualised volatility, Sharpe and max drawdown with the definitions of `ace_harness.make_table.raw_metrics`, then BASE minus HARNESS. It also gives means over universes per run and over all runs, using only pairs where both cells exist, plus BASE's calls and tokens.

Gate stage1_base is computed as registered in `research/step0/gates.md` (quoted in the report). With d = TR(BASE) - TR(HARNESS) and p = TR(HARNESS+DEBATER) - TR(DEBATER+STOP) per cell (the campaign's debater and debater_stop cells, total return in pp), BASE is within the noise when |mean(d)| <= 1.96 x SD(p, ddof 1) / sqrt(n). The report prints what the rule says for that outcome. It is "undetermined" when any requested cell lacks one of the four finished cells, or n < 2. It is given for every requested run and, when run1 is among them, without run1; gate 0.1_integrity in the Step 0 report says which is the 2024 inference set. Beyond the rule's own outcome the script makes no claims. Default output `OUT_ROOT/base_summary.md` plus `.json`.

## Tests

```
python3 -m research.tests.test_stage1
```

About 50 s, no GPU, network or real prices. The test builds a fixture campaign (`research.common.fixture`) and a Stage 1 tree whose memlog cells are the campaign's memory cells copied in. Run1 uses the fixture's logged memlog cells, which carry a request log. The LLM is `golden_util.HashChat` behind the real `llm_client.chat`. It covers:

- shadows end to end: the real variant reproduces every logged proposal, return and request hash, and the return arithmetic is recomputed independently;
- resume, a partial last line, a changed memory text, `--limit`, one serving setting per output directory, the anon_map guard and the playbook_snapshot guard;
- the placebo rule, including a poisoned-future check: replacing or removing every donor snapshot dated after t never changes the placebo;
- the analysis identities, the primary set (only specified placebos), the sensitivity sets, per-cell counts and the strict rows reader;
- `determinism_compare` on synthetic logs (identical, nondeterministic, inputs differ, prefix) and on real intra backtests with request logs; the pilot summary reads only A3 vs A4, quotes the gates.md rule and picks no caching setting;
- `derive-snapshot`;
- `compare_memlog` identical, perturbed, unfinished, and requested pairs without a memlog directory;
- `summarize_base` against `make_table`, and gate stage1_base recomputed by hand, with missing cells giving "undetermined";
- `bash -n run_stage1.sh` and `DRY_RUN=1` runs for every JOB on a stand-in checkout and campaign. The dry runs must print the expected commands and write nothing, configs must be written only after the checks and server checks, and 25 refusal paths must stop the job: among them the study2 tag, the stage1_pilot precondition, a per-job prefix-caching change, the weights and vLLM version against the campaign's ENV files, and vLLM before 0.8. One real (not dry) run stops in a pre-flight check and is shown to lock nothing.

## Known limits

- Nothing here has run on the cluster or on real campaign files yet. Expect small fixes on first use: older cells may lack fields, and the vLLM help, version and log formats depend on the installed version.
- The primary shadow set drops decisions whose placebo is not the specified one (a later donor, or over-length). They are mostly second decisions, where the real snapshot has one short bullet. The "every placebo" sensitivity row keeps them.
- When a memlog cell has no request log, the shadows cannot check request hashes against it. They still check the proposal against the logged `pre_harness`.
- The pilot's shorter window is cut from the full-year snapshot, so its frames are not what a fresh download for that window would give. That does not matter for a comparison of runs on the same frames.
- The vLLM default rule (before 0.8 means caching off) is a version heuristic. The startup-log check remains the final word on what a server serves.
