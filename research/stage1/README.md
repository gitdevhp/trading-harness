# Stage 1: GPU diagnostics on 2024

Stage 1 of the research plan (`research/docs/plan_full.md`, section 3). Everything here is exploratory: these are mechanism checks, and none of them selects a method. Temperature stays 0.0, and model, decoding, prompts and vLLM flags are the campaign's. The one server option is prefix caching, and the determinism pilot exists to decide it.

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
| determinism | mag7, run1 order, 2024-01-01..2024-06-30, every request logged. Server 1 (prefix caching on): A1 = intra, B1 = memory_only, A2 = intra. Server 2 (caching off): A3, B3, A4. Then `determinism_compare` on (A1,A2), (A3,A4), (A1,A3), (B1,B3) and `pilot-summary`. | `determinism/{A1,B1,A2,A3,B3,A4}/`, `determinism/report.md` |
| memlog | `run_monthly --systems memory_only --no_adaptive_risk --log_requests` with the campaign flags, every run and universe; then `compare_memlog` | `runK/<u>/memlog/`, `memlog_compare.md` |
| base | the same with `--systems baseline`; then `summarize_base` | `runK/<u>/base/`, `base_summary.md` |
| shadows | `shadows`, then `analyze_shadows` (needs every requested memlog cell finished) | `shadows/`, `shadows/analysis.md` |
| study2 | `research.study2.run_study2 --dry_run`, the run, `analyze_study2` (PREREG.md must be committed and unchanged) | `study2/` |

Jobs always run in the order of this table, whatever order `JOB` lists them in. What the script checks before it starts a server:

- Uncommitted changes to tracked files stop the job (`REQUIRE_CLEAN=1`, the default).
- `OUT_ROOT/RUN_CONFIG` holds the commit, model, max_tokens, prefix caching setting, window and campaign path for memlog, base, shadows and study2. The pilot keeps its own `determinism/RUN_CONFIG`, because it runs both caching settings and its result may decide `PREFIX_CACHING` for the later jobs. A job with a different config refuses to start.
- Each run's `ASSET_ORDER` is rebuilt with `python -m ace_harness.universes <u> --seed N` for every universe the campaign's file lists. It must equal `CAMPAIGN/runK/ASSET_ORDER` byte for byte. `runK/RUN_CONFIG` in the campaign must carry the same label seed. Seeds map to runs as in campaign_2024: 0 to run1, N to runN.
- `CAMPAIGN/price_cache` is copied once into `OUT_ROOT/price_cache` and checked against every `CAMPAIGN/runK/price_cache.sha256` present (byte comparison when there is none). Every needed `ace__<T>__2023-01-01__2025-01-01.pkl` must exist, because the job never downloads. `ACE_PRICE_CACHE` points at the copy. The campaign directory is only read.
- `PREFIX_CACHING=off` (and the pilot's second server) uses the flag found in `vllm serve --help=all` / `--help` (`--no-enable-prefix-caching`). The job stops if the installed vLLM lists none.
- After a server starts, its log must report the requested `enable_prefix_caching` value (the job stops on a contradiction and warns when the log does not say). The served model must be the campaign's. When a server stops, its prefix-cache counters from `/metrics` are saved to `vllm_metrics_*.txt`.
- A finished cell from a different setup (other system, RiskTuner on, info_lag > 0, other max_tokens, no request log) stops the job. Unfinished cells are rerun from scratch, and finished ones are skipped. If any cell of a pilot server group is unfinished, the whole group of three is moved aside (`<cell>.stale.<time>`) and rerun, so the three always share one server.

Variables: `JOB`, `CAMPAIGN` (default `${ROOT_DIR}/campaign_2024`), `OUT_ROOT` (default `${ROOT_DIR}/stage1_2024`), `PREFIX_CACHING=on|off`, `REQUIRE_CLEAN=1|0`, `UNIVERSES`, `LABEL_SEEDS` (default `0 2 3`), `MAX_TOKENS` (800), `DRY_RUN`, `ROOT_DIR` (default the cluster checkout), `PYTHON` (default `python`).

## Modules

### `shadows.py`: open-loop memory shadows

```
python3 -m research.stage1.shadows --stage1 OUT_ROOT --out OUT_ROOT/shadows
    [--runs run1 ...] [--universes mag7 ...] [--price_cache DIR] [--limit K]
```

For every decision of every memlog cell, the Solver is asked again at the logged state with three memory texts:

- **none**: `playbook_text=None`, so there is no memory block, as BASE sees it.
- **real**: the logged `playbook_snapshot`.
- **placebo**: the snapshot logged at the same date, in the same run, by a donor universe, cut at a bullet boundary to at most the real snapshot's length. The donor is the next universe in the fixed rotation tech18, mag7, balanced15, sp30, diversified40, volatile25 (wrapping round) that has a usable same-date snapshot. When no donor bullet fits, the first donor's first bullet is used and the row says `length_ok=false` (rule `over_length`). When the real snapshot is the empty-memory line, the placebo is that same line. Only a donor record with exactly the decision's date is ever read, so no donor snapshot dated after t can enter.

Construction follows `run_monthly.run_system`. The universe is `run_monthly.build_universe(ASSET_ORDER tickers, start, end)` on the snapshot, and its `anon_map` and `data_hash` must equal the cell manifest's. The Solver is built with `include_screener_tool=True, fallback_mode="equal_weight", max_tokens=<manifest, 800>, truncate_context=False, prompt_style="monthly"`. `portfolio_state` comes from the record (`portfolio_value`, `allocations_pct = pre_weights`, `cash_pct = pre_weights["CASH"]`, `cash = value * cash_pct / 100`; the `info_*` fields at info_lag 1). The harness is `ConvictionHarness(universe, params=risk_params)`, and replaying the logged `pre_harness` through it must give the logged executed weights. Each proposal is harnessed at t and held to the next decision date, with the last decision held to the last trading day. The return is net of the fee on the turnover from the logged pre-trade weights. Shadows are never executed.

The real variant records `reproduces_pre_harness` (exact equality with the logged proposal) and `pre_harness_l1`. When the memlog cell has a request log, it also records whether its Solver requests and replies equal the logged ones by hash. When two variants have the same text, the second reuses the first's result (`reused_from`) without a new call.

Outputs: `OUT/<run>/<universe>.jsonl` (one row per decision and variant; resumable: finished rows are skipped after their memory-text hash is checked, and an unfinished last line is dropped), `OUT/<run>/<universe>_requests.jsonl` (request log of the shadow calls, appended per session), `OUT/<run>/<universe>.cell.json` (inputs, hashes, checks) and `OUT/manifest.json` (sessions). Returns are decimals. Weights are percent keyed by anonymous label plus CASH.

Public helpers: `bullet_cuts`, `n_bullets`, `has_bullets`, `truncate_at_bullet`, `rotation_for`, `build_placebo(real_text, date, donors)`, `donor_snapshots(cells)`, `load_memlog`, `build_cell_universe`, `make_solver`, `decision_state`, `run_cell`, `run`, `EMPTY_MEMORY_LINE`.

### `analyze_shadows.py`: presence vs content (exploratory)

```
python3 -m research.stage1.analyze_shadows OUT_ROOT/shadows [--boot 9999] [--seed 0]
```

Per decision, in percentage points of one-month net return: presence = r(placebo) - r(none), content = r(real) - r(placebo), total = r(real) - r(none). These are reported pooled, per universe and per run, on the decisions whose real snapshot holds at least one bullet. Each gets the mean, sd, CR1 se and the restricted wild cluster bootstrap p value and CI (`research.common.stats.wild_cluster_bootstrap_mean`, Webb weights), with clusters = decision month. The first decision (empty-memory line vs no block) is reported separately, clustered by universe because every first decision is in February. Also reported: the real variant's reproduction rate, L1 and request and reply matches; r(real) - r(logged), a measure of serving noise on the same prompt; how the placebos were built; and two sensitivity sets (placebo met the length rule; real variant reproduced the log). With fewer than 4 clusters only the mean and sd are given. Writes `analysis.json` and `analysis.md`.

### `determinism_compare.py`: call-by-call request logs

```
python3 -m research.stage1.determinism_compare A B [--label TEXT] [--out FILE.md] [--append]
python3 -m research.stage1.determinism_compare pilot-summary FILE.md
python3 -m research.stage1.determinism_compare derive-snapshot --src DIR --dst DIR --tickers ... --start S --end E
```

A and B are `*_requests.jsonl` files or cell directories holding exactly one. Calls are compared by position. The report gives the first call whose request hash matches and whose reply differs (nondeterminism), the first call whose request differs (the histories diverged), the counts, and the decision dates of those calls (from `tokens.calls` in the `decisions.jsonl` next to the log). It also gives the first decision with different executed weights and both final NAVs. The verdict is one of IDENTICAL, NONDETERMINISTIC (a reply changed before any request did), INPUTS DIFFER (a request changed although every earlier call matched), PREFIX or EMPTY.

`pilot-summary` applies the Step 0.3 rule to the pairs labelled "A1 vs A2" (on) and "A3 vs A4" (off). A pair passes when it is bit-identical in the sense of `research/step0/gates.md` (stage1_pilot): identical request and reply hashes for every call, identical executed weights in every decision, and identical daily NAV (`bit_identical()`). Off passes and on does not: serve new runs with prefix caching off. Both pass: both settings reproduce. Off does not pass: the pilot fails, so add a duplicate BASE cell to every study and report its gap as the noise floor. The gate names the same BASE cell twice; the Stage 1 job uses intra cells, which send both Solver and critic requests, and the report says so.

`derive-snapshot` writes the price files of a shorter window, cut from the full-year frames (rows before the shorter window's download end, so the same values). It never downloads, and it refuses an existing file that differs from the cut. The pilot uses it for 2024-01-01..2024-06-30.

Functions: `compare(a_records, b_records, dates_a=None, dates_b=None)`, `compare_files(a, b, label=None)`, `verdict`, `read_log`, `resolve_log`, `call_dates`, `compare_decisions`, `to_markdown`, `write_report`, `pilot_summary(results)`, `write_pilot_summary`, `derive_snapshot`.

### `compare_memlog.py`: does the logged rerun reproduce the campaign?

```
python3 -m research.stage1.compare_memlog --stage1 OUT_ROOT --campaign CAMPAIGN [--runs ...] [--universes ...] [--out FILE.md]
```

For each memlog cell and its campaign memory cell, it reports the following:

- months with identical executed weights and identical pre-harness proposals (exact equality);
- the first divergence date and the L1 distance there;
- the final NAVs, the total return difference in pp and the largest daily NAV gap;
- whether the final playbook text is identical;
- the LLM call counts, the price data hash, and any differing settings.

Cell status is `identical`, `diverged`, `incomplete` or `no_campaign`. The overall verdict is REPRODUCED ("logging and serving reproduce the campaign"), NOT REPRODUCED, INCOMPLETE or NO DATA. Default output `OUT_ROOT/memlog_compare.md` plus `.json`.

### `summarize_base.py`: BASE next to HARNESS (numbers only)

```
python3 -m research.stage1.summarize_base --stage1 OUT_ROOT --campaign CAMPAIGN [--runs ...] [--universes ...] [--out FILE.md]
```

For each BASE cell and the campaign's HARNESS cell (ReAct/yesharnessgpt.py) of the same run and universe, it reports total return, annualised volatility, Sharpe and max drawdown with the definitions of `ace_harness.make_table.raw_metrics`, then BASE minus HARNESS. It also gives means over universes per run and over all runs, using only pairs where both cells exist, plus BASE's calls and tokens. The script makes no claims; the plan's rule about the comparison row is applied by a person. Default output `OUT_ROOT/base_summary.md` plus `.json`.

## Tests

```
python3 -m research.tests.test_stage1
```

About 40 s, no GPU, network or real prices. The test builds a fixture campaign (`research.common.fixture`) and a Stage 1 tree whose memlog cells are the campaign's memory cells copied in. Run1 uses the fixture's logged memlog cells, which carry a request log. The LLM is `golden_util.HashChat` behind the real `llm_client.chat`. It covers:

- shadows end to end: the real variant reproduces every logged proposal, return and request hash, and the return arithmetic is recomputed independently;
- resume, a partial last line, a changed memory text, `--limit`, the anon_map guard and the playbook_snapshot guard;
- the placebo rule, including a poisoned-future check: replacing or removing every donor snapshot dated after t never changes the placebo;
- the analysis identities;
- `determinism_compare` on synthetic logs (identical, nondeterministic, inputs differ, prefix) and on real intra backtests with request logs;
- `derive-snapshot`;
- `compare_memlog` identical and perturbed;
- `summarize_base` against `make_table`;
- `bash -n run_stage1.sh` and `DRY_RUN=1` runs for every JOB on a stand-in checkout and campaign. The dry runs must print the expected commands and write nothing, and each refusal path must stop the job.

## Known limits

- Nothing here has run on the cluster or on real campaign files yet. Expect small fixes on first use: older cells may lack fields, and the vLLM help and log formats depend on the installed version.
- The placebo can be longer than the real snapshot when no donor bullet fits (rule `over_length`, `length_ok=false`). The analysis reports a sensitivity set without those decisions.
- When a memlog cell has no request log, the shadows cannot check request hashes against it. They still check the proposal against the logged `pre_harness`.
- The pilot's shorter window is cut from the full-year snapshot, so its frames are not what a fresh download for that window would give. That does not matter for a comparison of runs on the same frames.
