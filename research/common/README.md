# research/common

Shared code for the Step 0 analyses and the Stage 1 scripts: campaign
discovery and loaders, harness replays, small-cluster statistics, and a
fixture campaign for testing without the cluster.

Run everything from the repository root:

```
python3 -m research.common.fixture OUT_DIR      # build a fixture campaign (about 30 s)
python3 -m research.tests.test_common           # tests (about 75 s; --fixture DIR reuses one)
```

Dependencies: numpy and pandas only. scipy is never imported by this
package; the tests use it, when installed, to cross-check stats. Python 3.10+.

## Units

| Quantity | Unit | Keys |
|---|---|---|
| allocations, weights (`executed`, `pre_weights`, `pre_harness`, targets) | percent, 0..100 | anonymous labels `ASSET_A`... plus `CASH` |
| ReAct `target_allocations`, `harnessed_allocations` | percent | REAL tickers plus `CASH` (convert with `to_anon`) |
| returns (`period_returns`, `portfolio_return`, `net_return`) | decimal, 0.05 = +5% | labels |
| turnover | fraction of portfolio value, cash excluded | |
| fee | `FEE_RATE = 0.0015` of value times turnover | |
| `l1_pp` | percentage points | |

Anonymous labels are assigned by position in the ticker list (`ASSET_A` is
the first ticker of the run's `ASSET_ORDER` line), the same rule in
`ace_harness/market.py` and all three ReAct scripts. Runs 2 and 3 shuffle the
order, so the same label means a different ticker in different runs.

## Campaign layout this code expects

```
$C/price_cache/<source>__<TICKER>__<lo>__<hi>.pkl
$C/runK/ASSET_ORDER  RUN_CONFIG  COMMIT  RISK_TUNER  ENV_<job>.txt  price_cache.sha256  [git_diff_<job>.patch]
$C/runK/<universe>/<sysdir>/
    ace cells:   monthly_<system>_convictionriskharness_{results.json, decisions.jsonl, manifest.json,
                 tokens.json} [+ _playbook.txt, _evidence.json, _requests.jsonl]
    ReAct cells: <sysdir>_results_raw.json, PROVENANCE
```

Price files: source `ace` and `yesharnessgpt` download from start - 365 days,
`noharness` and `qwen_port` from start; every source ends at end + 1 day. For
2024: `ace__NVDA__2023-01-01__2025-01-01.pkl`,
`noharness__NVDA__2024-01-01__2025-01-01.pkl`. Each script cleaned its own
download, so a cell's prices must be read under its own source
(`price_source(sysdir)`); `universe_for_cell` does this.

## campaign.py

Tables

- `SYSDIRS[sysdir] -> SysDir(label, kind, system)`: kind `"ace"` or `"react"`;
  system is the `run_monthly --systems` value or the ReAct script file.
  qwen QWEN qwen_port.py; react REACT noharness.py; harness HARNESS
  yesharnessgpt.py; memory HARNESS+MEMORY memory_only; debater HARNESS+DEBATER
  intra; dual DUAL dual; adap ADAP adap_v2; remo REMO remo; autogov AUTOGOV
  autogov; debater_stop DEBATER+STOP debater_stop; base BASE baseline; memlog
  "HARNESS+MEMORY (logged rerun)" memory_only.
- `CAMPAIGN_SYSDIRS`, `STAGE1_SYSDIRS`, `ACE_SYSDIRS`, `REACT_SYSDIRS`, `UNIVERSE_ORDER` (sorting only).
- `TWINS[system] -> tuple of memoryless twins`: memory -> (base, harness);
  dual, remo, autogov -> (debater,); adap -> (debater_stop,).
- `PAIRS`: `Pair(name, a, b, kind)`, effect = a - b. kind `twin` (all TWINS),
  `placebo` (debater vs debater_stop), `determinism` (remo vs autogov),
  `rerun` (memlog vs memory).
- `REACT_SOURCES[script] -> price source`; `price_source(sysdir)`.

Runs

- `list_runs(campaign_dir) -> ["run1", "run2", ...]` in numeric order.
- `read_asset_order(run_dir) -> {universe: [tickers]}`.
- `read_run_config(run_dir) -> dict` (`label_seed` defaults to "0").
- `read_run(run_dir) -> dict`: name, path, asset_order, run_config,
  label_seed, commits (one dict per COMMIT line), env {job: text},
  patches {job: path}, price_sha256 {file: digest}, risk_tuner.
- `patch_files(patch_path) -> {file: [changed lines]}` (Step 0.1).

Cells

- `Cell`: campaign_dir, run, universe, sysdir, path, kind, label, system,
  price_source, tickers (from ASSET_ORDER), stem, files. ace `files` keys:
  results, decisions, manifest, tokens, playbook, evidence, requests,
  riskparams; react: results_raw, provenance (missing ones are None).
  `cell.key`, `cell.complete`, `cell.anon_map()`, `cell.load()`. If an ace
  cell holds several results files (e.g. a `_lag1` rerun next to the
  original), pass `tag=` (the output stem without `_results.json`).
- `list_cells(campaign_dir, runs=None, universes=None, sysdirs=None, tag=None) -> [Cell]`:
  every existing run/universe/sysdir directory with a known sysdir.
- `find_cell(cells, run, universe, sysdir)`.
- `load_ace_cell(cell) -> {cell, results, decisions, manifest, tokens, playbook, evidence}`.
- `load_react_cell(cell) -> {cell, summary, rebalances, daily_nav, provenance}`.
- `read_jsonl(path)`, `read_provenance(path)`, `cell_window(cell) -> (start, end)`.

Prices and universes (never download)

- `price_window(source, start, end) -> (lo, hi)` and
  `price_cache_path(cache_dir, source, ticker, start, end)`; start/end are the
  backtest dates. Tested against what `MarketUniverse.prefetch` and each
  script's `prefetch_data` actually request.
- `load_frames(cache_dir, tickers, source="ace", start, end) -> {TICKER: DataFrame}`;
  raises FileNotFoundError listing every missing file.
- `make_universe(tickers_in_order, frames, info_lag=0) -> MarketUniverse` with
  data_cache filled. info_lag goes to the constructor when it accepts it
  (checked with inspect), otherwise it is set as an attribute.
- `check_anon_map(universe, manifest)`: raises ValueError unless tickers,
  order and labels equal the manifest's.
- `universe_for_cell(cell, cache_dir=None, info_lag=None)`: the cell's
  universe under its own source and window; ace cells are checked against
  their manifest and default to the manifest's info_lag.

Allocation helpers

- `to_anon(alloc, anon_map)`, `to_tickers(alloc, anon_map)`.
- `equal_weight(assets) -> {a: 100/n, CASH: 0}` (before normalisation).
- `react_normalize(raw, assets)`: exact copy of the ReAct scripts'
  `normalize_allocations` (clip at 0, rescale to 100, round to 6 decimals).
- `is_equal_weight(alloc, assets, tol_pp=1e-4)`, `l1_pp(a, b, include_cash=True)`.

Calendar and returns (engine_monthly's rules)

- `decision_dates(universe, start, end)`: trading days whose calendar month
  differs from the previous trading day's (11 in 2024, Feb..Dec).
  `decision_dates_from_days(days)`, `trading_days(universe, start, end)`.
- `next_date(dates, d)`: first date strictly after d, or None.
- `holding_periods(universe, start, end) -> [(d_k, d_k+1)]`; the last decision
  holds to the last trading day.
- `period_returns(universe, d0, d1) -> {asset: close(d1)/close(d0) - 1}`.
- `portfolio_return(weights_pct, rets) = sum_a w_a/100 * r_a` (cash earns 0).
- `turnover(target_pct, pre_pct, assets=None) = sum_a |t_a - p_a| / 100`, cash excluded.
- `net_return(target_pct, pre_pct, rets, fee=0.0015)
  = (1 - fee * TO) * (sum_a w_a (1 + r_a) + w_cash) - 1`: the value ratio from
  the pre-trade value at d0 to the value at d1. The fee comes out of value
  first, the rest is invested per target. Chained over decisions with the
  logged `pre_weights` it reproduces the logged NAV (tested to 1e-8).

NAV simulation and replay

- `close_matrix(universe, start, end, days=None)`: closes, rows = date
  strings, columns = labels in universe order.
- `close_matrix_from_daily(records, anon_map)`: the same from ace
  results.json or ReAct daily_nav prices.
- `simulate_nav(closes, targets, initial_capital=1e6, fee=FEE_RATE, normalize=None)`:
  engine_monthly's accounting exactly (equal weight at the first close,
  rebalance at each decision day's close). `targets` is `{date: target}` or a
  callable `targets(date, state)`, state as the engine passes it. Returns
  `{dates, nav, decisions[{date, pre_value, pre_weights, target, turnover, fee, exec_value}]}`.
  Example, the H(EW) path:
  `simulate_nav(close_matrix(u), lambda d, s: ace_apply(u, equal_weight(u.anon_universe), d))`.
- `ace_targets(decisions)`, `react_targets(rebalances, anon_map)`.
- `replay_nav(cell, prices="files"|"cache", universe=None, tol=1e-6, check=False)`:
  re-runs the executed weights (ace `executed`, ReAct `target_allocations`
  normalised again as `execute_rebalance` does) and compares with the logged
  pre-trade values at every decision date and the NAV on every day. Returns
  `{cell, ok, n_days, n_decisions, dates_match, max_rel_err_decisions,
  max_rel_err_end, max_rel_err_days, sim}`. On the fixture every cell
  replays within 7e-9 (results.json stores NAV to the cent; ReAct daily_nav
  stores prices to 6 decimals).

## harness_replay.py

- `ace_apply(universe, alloc_pct, date, portfolio_value=1e6)`:
  `ConvictionHarness(universe).apply(...)`. It ignores the proposal's CASH and
  reads closes through the universe's info date.
- `react_apply(universe, alloc_pct, date, normalize_input=True)`: a numeric
  transcription of `ReAct/yesharnessgpt.py`
  `normalize_allocations(apply_institutional_harness(raw, date))`, which is
  what HARNESS cells record as `target_allocations` (labels instead of
  tickers). The script normalises the proposal before the harness, so
  `alloc_pct` is normalised first. Differences from ConvictionHarness: vol
  scale `0.22 / max(vol, 0.01)`, fixed constants, and the script's own
  normalisation applied twice; outputs agree with `ace_apply` within 2e-6 pp
  on the same prices. Verification: the tests import the real
  `yesharnessgpt` module (`import_react_script`, which runs no CLI, makes no
  network call and restores sys.path and YFINANCE_CACHE_DIR), set its
  `ANONYMOUS_UNIVERSE` / `GLOBAL_DATA_CACHE` globals and require exact
  equality with `react_apply` on random proposals and equal weight
  (`react_apply_real`). For HARNESS cells build the universe from the
  `yesharnessgpt` price source.
- `LambdaHarness(universe, lam=1.0, exposure=True)`: ConvictionHarness with
  `weight *= (1 + lam * score)` and `tilt = 1 + lam * 0.28 * (0.5 - rank_pct)`.
  lam=1 with exposure=True equals ConvictionHarness exactly (tested on every
  logged proposal); lam=0 removes the selection overlay; exposure=False skips
  vol targeting and breadth, so CASH = 100 - sum of the assets (an equity
  above 100 is rescaled to 100). `explain(alloc, date)` also returns scores,
  tilts, port_vol, vol_scale, vol_binds, breadth_ratio, breadth_multiplier and
  the equity before and after the exposure steps. Stateless.
- `conviction_scores(universe, date)`, `rank_tilts(universe, scores, lam)`,
  `overlay_factors(universe, date, lam=1.0) -> {a: (1 + lam*score) * tilt}`.
- `pre_overlay_from_executed(universe, executed_pct, date)`: rebuilds the
  proposal shape as `p_a proportional to x_a / f_a` (vol targeting and breadth
  are common scalars, so they cancel), scaled so the assets sum to the
  executed equity share; CASH = 100 - that share. The proposal's own cash
  level cannot be recovered. Assets at 0 stay at 0.
- `import_react_script(script)`, `react_apply_real(universe, alloc_pct, date)`.

## stats.py

All functions take `clusters` as any hashable labels (usually the decision
month). Formulas are in the module docstring.

- `wild_cluster_bootstrap_mean(y, clusters, B=9999, seed=0, weights="webb", null=0.0)`
  -> `{mean, se, t, p_two, p_greater, p_less, ci95, n, n_clusters, B, weights, null}`.
  se is CR1 (`G/(G-1)`); p values from the restricted wild cluster bootstrap
  (null imposed); ci95 is the percentile-t interval from the unrestricted
  wild bootstrap, so it can disagree with the WCR p at the boundary.
- `wild_cluster_bootstrap_coef(y, X, clusters, coef, B=9999, seed=0, weights="webb", null=0.0)`:
  the same for one OLS coefficient (index, or column name when X is a
  DataFrame; include the intercept column yourself). Closed form over G x G
  matrices; equals a brute-force refit bootstrap exactly (tested).
- `ols_cr1(y, X, clusters) -> (beta, se, V)`.
- `draw_weights(rng, B, G, kind)`: webb, rademacher (all 2^G patterns when
  2^G <= B), mammen.
- `sign_flip_permutation(y, clusters, n_perm=9999, seed=0, null=0.0, exact=None)`:
  month-block sign flip of the mean, exact over all 2^G patterns when
  2^G <= n_perm (2048 for 11 months).
- `permutation_corr(x, y, clusters, n_perm=9999, seed=0, method="spearman")`:
  permutes whole clusters of y (y constant within clusters, or equal block
  sizes; otherwise ValueError).
- `cochran_q(effects, ses) -> {Q, df, p, pooled, pooled_se, I2, k}`, `chi2_sf(x, df)`.
- `fisher_exact_2x2(table, alternative="two-sided") -> (odds_ratio, p)`, exact
  with `math.comb` (matches scipy).
- `spearman(x, y)`, `pearson(x, y)`, `rankdata(x)`, `cluster_codes(clusters)`.

Calibration in the tests (400 simulated null panels, 11 month clusters with
month shocks, heteroskedastic t(5) noise, B=399): rejection at 5% is
wcb_mean 0.033, wcb_coef 0.060, sign flip 0.037, permutation correlation
0.055; CI coverage 0.96; power at a mean shift of 1.2 (about 3.3 standard errors) is 0.85.

## fixture.py

`build_fixture(root, runs=("run1","run2","run3"), universes=None,
systems=DEFAULT_SYSTEMS, start="2024-01-01", end="2024-12-31", seed=0)`
writes a campaign in the layout above and returns the metadata it saves in
`root/FIXTURE.json`. `root` must be empty or absent.

- Universes: `mag7` with 5 fake tickers and `balanced15` with 7 (3 shared).
- Prices: synthetic, 2023-01-02 to 2024-12-31 on business days without US
  holidays; ticker BRVO misses 2024-05-15, so the common-day logic is used.
  Pickled under every source name and window.
- Runs: run1 canonical order and a dirty tree (`git_diff_<job>.patch` changes
  only `#SBATCH --time`), runs 2 and 3 shuffled (label seeds 2 and 3); every
  run file the driver writes.
- ace cells: the real `run_monthly.run_system` with the campaign flags,
  reading the snapshot through `ACE_PRICE_CACHE`, and a prompt-hash LLM
  (`golden_util.HashChat`, critic accepting about 1 review in 9) behind the
  real `llm_client.chat`, so token sidecars are filled.
- ReAct cells: the real ReAct scripts' `run_backtest` with a fake OpenAI
  client. REACT is equal weight in every month of (run1, mag7) and in 9 of 11
  months elsewhere; HARNESS falls back to harness(EW) in 2 months per cell;
  QWEN in 1. `FIXTURE.json["fallback_dates"]` lists them.
- Deterministic (rebuilds are byte-identical apart from paths in manifests);
  about 25 s; every patched global is restored.

`base` and `memlog` cells can be added with `systems=`; memlog runs
`memory_only` with `--log_requests` when run_monthly supports it.
