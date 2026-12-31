"""Tests for research/common (campaign, harness_replay, stats, fixture).

    python3 -m research.tests.test_common [--fixture DIR]

Builds the fixture campaign in a temporary directory (about 30 s) with the
2024 log schema in the campaign cells (legacy_schema=True), as the real
campaign_2024 logs are, unless --fixture points at one built by
`python3 -m research.common.fixture DIR --legacy_schema`.
No GPU, no network, no real prices.
"""
import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import glob
import random
import shutil
import sys
import tempfile
import time

import numpy as np
import pandas as pd

from research.common import campaign as C
from research.common import fixture as F
from research.common import harness_replay as H
from research.common import stats as S

try:
    import scipy.stats as sps
except ImportError:  # pragma: no cover
    sps = None

START, END = "2024-01-01", "2024-12-31"


def _random_proposal(rng, assets, zero_p=0.25, cash_max=30):
    w = {a: (0.0 if rng.random() < zero_p else float(rng.uniform(1, 40))) for a in assets}
    if not any(w.values()):
        w[assets[0]] = 10.0
    w["CASH"] = float(rng.uniform(0, cash_max))
    total = sum(w.values())
    return {k: round(v / total * 100.0, 6) for k, v in w.items()}


def _shape(alloc, assets):
    tot = sum(alloc.get(a, 0.0) for a in assets)
    return np.array([alloc.get(a, 0.0) / tot for a in assets])


# ---------------------------------------------------------------------------
# campaign: layout, discovery, prices
# ---------------------------------------------------------------------------

def test_tables():
    assert set(C.SYSDIRS) == {"qwen", "react", "harness", "memory", "debater", "dual", "adap", "remo", "autogov",
                              "debater_stop", "base", "memlog", "remo_cal", "autogov_cal"}
    label, kind, system = C.SYSDIRS["memory"]
    assert (label, kind, system) == ("HARNESS+MEMORY", "ace", "memory_only")
    assert C.SYSDIRS["harness"] == ("HARNESS", "react", "yesharnessgpt.py")
    assert C.SYSDIRS["base"].system == "baseline" and C.SYSDIRS["memlog"].system == "memory_only"
    assert C.TWINS["memory"] == ("base", "harness") and C.TWINS["adap"] == ("debater_stop",)
    assert all(C.TWINS[s] == ("debater",) for s in ("dual", "remo", "autogov"))
    pairs = {p.name: p for p in C.PAIRS}
    for name, kind in (("memory-base", "twin"), ("memory-harness", "twin"), ("dual-debater", "twin"),
                       ("remo-debater", "twin"), ("autogov-debater", "twin"), ("adap-debater_stop", "twin"),
                       ("debater-debater_stop", "placebo"), ("remo-autogov", "determinism"),
                       ("memlog-memory", "rerun")):
        assert pairs[name].kind == kind, name
    assert [C.price_source(s) for s in ("qwen", "react", "harness", "memory")] == \
        ["qwen_port", "noharness", "yesharnessgpt", "ace"]
    print("[campaign] SYSDIRS / TWINS / PAIRS tables")


def test_discovery(fx, meta):
    assert C.list_runs(fx) == ["run1", "run2", "run3"]
    order1, order2 = C.read_asset_order(os.path.join(fx, "run1")), C.read_asset_order(os.path.join(fx, "run2"))
    assert order1 == F.DEFAULT_UNIVERSES, "run1 keeps the canonical order"
    assert all(sorted(order2[u]) == sorted(order1[u]) and order2[u] != order1[u] for u in order1)
    runs = {r: C.read_run(os.path.join(fx, r)) for r in C.list_runs(fx)}
    assert [runs[r]["label_seed"] for r in ("run1", "run2", "run3")] == [0, 2, 3]
    assert runs["run1"]["run_config"]["max_tokens"] == "800" and runs["run2"]["run_config"]["label_seed"] == "2"
    assert list(runs["run1"]["patches"]) == [meta["jobs"]["run1"]] and not runs["run2"]["patches"]
    changed = C.patch_files(next(iter(runs["run1"]["patches"].values())))
    assert list(changed) == ["run_run1_refresh.sh"]
    assert all(line[1:].startswith("#SBATCH --time") for line in changed["run_run1_refresh.sh"])
    assert runs["run1"]["commits"][0]["job"] == meta["jobs"]["run1"] and runs["run1"]["risk_tuner"] == "off"
    assert list(runs["run1"]["env"]) == [meta["jobs"]["run1"]]
    assert len(runs["run1"]["price_sha256"]) == 4 * 9

    cells = C.list_cells(fx)
    assert len(cells) == 3 * 2 * 10
    assert [c.sysdir for c in cells[:10]] == list(C.CAMPAIGN_SYSDIRS)
    assert all(c.complete for c in cells)
    mem = C.find_cell(cells, "run2", "mag7", "memory")
    assert mem.kind == "ace" and mem.tickers == order2["mag7"] and mem.price_source == "ace"
    assert os.path.basename(mem.files["results"]) == "monthly_memory_only_convictionriskharness_results.json"
    assert mem.files["playbook"] and mem.files["evidence"] is None
    adap = C.find_cell(cells, "run1", "balanced15", "adap")
    assert adap.files["evidence"] and adap.files["playbook"]
    h = C.find_cell(cells, "run3", "balanced15", "harness")
    assert h.kind == "react" and os.path.basename(h.files["results_raw"]) == "harness_results_raw.json"
    loaded = C.load_ace_cell(mem)
    assert len(loaded["decisions"]) == 11 and loaded["manifest"]["status"] == "complete"
    assert loaded["manifest"]["env"]["SLURM_JOB_ID"] == meta["jobs"]["run2"]
    assert loaded["manifest"]["git_dirty"] is False and loaded["manifest"]["git_sha"] == meta["commit"]
    assert loaded["tokens"]["totals"]["calls"] > 0 and loaded["playbook"]
    assert C.load_ace_cell(C.find_cell(cells, "run1", "mag7", "memory"))["manifest"]["git_dirty"] is True
    rl = C.load_react_cell(h)
    assert rl["provenance"]["script"] == "yesharnessgpt.py" and len(rl["rebalances"]) == 11
    assert rl["summary"]["universe"] == h.tickers
    assert C.list_cells(fx, runs=["run1"], sysdirs=["react"])[0].key == ("run1", "mag7", "react")
    print(f"[campaign] discovery: {len(cells)} cells, run files, patch content, loaders")


def test_price_paths(fx, meta):
    cache = os.path.join(fx, "price_cache")
    assert C.price_window("ace", START, END) == ("2023-01-01", "2025-01-01")
    assert C.price_window("yesharnessgpt", START, END) == ("2023-01-01", "2025-01-01")
    assert C.price_window("noharness", START, END) == ("2024-01-01", "2025-01-01")
    assert C.price_window("qwen_port", START, END) == ("2024-01-01", "2025-01-01")
    assert C.price_cache_path(cache, "ace", "alfa") == os.path.join(cache, "ace__ALFA__2023-01-01__2025-01-01.pkl")

    # the arithmetic is the scripts' own: capture what each one asks price_cache.fetch for
    from ace_harness import price_cache
    from ace_harness.market import MarketUniverse
    frame = pd.read_pickle(C.price_cache_path(cache, "ace", "ALFA"))
    captured = []

    def fake_fetch(source, ticker, start, end, download):
        captured.append((source, ticker, start, end))
        return frame if source == "ace" else frame[["Close"]]

    saved = price_cache.fetch
    price_cache.fetch = fake_fetch
    try:
        MarketUniverse(["ALFA"]).prefetch(START, END)
        for script in ("qwen_port.py", "noharness.py", "yesharnessgpt.py"):
            mod = H.import_react_script(script)
            mod.setup_universe(["ALFA"])
            with contextlib.redirect_stdout(io.StringIO()):
                mod.prefetch_data(START, END)
    finally:
        price_cache.fetch = saved
    for source, ticker, lo, hi in captured:
        assert (lo, hi) == C.price_window(source, START, END), (source, lo, hi)
    assert [c[0] for c in captured] == ["ace", "qwen_port", "noharness", "yesharnessgpt"]
    saved_env = os.environ.get(price_cache.ENV)
    os.environ[price_cache.ENV] = cache
    try:
        for source, ticker, lo, hi in captured:
            assert price_cache._path(source, ticker, lo, hi) == C.price_cache_path(cache, source, ticker, START, END)
    finally:
        if saved_env is None:
            os.environ.pop(price_cache.ENV)
        else:
            os.environ[price_cache.ENV] = saved_env

    frames = C.load_frames(cache, ["ALFA", "BRVO"], "noharness")
    assert list(frames["ALFA"].columns) == ["Close"] and str(frames["ALFA"].index[0].date()) == "2024-01-02"
    try:
        C.load_frames(cache, ["ALFA", "NOPE", "ZZZZ"], "ace")
        raise AssertionError("missing files must raise")
    except FileNotFoundError as exc:
        assert "ace__NOPE__" in str(exc) and "ace__ZZZZ__" in str(exc) and "2 price file(s)" in str(exc)
    print("[campaign] price_cache_path matches market.prefetch and all three ReAct prefetch_data")


def test_universe_and_anon_map(fx):
    cache = os.path.join(fx, "price_cache")
    cells = C.list_cells(fx, sysdirs=["memory"])
    by = {c.key: c for c in cells}
    for c in cells:
        u = C.universe_for_cell(c)  # checks the manifest
        assert u.raw_universe == c.tickers and u.info_lag == 0
    run1 = by[("run1", "mag7", "memory")]
    run2_man = C.load_ace_cell(by[("run2", "mag7", "memory")])["manifest"]
    u1 = C.make_universe(run1.tickers, C.load_frames(cache, run1.tickers))
    try:
        C.check_anon_map(u1, run2_man)
        raise AssertionError("a run1 universe must not match a run2 manifest")
    except ValueError as exc:
        assert "anon map mismatch" in str(exc)
    bad = dict(run2_man)
    bad["anon_map"] = dict(run2_man["anon_map"])
    t0, t1 = run2_man["tickers"][:2]
    bad["anon_map"][t0], bad["anon_map"][t1] = run2_man["anon_map"][t1], run2_man["anon_map"][t0]
    u2 = C.make_universe(run2_man["tickers"], C.load_frames(cache, run2_man["tickers"]))
    assert C.check_anon_map(u2, run2_man)
    try:
        C.check_anon_map(u2, bad)
        raise AssertionError("swapped labels must raise")
    except ValueError as exc:
        assert "labels differ" in str(exc)
    lagged = C.make_universe(run1.tickers, C.load_frames(cache, run1.tickers), info_lag=1)
    assert lagged.info_lag == 1
    if hasattr(lagged, "info_date"):
        assert lagged.info_date("2024-02-01") == "2024-01-31"
    print("[campaign] universe_for_cell, check_anon_map catches shuffled and swapped labels, info_lag")


def test_calendar(fx):
    n = 0
    for c in C.list_cells(fx):
        loaded = c.load()
        u = C.universe_for_cell(c, loaded=loaded)
        dates = C.decision_dates(u, START, END)
        logged = [r["date"] for r in (loaded["decisions"] if c.kind == "ace" else loaded["rebalances"])]
        assert dates == logged, c
        n += 1
    assert dates[0] == "2024-02-01" and len(dates) == 11 and "2024-09-03" in dates
    assert C.next_date(dates, "2024-02-01") == "2024-03-01" and C.next_date(dates, "2024-12-02") is None
    assert C.next_date(dates, "2024-02-15") == "2024-03-01"
    hp = C.holding_periods(u, START, END)
    assert hp[0] == ("2024-02-01", "2024-03-01") and hp[-1][1] == u.common_trading_days(START, END)[-1]
    u_halt = C.universe_for_cell(C.list_cells(fx, runs=["run1"], universes=["mag7"], sysdirs=["memory"])[0])
    assert "2024-05-15" not in u_halt.common_trading_days(START, END), "the halted day is not a common day"
    print(f"[campaign] decision_dates == logged dates in all {n} cells (engine rule)")


def test_returns_helpers():
    pre = {"A": 50.0, "B": 30.0, "CASH": 20.0}
    tgt = {"A": 20.0, "B": 60.0, "CASH": 20.0}
    rets = {"A": 0.10, "B": -0.05}
    assert abs(C.turnover(tgt, pre) - 0.60) < 1e-15
    assert abs(C.portfolio_return(tgt, rets) - (0.2 * 0.10 + 0.6 * -0.05)) < 1e-15
    expect = (1 - 0.0015 * 0.6) * (0.2 * 1.10 + 0.6 * 0.95 + 0.2) - 1
    assert abs(C.net_return(tgt, pre, rets) - expect) < 1e-15
    assert abs(C.net_return(tgt, pre, rets) - ((1 - 0.0015 * 0.6) * (1 + C.portfolio_return(tgt, rets)) - 1)) < 1e-15
    assert C.turnover({"A": 10.0, "CASH": 90.0}, {"CASH": 100.0}) == 0.10, "cash is not traded"
    assert C.is_equal_weight({"A": 50.0, "B": 50.0, "CASH": 0.0}, ["A", "B"])
    assert not C.is_equal_weight({"A": 45.0, "B": 45.0, "CASH": 10.0}, ["A", "B"])
    assert C.l1_pp({"A": 10.0, "CASH": 90.0}, {"A": 20.0, "CASH": 80.0}) == 20.0
    rng = random.Random(0)
    for script in ("qwen_port.py", "noharness.py", "yesharnessgpt.py"):
        mod = H.import_react_script(script)
        mod.setup_universe(["X1", "X2", "X3"])
        for _ in range(50):
            raw = {a: rng.uniform(-5, 50) for a in mod.ANONYMOUS_UNIVERSE if rng.random() < 0.8}
            raw["CASH"] = rng.uniform(-1, 30)
            assert C.react_normalize(raw, mod.ANONYMOUS_UNIVERSE) == mod.normalize_allocations(raw), script
        assert C.react_normalize({}, mod.ANONYMOUS_UNIVERSE) == mod.normalize_allocations({})
    print("[campaign] turnover / net_return / portfolio_return / react_normalize")


def test_replay(fx):
    worst = 0.0
    cells = C.list_cells(fx)
    for c in cells:
        for prices in ("files", "cache"):
            rep = C.replay_nav(c, prices=prices, tol=1e-6, check=True)
            assert rep["dates_match"] and rep["n_decisions"] == 11
            worst = max(worst, rep["max_rel_err_decisions"], rep["max_rel_err_days"], rep["max_rel_err_end"])
        if c.kind == "ace":  # the per-decision formula chains to the same NAV
            loaded = c.load()
            u = C.universe_for_cell(c, loaded=loaded)
            dec = loaded["decisions"]
            last_day = loaded["results"][-1]["date"]
            for i, rec in enumerate(dec):
                d1 = dec[i + 1]["date"] if i + 1 < len(dec) else last_day
                v1 = dec[i + 1]["portfolio_value"] if i + 1 < len(dec) else loaded["results"][-1]["portfolio_value"]
                r = C.net_return(rec["executed"], rec["pre_weights"], C.period_returns(u, rec["date"], d1))
                assert abs(rec["portfolio_value"] * (1 + r) / v1 - 1) < 1e-8, (c, rec["date"])
    print(f"[campaign] replay_nav reproduces all {len(cells)} cells (files and cache prices), "
          f"max rel err {worst:.1e}; net_return chains to the logged NAV")


# ---------------------------------------------------------------------------
# harness_replay
# ---------------------------------------------------------------------------

def test_lambda_harness(fx):
    rng = np.random.default_rng(0)
    n = 0
    for c in C.list_cells(fx, runs=["run1", "run2"], sysdirs=["memory", "debater", "adap"]):
        loaded = c.load()
        u = C.universe_for_cell(c, loaded=loaded)
        for rec in loaded["decisions"]:
            d = rec["date"]
            props = [rec["pre_harness"]] + [r["allocations"] for r in rec["rounds"] if r.get("allocations")]
            props += [_random_proposal(rng, u.anon_universe) for _ in range(3)]
            for p in props:
                ace = H.ace_apply(u, p, d)
                assert H.LambdaHarness(u, 1.0, True).apply(p, d) == ace
                n += 1
            assert H.ace_apply(u, rec["pre_harness"], d) == rec["executed"]
            for r in rec["rounds"]:
                if r.get("harnessed"):
                    assert H.ace_apply(u, r["allocations"], d) == r["harnessed"]
            p = props[-1]
            ident = H.LambdaHarness(u, 0.0, False).apply(p, d)
            assert all(abs(ident[k] - p.get(k, 0.0)) < 5e-6 for k in ident), "lam 0, no exposure: identity"
            flat = H.LambdaHarness(u, 0.0, True).apply(p, d)
            assets = [a for a in u.anon_universe if p.get(a, 0) > 0]
            assert np.allclose(_shape(flat, assets), _shape(p, assets), atol=1e-6), "lam 0 keeps the shape"
            sel = H.LambdaHarness(u, 1.0, False).apply(p, d)
            full, info = H.LambdaHarness(u, 1.0, True).explain(p, d)
            assert np.allclose(_shape(sel, u.anon_universe), _shape(full, u.anon_universe), atol=1e-6)
            assert abs(sel["CASH"] - max(0.0, 100 - info["equity_before_exposure"])) < 1e-4 or \
                info["equity_before_exposure"] > 100
            half = H.LambdaHarness(u, 0.5, True).apply(p, d)
            f = H.overlay_factors(u, d, 0.5)
            pa = _shape(p, assets) * np.array([f[a] for a in assets])
            assert np.allclose(_shape(half, assets), pa / pa.sum(), atol=1e-6), "lam 0.5 tilts by f(0.5)"
    print(f"[harness] LambdaHarness(1, exposure) == ConvictionHarness on {n} proposals (exact); "
          "lam 0 / exposure off behave as documented")


def test_react_apply(fx, meta):
    rng = np.random.default_rng(1)
    n = 0
    for c in C.list_cells(fx, runs=["run1", "run3"], sysdirs=["harness"]):
        loaded = c.load()
        u = C.universe_for_cell(c, loaded=loaded)
        amap = c.anon_map()
        assets = u.anon_universe
        fb = set(meta["fallback_dates"][f"{c.run}/{c.universe}/{c.sysdir}"])
        for r in loaded["rebalances"]:
            d = r["date"]
            rec = C.to_anon(r["target_allocations"], amap)
            hew = H.react_apply(u, C.equal_weight(assets), d)
            assert (hew == rec) == (d in fb), (c, d)
            assert hew == H.react_apply_real(u, C.equal_weight(assets), d)
            for _ in range(4):
                p = _random_proposal(rng, assets)
                assert H.react_apply(u, p, d) == H.react_apply_real(u, p, d)
                ace = H.ace_apply(u, p, d)
                assert max(abs(ace[k] - H.react_apply(u, p, d)[k]) for k in ace) < 1e-5
                n += 1
            # an executed HARNESS month inverts to its proposal shape (EW in fallback months)
            p_hat = H.pre_overlay_from_executed(u, rec, d)
            assert abs(sum(p_hat[a] for a in assets) - sum(rec[a] for a in assets)) < 1e-9
            if d in fb:
                assert np.allclose(_shape(p_hat, assets), 1.0 / len(assets), atol=1e-6)
    print(f"[harness] react_apply == real yesharnessgpt functions (imported) on {n} proposals + EW, "
          "matches recorded fallback months only")


def test_pre_overlay_round_trip(fx):
    rng = np.random.default_rng(2)
    n = 0
    for c in C.list_cells(fx, runs=["run2"], sysdirs=["harness", "memory"]):
        u = C.universe_for_cell(c)
        assets = u.anon_universe
        for d in C.decision_dates(u, START, END):
            for _ in range(5):
                p = _random_proposal(rng, assets)
                for apply in (H.ace_apply, H.react_apply):
                    x = apply(u, p, d)
                    p_hat = H.pre_overlay_from_executed(u, x, d)
                    live = [a for a in assets if p.get(a, 0) > 0]
                    assert all(p_hat[a] == 0.0 for a in assets if a not in live)
                    assert np.allclose(_shape(p_hat, live), _shape(p, live), rtol=1e-5, atol=1e-7)
                    assert abs(p_hat["CASH"] - x["CASH"]) < 1e-5
                    n += 1
    print(f"[harness] pre_overlay_from_executed recovers the proposal shape ({n} round trips)")


# ---------------------------------------------------------------------------
# campaign: snapshots, schema, simulator parity, edge cases
# ---------------------------------------------------------------------------

def test_source_snapshots(fx):
    """Each ReAct source has its own prices: a HARNESS replay on the ace
    snapshot fails, on its own snapshot it passes."""
    cache = os.path.join(fx, "price_cache")
    a = C.load_frames(cache, ["ALFA"], "ace")["ALFA"]["Close"]
    for source in ("yesharnessgpt", "noharness", "qwen_port"):
        b = C.load_frames(cache, ["ALFA"], source)["ALFA"]["Close"]
        rel = (b / a.reindex(b.index) - 1.0).abs()
        assert not rel.isna().any() and 1e-5 < float(rel.max()) < 2e-3, (source, float(rel.max()))
    n = 0
    for c in C.list_cells(fx, sysdirs=["harness", "react", "qwen"]):
        if c.sysdir != "harness" and c.run != "run2":
            continue
        wrong = C.make_universe(c.tickers, C.load_frames(cache, c.tickers, "ace"))
        assert not C.replay_nav(c, prices="cache", universe=wrong)["ok"], c
        assert C.replay_nav(c, prices="cache", universe=C.universe_for_cell(c))["ok"], c
        n += 1
    print(f"[campaign] ReAct sources differ from the ace snapshot: {n} ReAct replays fail on the ace prices "
          "and pass on their own")


def test_legacy_schema(fx, meta):
    """The 2024 campaign ace cells carry the 2024 log schema; loaders and
    replays work on them (test_replay covers every cell)."""
    legacy = meta.get("legacy_schema") or []
    if not legacy:
        print("[fixture] SKIPPED the 2024-schema checks: this fixture was built without --legacy_schema")
        return
    assert legacy == sorted(s for s in meta["systems"] if s in C.CAMPAIGN_SYSDIRS and C.SYSDIRS[s].kind == "ace")
    n = 0
    for c in C.list_cells(fx, sysdirs=legacy):
        loaded = C.load_ace_cell(c)
        for rec in loaded["decisions"]:
            assert tuple(rec) == F.LEGACY_RECORD_KEYS, (c, list(rec))
            for rd in rec["rounds"]:
                assert set(rd) <= set(F.LEGACY_ROUND_KEYS), (c, list(rd))
                assert [k for k in F.LEGACY_ROUND_KEYS if k in rd] == list(rd), "key order kept"
                assert len(rd.get("feedback") or "") <= F.LEGACY_FEEDBACK_CHARS
        man = loaded["manifest"]
        assert not set(F.LEGACY_DROP_MANIFEST) & set(man) and not set(F.LEGACY_DROP_ARGS) & set(man["args"])
        assert man["status"] == "complete" and man["anon_map"] and man["tokens"]["calls"] > 0
        u = C.universe_for_cell(c, loaded=loaded)  # info_lag defaults to 0 without the key
        assert u.info_lag == 0
        n += 1
    reviewed = [rd for c in C.list_cells(fx, sysdirs=["debater"]) for rec in C.load_ace_cell(c)["decisions"]
                for rd in rec["rounds"] if rd["reviewed"]]
    assert reviewed and all("feedback" in rd and "n_lessons" in rd for rd in reviewed)
    print(f"[fixture] {n} campaign ace cells carry the 2024 schema (no playbook_snapshot, lessons, "
          "feedback_full, info_*; no info_lag / request_log in manifests)")


def _engine_parity(u, start=START, end=END):
    """simulate_nav(universe=u) against the real engine_monthly.run_backtest
    with a policy whose targets depend on the state it is handed."""
    from ace_harness import engine_monthly
    assets = list(u.anon_universe)

    def policy(d, s):
        jit = (s["portfolio_value"] % 7.0) / 7.0  # value-dependent, so a wrong valuation shows
        w = {a: s["allocations_pct"][a] * (1.0 + 0.1 * ((i + int(d[-2:])) % 3)) + 1.0 for i, a in enumerate(assets)}
        tot = sum(w.values())
        out = {a: v / tot * 94.0 for a, v in w.items()}
        out[assets[0]] += jit
        out["CASH"] = 6.0 - jit
        return out

    seen_engine, seen_sim = [], []

    def decision_fn(d, state, log, rebalance_days):
        seen_engine.append((d, json.dumps(state, sort_keys=True)))
        return policy(d, state), {}

    def target(d, state):
        seen_sim.append((d, json.dumps(state, sort_keys=True)))
        return policy(d, state)

    with tempfile.TemporaryDirectory() as tmp:
        with contextlib.redirect_stdout(io.StringIO()):
            res = engine_monthly.run_backtest(u, decision_fn, start, end, 1e6, os.path.join(tmp, "r.json"))
    sim = C.simulate_nav(C.close_matrix(u, start, end), target, 1e6, universe=u)
    assert [d for d, _ in seen_engine] == [d for d, _ in seen_sim] and len(seen_sim) == 11
    worst = 0.0
    for (d, se), (_, ss) in zip(seen_engine, seen_sim):
        a, b = json.loads(se), json.loads(ss)
        assert set(a) == set(b) and set(a["allocations_pct"]) == set(b["allocations_pct"])
        for k in ("cash", "cash_pct", "portfolio_value"):
            worst = max(worst, abs(a[k] - b[k]) / max(1.0, abs(a[k])))
        for k in a["allocations_pct"]:
            worst = max(worst, abs(a["allocations_pct"][k] - b["allocations_pct"][k]))
    assert worst < 1e-9, worst
    nav_err = max(abs(r["portfolio_value"] - v) / v for r, v in zip(res, sim["nav"]))
    assert nav_err < 1e-8, nav_err
    return seen_sim, sim


def test_simulate_nav_info_lag(fx):
    """At info_lag 1 the callable sees the info-date valuation, exactly the
    engine's _info_portfolio_state; at lag 0 the day-t valuation."""
    cache = os.path.join(fx, "price_cache")
    cell = C.list_cells(fx, runs=["run1"], universes=["mag7"], sysdirs=["memory"])[0]
    frames = C.load_frames(cache, cell.tickers)
    u0 = C.make_universe(cell.tickers, frames)
    u1 = C.make_universe(cell.tickers, frames, info_lag=1)
    seen0, sim0 = _engine_parity(u0)
    seen1, sim1 = _engine_parity(u1)
    dec1 = {d["date"]: d for d in sim1["decisions"]}
    differs = 0
    for d, state in seen1:
        s = json.loads(state)
        pre = dec1[d]
        info_px, px = u1.info_close_prices(d), u1.close_prices(d)
        hold = {a: pre["pre_weights"][a] / 100.0 * pre["pre_value"] / px[a] for a in u1.anon_universe}
        info_value = pre["pre_weights"]["CASH"] / 100.0 * pre["pre_value"] + sum(hold[a] * info_px[a] for a in hold)
        assert abs(s["portfolio_value"] / info_value - 1) < 1e-12, d
        differs += abs(s["portfolio_value"] - pre["pre_value"]) > 1.0
    assert differs >= 10, "the lagged state is not the day-t valuation"
    _raises(lambda: C.simulate_nav(C.close_matrix(u0)[list(reversed(u0.anon_universe))], lambda d, s: {},
                                   universe=u0), match="closes columns")
    print("[campaign] simulate_nav(universe=u) == engine_monthly.run_backtest at info_lag 0 and 1 (states and NAV); "
          "at lag 1 the policy sees the info-date valuation")


def test_tz_aware_frames(fx):
    cache = os.path.join(fx, "price_cache")
    cell = C.list_cells(fx, runs=["run2"], universes=["mag7"], sysdirs=["react"])[0]
    frames = C.load_frames(cache, cell.tickers, "noharness")
    aware = {t: f.tz_localize("America/New_York") for t, f in frames.items()}
    assert all(f.index.tz is not None for f in aware.values())
    u_naive, u_aware = C.make_universe(cell.tickers, frames), C.make_universe(cell.tickers, aware)
    assert all(u_aware.data_cache[a].index.tz is None for a in u_aware.anon_universe)
    assert aware[cell.tickers[0]].index.tz is not None, "the caller's frame is not modified"
    assert C.close_matrix(u_aware).equals(C.close_matrix(u_naive))
    raw = C.make_universe(cell.tickers, frames)
    for a in raw.anon_universe:  # a universe filled by hand with tz-aware frames
        raw.data_cache[a] = raw.data_cache[a].tz_localize("America/New_York")
    assert C.close_matrix(raw).equals(C.close_matrix(u_naive))
    assert C.replay_nav(cell, prices="cache", universe=u_aware)["ok"]
    print("[campaign] tz-aware snapshots (yfinance Ticker.history fallback) load, replay and give the same closes")


def test_cell_edge_cases(fx, tmp):
    """Incomplete cells, missing ASSET_ORDER, ReAct order mismatch, tag_suffix."""
    camp = os.path.join(tmp, "edge")
    shutil.copytree(os.path.join(fx, "price_cache"), os.path.join(camp, "price_cache"))
    for run in ("run1", "run2"):
        shutil.copytree(os.path.join(fx, run), os.path.join(camp, run))
    cells = {c.key: c for c in C.list_cells(camp)}

    # an ace cell still running: no results yet, a running manifest and a partial decisions.jsonl
    mem = cells[("run1", "mag7", "memory")]
    os.remove(mem.files["results"])
    with open(mem.files["manifest"]) as f:
        man = json.load(f)
    man["status"] = "running"
    with open(mem.files["manifest"], "w") as f:
        json.dump(man, f)
    with open(mem.files["decisions"]) as f:
        lines = f.readlines()
    with open(mem.files["decisions"], "w") as f:
        f.writelines(lines[:4])
    mem = C.Cell(camp, "run1", "mag7", "memory", tickers=mem.tickers)
    assert mem.stem and mem.files["manifest"] and mem.files["decisions"] and mem.files["results"] is None
    assert not mem.complete and mem.missing() == ["no results", "manifest status 'running'"]
    assert len(C.load_ace_cell(mem)["decisions"]) == 4
    assert "run1/mag7/memory: incomplete cell" in _raises(lambda: C.replay_nav(mem))
    # a ReAct cell without PROVENANCE (the driver reruns it) or without results
    h = cells[("run1", "mag7", "harness")]
    os.remove(h.files["provenance"])
    h = C.Cell(camp, "run1", "mag7", "harness", tickers=h.tickers)
    assert not h.complete and h.missing() == ["no provenance"]
    _raises(lambda: C.replay_nav(h), match="run1/mag7/harness: incomplete cell (no provenance)")
    q = cells[("run1", "mag7", "qwen")]
    os.remove(q.files["results_raw"])
    q = C.Cell(camp, "run1", "mag7", "qwen", tickers=q.tickers)
    assert q.missing() == ["no results_raw"]
    _raises(lambda: C.replay_nav(q), match="incomplete cell")

    # no ASSET_ORDER tickers: fall back to the cell's own record
    for sysdir in ("harness", "debater"):
        bare = C.Cell(camp, "run2", "balanced15", sysdir, tickers=None)
        full = cells[("run2", "balanced15", sysdir)]
        assert bare.anon_map() == full.anon_map()
        assert C.universe_for_cell(bare).raw_universe == full.tickers
        assert C.replay_nav(bare, prices="cache")["ok"] and C.replay_nav(bare)["ok"]
    # ASSET_ORDER disagrees with the order the ReAct script recorded
    h2 = cells[("run2", "balanced15", "harness")]
    shuffled = h2.tickers[1:] + h2.tickers[:1]
    liar = C.Cell(camp, "run2", "balanced15", "harness", tickers=shuffled)
    _raises(lambda: C.universe_for_cell(liar), match="anon map mismatch")
    _raises(lambda: C.replay_nav(liar), match="results_raw universe")
    assert C.check_react_universe(h2, C.load_react_cell(h2)["summary"])

    # tag_suffix: a _lag1 variant next to the lag-0 output
    deb = cells[("run2", "mag7", "debater")]
    lag_stem = deb.stem + "_lag1"
    for p in glob.glob(deb.stem + "_*"):
        shutil.copy(p, lag_stem + p[len(deb.stem):])
    assert C.Cell(camp, "run2", "mag7", "debater").stem == deb.stem, "tag=None keeps the campaign stem"
    lag = C.list_cells(camp, runs=["run2"], universes=["mag7"], tag_suffix="_lag1")
    by = {c.sysdir: c for c in lag}
    assert by["debater"].stem == lag_stem and by["debater"].complete
    assert all(not c.complete and c.files["results"] is None for c in lag if c.kind == "ace" and c.sysdir != "debater")
    assert all(c.complete for c in lag if c.kind == "react"), "ReAct cells ignore tag_suffix"
    assert C.replay_nav(by["debater"])["ok"]
    _raises(lambda: C.list_cells(camp, runs=["run2"], tag="monthly_intra_convictionriskharness_lag1"),
            FileNotFoundError)
    _raises(lambda: C.Cell(camp, "run2", "mag7", "debater", tag="x", tag_suffix="_lag1"), match="not both")
    print("[campaign] incomplete cells raise by name; running cells keep manifest and decisions readable; "
          "ReAct needs PROVENANCE; no-ASSET_ORDER fallback; ReAct order mismatch caught; tag_suffix")


def _fake_tickers(n):
    return [f"Q{chr(65 + i // 26)}{chr(65 + i % 26)}" for i in range(n)]


def test_many_tickers():
    """40 tickers: labels ASSET_A..ASSET_Z, ASSET_AA..ASSET_AN, which sort
    lexicographically before ASSET_B; nothing may reorder them."""
    from ace_harness.market import MarketUniverse
    tickers = _fake_tickers(40)
    frames = F.synthetic_prices(tickers, seed=3)
    u = C.make_universe(tickers, frames)
    labels = list(u.anon_universe)
    assert labels[26] == "ASSET_AA" and labels[-1] == "ASSET_AN" and sorted(labels) != labels
    manifest = {"tickers": list(MarketUniverse(tickers).raw_universe), "anon_map": dict(MarketUniverse(tickers).anon_map)}
    assert C.check_anon_map(u, json.loads(json.dumps(manifest)))
    swapped = dict(manifest, anon_map=dict(manifest["anon_map"], **{tickers[1]: "ASSET_AB", tickers[27]: "ASSET_B"}))
    _raises(lambda: C.check_anon_map(u, swapped), match="labels differ")
    rng = np.random.default_rng(7)
    alloc = _random_proposal(rng, labels)
    assert C.to_anon(C.to_tickers(alloc, u.anon_map), u.anon_map) == alloc
    assert list(C.to_tickers(alloc, u.anon_map))[:40] == tickers
    mod = H.import_react_script("noharness.py")
    mod.setup_universe(tickers)
    assert mod.ANONYMOUS_UNIVERSE == labels and C.react_normalize(alloc, labels) == mod.normalize_allocations(alloc)
    d = C.decision_dates(u, START, END)[5]
    for _ in range(3):
        p = _random_proposal(rng, labels)
        assert H.react_apply(u, p, d) == H.react_apply_real(u, p, d)
        assert H.ace_apply(u, p, d) == H.LambdaHarness(u, 1.0, True).apply(p, d)
    closes = C.close_matrix(u)
    assert list(closes.columns) == labels
    seen, sim = _engine_parity(u)
    assert list(sim["decisions"][0]["pre_weights"])[:40] == labels
    days = list(closes.index)
    daily = [{"date": dd, "prices": {t: float(frames[t].loc[dd, "Close"]) for t in reversed(tickers)}} for dd in days[:3]]
    cm = C.close_matrix_from_daily(daily, dict(u.anon_map))
    assert list(cm.columns) == labels and np.allclose(cm.to_numpy(), closes.iloc[:3].to_numpy(), rtol=0, atol=0)
    # the fixture's Solver stub: HashChat's replies up to 32 assets, more digits beyond
    from ace_harness.tests import golden_util as gu
    for n in (5, 32):
        anon = labels[:n]
        stub, ref = gu.HashChat(anon, solver_override=F.solver_weights(anon)), gu.HashChat(anon)
        msgs = [{"role": "system", "content": "You are an autonomous ReAct Portfolio Manager x"},
                {"role": "user", "content": "Observation: screener"}]
        assert stub("m", msgs) == ref("m", msgs)
    w = F.solver_weights(labels)(int(gu.sha("probe"), 16), "")
    assert list(w) == labels + ["CASH"] and len({w[a] for a in labels[32:]}) > 1
    print("[campaign] 40 tickers (ASSET_AA..): make_universe, check_anon_map, to_anon/to_tickers, react_apply == real, "
          "ace_apply == LambdaHarness, close matrices and simulate_nav keep the universe order")


def test_fixture_decoding_guard():
    F.check_decoding(F.MODEL, 0.0, 800, "solver")
    F.check_decoding(F.MODEL, 0.0, 600, "debater")
    _raises(lambda: F.check_decoding(F.MODEL, 0.1, 800, "solver"), AssertionError, "temperature=0.1")
    _raises(lambda: F.check_decoding("other/model", 0.0, 800, "solver"), AssertionError, "campaign model")
    _raises(lambda: F.check_decoding(F.MODEL, 0.0, 700, "solver"), AssertionError, "max_tokens=700")
    _raises(lambda: F.check_decoding(F.MODEL, 0.0, 800, "reflector"), AssertionError, "used 4096")
    fake = F.ReactFakeClient([], "salt")
    msgs = [{"role": "user", "content": "2024-02-01 ASSET_A ASSET_B"}]
    fake.create(model=F.MODEL, messages=msgs, temperature=0.0, max_tokens=800)
    _raises(lambda: fake.create(model=F.MODEL, messages=msgs), AssertionError, "temperature")
    _raises(lambda: fake.create(model=F.MODEL, messages=msgs, temperature=0.0, max_tokens=800, top_p=0.9),
            TypeError)
    ace_fake = F._FakeOpenAI(lambda *a, **k: "{}")
    sysmsg = [{"role": "system", "content": "You are a portfolio Debater"}, {"role": "user", "content": "x"}]
    ace_fake.chat.completions.create(model=F.MODEL, messages=sysmsg, temperature=0.0, max_tokens=600, stop=None)
    _raises(lambda: ace_fake.chat.completions.create(model=F.MODEL, messages=sysmsg, temperature=0.7,
                                                     max_tokens=600, stop=None), AssertionError, "debater")
    print("[fixture] the fake LLM clients refuse any non-campaign decoding (temperature, model, budgets, extra args)")


# ---------------------------------------------------------------------------
# stats
# ---------------------------------------------------------------------------

def _null_panel(rng, G=11, per=6, mu=0.0):
    month = rng.normal(0, 1.0, G)
    cl = np.repeat(np.arange(G), per)
    scale = np.repeat(rng.uniform(0.5, 2.0, G), per)
    y = mu + month[cl] + scale * rng.standard_t(5, G * per)
    return y, cl


def test_stats_closed_form():
    rng = np.random.default_rng(3)
    y, cl = _null_panel(rng, mu=0.3)
    m = S.wild_cluster_bootstrap_mean(y, cl, B=999, seed=1)
    c = S.wild_cluster_bootstrap_coef(y, np.ones((len(y), 1)), cl, 0, B=999, seed=1)
    for k in ("mean", "se", "t", "p_two", "p_greater", "p_less"):
        assert abs(m[k] - (c["coef"] if k == "mean" else c[k])) < 1e-10, k
    assert np.allclose(m["ci95"], c["ci95"])
    assert abs(m["se"] - S.ols_cr1(y, np.ones((len(y), 1)), cl)[1][0]) < 1e-12
    # brute-force WCR on a two-regressor model equals the closed form
    x1 = rng.normal(size=len(y)) + np.repeat(rng.normal(size=11), 6)
    X = np.column_stack([np.ones(len(y)), x1])
    y2 = 0.2 * x1 + rng.normal(size=len(y))
    res = S.wild_cluster_bootstrap_coef(y2, pd.DataFrame(X, columns=["const", "x1"]), cl, "x1", B=299, seed=4)
    b, se, _ = S.ols_cr1(y2, X, cl)
    assert abs(res["coef"] - b[1]) < 1e-12 and abs(res["se"] - se[1]) < 1e-12
    V = S.draw_weights(np.random.default_rng(4), 299, 11, "webb")
    br = np.linalg.lstsq(X[:, [0]], y2, rcond=None)[0]
    u = y2 - X[:, [0]] @ br
    ts = []
    for v in V:
        bb, ss, _ = S.ols_cr1(X[:, [0]] @ br + v[cl] * u, X, cl)
        ts.append(bb[1] / ss[1])
    assert abs(np.mean(np.abs(ts) >= abs(res["t"])) - res["p_two"]) < 1e-12
    assert S.draw_weights(np.random.default_rng(0), 5000, 11, "rademacher").shape == (2048, 11)
    print("[stats] closed-form WCR == brute force; mean == intercept-only coef; CR1 se")


def test_stats_calibration():
    rng = np.random.default_rng(5)
    reps = 400
    rej = {"wcb_mean": 0, "wcb_coef": 0, "signflip": 0, "perm_corr": 0}
    cover = 0
    for i in range(reps):
        y, cl = _null_panel(rng)
        m = S.wild_cluster_bootstrap_mean(y, cl, B=399, seed=i)
        rej["wcb_mean"] += m["p_two"] < 0.05
        cover += m["ci95"][0] <= 0.0 <= m["ci95"][1]
        x = np.repeat(rng.normal(size=11), 6) + rng.normal(size=len(y))
        X = np.column_stack([np.ones(len(y)), x])
        rej["wcb_coef"] += S.wild_cluster_bootstrap_coef(y, X, cl, 1, B=399, seed=i)["p_two"] < 0.05
        rej["signflip"] += S.sign_flip_permutation(y, cl, n_perm=4096)["p_two"] < 0.05
        month_level = np.repeat(rng.normal(size=11), 6)
        if i < 200:
            rej["perm_corr"] += S.permutation_corr(y, month_level, cl, n_perm=199, seed=i)["p_two"] < 0.05
    rates = {k: v / (200 if k == "perm_corr" else reps) for k, v in rej.items()}
    for k, r in rates.items():
        assert 0.015 <= r <= 0.095, (k, r)
    assert 0.90 <= cover / reps <= 0.99, cover / reps
    power = {"wcb_mean": 0, "signflip": 0}
    for i in range(200):
        y, cl = _null_panel(rng, mu=1.2)
        power["wcb_mean"] += S.wild_cluster_bootstrap_mean(y, cl, B=399, seed=i)["p_two"] < 0.05
        power["signflip"] += S.sign_flip_permutation(y, cl)["p_two"] < 0.05
    assert all(v / 200 > 0.6 for v in power.values()), power
    one_sided = S.wild_cluster_bootstrap_mean(_null_panel(rng, mu=1.5)[0], np.repeat(np.arange(11), 6), seed=0)
    assert one_sided["p_greater"] < one_sided["p_two"] and one_sided["p_less"] > 0.5
    print("[stats] null rejection at 5% with 11 clusters: "
          + ", ".join(f"{k} {v:.3f}" for k, v in rates.items())
          + f"; CI coverage {cover / reps:.3f}; power at mu=1.2: "
          + ", ".join(f"{k} {v / 200:.2f}" for k, v in power.items()))


def test_stats_small_tests():
    for table in ([[11, 0], [0, 1386]], [[3, 7], [9, 2]], [[0, 5], [5, 0]], [[10, 10], [10, 10]], [[1, 9], [11, 3]]):
        for alt in ("two-sided", "greater", "less"):
            odds, p = S.fisher_exact_2x2(table, alt)
            if sps is not None:
                ref = sps.fisher_exact(table, alt)
                assert abs(p - ref[1]) <= 1e-12 * max(ref[1], 1e-300) + 1e-15, (table, alt, p, ref)
    odds, p = S.fisher_exact_2x2([[11, 1773], [0, 1386]])
    assert math.isinf(odds) and 0.001 < p < 0.01
    assert abs(S.chi2_sf(3.841458820694124, 1) - 0.05) < 1e-12
    assert abs(S.chi2_sf(11.070497693516351, 5) - 0.05) < 1e-12
    if sps is not None:
        for x, df in ((2.3, 5), (9.0, 5), (0.2, 1), (60.0, 3), (1e-4, 10), (31.0, 30)):
            assert abs(S.chi2_sf(x, df) - sps.chi2.sf(x, df)) < 1e-12, (x, df)
    q = S.cochran_q([1.0, 1.0, 1.0], [0.5, 0.2, 1.0])
    assert q["Q"] == 0.0 and abs(q["p"] - 1.0) < 1e-12 and q["I2"] == 0.0 and q["pooled"] == 1.0
    q = S.cochran_q([0.0, 2.0], [1.0, 1.0])
    assert abs(q["Q"] - 2.0) < 1e-12 and abs(q["pooled"] - 1.0) < 1e-12 and abs(q["pooled_se"] - 2 ** -0.5) < 1e-12
    x = [1, 2, 3, 4, 5, 6]
    assert abs(S.spearman(x, [2, 1, 4, 3, 6, 5]) - (1 - 6 * 6 / (6 * 35))) < 1e-12
    if sps is not None:
        a = np.random.default_rng(0).normal(size=40)
        b = np.round(a + np.random.default_rng(1).normal(size=40), 1)
        assert abs(S.spearman(a, b) - sps.spearmanr(a, b)[0]) < 1e-12
    flip = S.sign_flip_permutation(np.ones(22), np.repeat(np.arange(11), 2))
    assert flip["exact"] and flip["n_perm"] == 2048 and abs(flip["p_greater"] - 1 / 2048) < 1e-15
    try:
        S.permutation_corr(np.arange(5.0), np.arange(5.0), [0, 0, 1, 1, 1])
        raise AssertionError("unequal blocks with varying y must raise")
    except ValueError:
        pass
    print("[stats] fisher_exact_2x2, chi2_sf, cochran_q, spearman, exact sign flip")


def _raises(fn, exc=ValueError, match=None):
    try:
        fn()
    except exc as e:
        assert match is None or match in str(e), (match, str(e))
        return str(e)
    raise AssertionError(f"expected {exc.__name__}")


def test_stats_nonfinite():
    """A NaN or inf anywhere must raise, never come back as t = inf, p = 0."""
    rng = np.random.default_rng(6)
    cl = np.repeat(np.arange(11), 4)
    month = np.repeat(rng.normal(size=11), 4)
    X = np.column_stack([np.ones(44), rng.normal(size=44)])
    for bad in (np.nan, np.inf, -np.inf):
        y = rng.normal(size=44)
        y[5] = bad
        _raises(lambda: S.wild_cluster_bootstrap_mean(y, cl, B=99), match="non-finite")
        _raises(lambda: S.wild_cluster_bootstrap_coef(y, X, cl, 1, B=99), match="non-finite")
        _raises(lambda: S.ols_cr1(y, X, cl), match="non-finite")
        _raises(lambda: S.sign_flip_permutation(y, cl), match="non-finite")
        _raises(lambda: S.permutation_corr(y, month, cl, n_perm=99), match="non-finite")
        _raises(lambda: S.permutation_corr(month, y, cl, n_perm=99), match="non-finite")
        Xb = X.copy()
        Xb[3, 1] = bad
        _raises(lambda: S.wild_cluster_bootstrap_coef(rng.normal(size=44), Xb, cl, 1, B=99), match="X has 1")
        _raises(lambda: S.wild_cluster_bootstrap_coef(rng.normal(size=44), pd.DataFrame(Xb, columns=["c", "x"]),
                                                      cl, "x", B=99), match="non-finite")
        _raises(lambda: S.cochran_q([0.1, bad, 0.2], [0.1, 0.1, 0.1]), match="effects has 1")
        _raises(lambda: S.cochran_q([0.1, 0.3, 0.2], [0.1, bad, 0.1]), match="ses has 1")
    y = pd.Series(rng.normal(size=44))
    y.iloc[[1, 7]] = np.nan
    assert "2 non-finite" in _raises(lambda: S.wild_cluster_bootstrap_mean(y, cl, B=99))
    # length mismatches are refused too
    _raises(lambda: S.wild_cluster_bootstrap_mean(np.ones(43), cl, B=99), match="clusters has 44")
    _raises(lambda: S.sign_flip_permutation(np.ones(43), cl), match="clusters has 44")
    _raises(lambda: S.permutation_corr(np.ones(43), np.ones(44), cl), match="x has 43")
    _raises(lambda: S.wild_cluster_bootstrap_coef(np.ones(44), X[:40], cl, 1, B=99), match="X has 40 rows")
    _raises(lambda: S.cochran_q([1.0, 2.0], [1.0]), match="2 effects but 1")
    # finite input still works, also from pandas
    ok = S.wild_cluster_bootstrap_mean(pd.Series(rng.normal(size=44)), pd.Series(cl), B=99)
    assert np.isfinite(ok["t"]) and 0 < ok["p_two"] <= 1 and all(np.isfinite(ok["ci95"]))
    print("[stats] NaN / inf / length mismatch raise ValueError in every bootstrap, permutation and Q test")


# ---------------------------------------------------------------------------
# fixture
# ---------------------------------------------------------------------------

def test_fixture_ground_truth(fx, meta):
    for c in C.list_cells(fx, sysdirs=["react", "qwen"]):
        loaded = c.load()
        amap = c.anon_map()
        fb = set(meta["fallback_dates"][f"{c.run}/{c.universe}/{c.sysdir}"])
        ew = [C.is_equal_weight(C.to_anon(r["target_allocations"], amap), list(amap.values()))
              for r in loaded["rebalances"]]
        assert ew == [r["date"] in fb for r in loaded["rebalances"]], c
    react1 = C.load_react_cell(C.list_cells(fx, runs=["run1"], universes=["mag7"], sysdirs=["react"])[0])
    assert all(C.is_equal_weight(r["target_allocations"], react1["summary"]["universe"])
               for r in react1["rebalances"]), "REACT is EW in every month of (run1, mag7)"
    assert len(meta["fallback_dates"]["run2/mag7/react"]) == 9
    assert all(len(meta["fallback_dates"][f"{r}/{u}/harness"]) == 2 for r in meta["runs"] for u in meta["universes"])
    print("[fixture] REACT/QWEN equal-weight months and HARNESS fallback months match FIXTURE.json")


def _digest(root, suffixes):
    out = {}
    for dirpath, _, names in os.walk(root):
        for name in names:
            if name.endswith(suffixes):
                path = os.path.join(dirpath, name)
                with open(path, "rb") as f:
                    out[os.path.relpath(path, root)] = hashlib.sha256(f.read()).hexdigest()
    return out


def test_fixture_determinism_and_restore():
    import ace_harness.agents as agents_mod
    import ace_harness.llm_client as llm
    import ace_harness.market as market_mod
    from ace_harness import accounting
    H.import_react_script("yesharnessgpt.py")
    cached = {k: id(v) for k, v in H._SCRIPT_MODULES.items()}
    before = (agents_mod.chat, llm._client, market_mod._download_ticker, accounting._git, accounting._utc_now,
              os.environ.get("ACE_PRICE_CACHE"), os.environ.get("SLURM_JOB_ID"), list(sys.argv))
    kw = dict(runs=("run1", "run2"), universes={"mag7": F.DEFAULT_UNIVERSES["mag7"]},
              systems=("memory", "debater_stop", "base", "memlog", "react", "harness"), legacy_schema=True)
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        F.build_fixture(os.path.join(a, "c"), **kw)
        F.build_fixture(os.path.join(b, "c"), **kw)
        suffixes = ("_results.json", "_decisions.jsonl", "_results_raw.json", "_playbook.txt", "_tokens.json",
                    ".pkl", "ASSET_ORDER", "RUN_CONFIG", "COMMIT")
        da, db = _digest(os.path.join(a, "c"), suffixes), _digest(os.path.join(b, "c"), suffixes)
        assert da == db and len(da) > 20
        cells = C.list_cells(os.path.join(a, "c"))
        assert {c.sysdir for c in cells} == set(kw["systems"])
        memlog = [c for c in cells if c.sysdir == "memlog"][0]
        assert memlog.files["results"] and memlog.system == "memory_only"
        for c in cells:
            C.replay_nav(c, check=True)
            if c.kind != "ace":
                continue
            recs = C.read_jsonl(c.files["decisions"])
            if c.sysdir in ("memlog", "base"):  # Stage 1 runs keep the full schema
                assert all("playbook_snapshot" in r for r in recs) == (c.sysdir == "memlog"), c
                assert "info_lag" in C.load_ace_cell(c)["manifest"], c
            else:
                assert all(tuple(r) == F.LEGACY_RECORD_KEYS for r in recs), c
        meta_a = json.load(open(os.path.join(a, "c", "FIXTURE.json")))
        assert meta_a["legacy_schema"] == ["debater_stop", "memory"]
        try:
            F.build_fixture(os.path.join(a, "c"), **kw)
            raise AssertionError("a non-empty root must be refused")
        except FileExistsError:
            pass
    after = (agents_mod.chat, llm._client, market_mod._download_ticker, accounting._git, accounting._utc_now,
             os.environ.get("ACE_PRICE_CACHE"), os.environ.get("SLURM_JOB_ID"), list(sys.argv))
    assert before == after, "build_fixture must restore every global it patches"
    assert {k: id(v) for k, v in H._SCRIPT_MODULES.items()} == cached, "patched ReAct modules must not be cached"
    real = H.import_react_script("yesharnessgpt.py")
    assert not isinstance(real.client, F.ReactFakeClient) and real._download_ticker is not F._no_download
    print("[fixture] deterministic (byte-identical outputs on rebuild, 2024 schema included), base/memlog keep the "
          "full schema, globals restored, ReAct module cache untouched")


def test_fixture_variants(tmp):
    """A run2-only, 40-ticker, full-schema build: run1 features follow the
    run NAME (no dirty run2), more than 32 assets work end to end."""
    root = os.path.join(tmp, "variants")
    tickers = _fake_tickers(40)
    with contextlib.redirect_stdout(io.StringIO()):
        meta = F.build_fixture(root, runs=("run2",), universes={"diversified40": tickers},
                               systems=("memory", "harness", "react"))
    assert meta["jobs"] == {"run2": "1700002"} and meta["legacy_schema"] == []
    run = C.read_run(os.path.join(root, "run2"))
    assert not run["patches"] and run["label_seed"] == 2 and run["asset_order"]["diversified40"] != tickers
    assert len(meta["fallback_dates"]["run2/diversified40/react"]) == 9, "all-EW REACT only in run1"
    for c in C.list_cells(root):
        rep_f, rep_c = C.replay_nav(c, check=True), C.replay_nav(c, prices="cache", check=True)
        assert rep_f["n_decisions"] == rep_c["n_decisions"] == 11
        loaded = c.load()
        if c.kind == "ace":
            assert loaded["manifest"]["git_dirty"] is False and len(loaded["manifest"]["anon_map"]) == 40
            assert all("playbook_snapshot" in r for r in loaded["decisions"]), "full schema by default"
            assert "ASSET_AN" in loaded["decisions"][0]["executed"]
        elif c.sysdir == "harness":
            u = C.universe_for_cell(c, loaded=loaded)
            fb = set(meta["fallback_dates"]["run2/diversified40/harness"])
            for r in loaded["rebalances"]:
                hew = H.react_apply(u, C.equal_weight(u.anon_universe), r["date"])
                assert (hew == C.to_anon(r["target_allocations"], c.anon_map())) == (r["date"] in fb)
    print("[fixture] run2-only build: no dirty tree, no all-EW REACT; 40 tickers build and replay end to end")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", help="use an existing fixture campaign instead of building one")
    args = parser.parse_args()
    t0 = time.time()
    test_tables()
    test_returns_helpers()
    test_stats_small_tests()
    test_stats_closed_form()
    test_stats_calibration()
    test_stats_nonfinite()
    test_fixture_decoding_guard()
    test_many_tickers()
    with tempfile.TemporaryDirectory() as tmp:
        fx = args.fixture or os.path.join(tmp, "campaign")
        if not args.fixture:
            meta = F.build_fixture(fx, legacy_schema=True)
            print(f"[fixture] built {len(C.list_cells(fx))} cells (2024 log schema) in {meta['seconds']}s")
        with open(os.path.join(fx, "FIXTURE.json")) as f:
            meta = json.load(f)
        test_discovery(fx, meta)
        test_price_paths(fx, meta)
        test_universe_and_anon_map(fx)
        test_calendar(fx)
        test_fixture_ground_truth(fx, meta)
        test_replay(fx)
        test_lambda_harness(fx)
        test_react_apply(fx, meta)
        test_pre_overlay_round_trip(fx)
        test_legacy_schema(fx, meta)
        test_source_snapshots(fx)
        test_simulate_nav_info_lag(fx)
        test_tz_aware_frames(fx)
        test_cell_edge_cases(fx, tmp)
        test_fixture_variants(tmp)
    test_fixture_determinism_and_restore()
    print(f"ALL research.common TESTS PASSED ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
