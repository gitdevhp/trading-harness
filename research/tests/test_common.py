"""Tests for research/common (campaign, harness_replay, stats, fixture).

    python3 -m research.tests.test_common [--fixture DIR]

Builds the fixture campaign in a temporary directory (about 30 s) unless
--fixture points at one built by `python3 -m research.common.fixture DIR`.
No GPU, no network, no real prices.
"""
import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import random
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
                              "debater_stop", "base", "memlog"}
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
    before = (agents_mod.chat, llm._client, market_mod._download_ticker, accounting._git, accounting._utc_now,
              os.environ.get("ACE_PRICE_CACHE"), os.environ.get("SLURM_JOB_ID"), list(sys.argv))
    kw = dict(runs=("run1", "run2"), universes={"mag7": F.DEFAULT_UNIVERSES["mag7"]},
              systems=("memory", "debater_stop", "base", "memlog", "react", "harness"))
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
        try:
            F.build_fixture(os.path.join(a, "c"), **kw)
            raise AssertionError("a non-empty root must be refused")
        except FileExistsError:
            pass
    after = (agents_mod.chat, llm._client, market_mod._download_ticker, accounting._git, accounting._utc_now,
             os.environ.get("ACE_PRICE_CACHE"), os.environ.get("SLURM_JOB_ID"), list(sys.argv))
    assert before == after, "build_fixture must restore every global it patches"
    print("[fixture] deterministic (byte-identical outputs on rebuild), base/memlog cells, globals restored")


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
    with tempfile.TemporaryDirectory() as tmp:
        fx = args.fixture or os.path.join(tmp, "campaign")
        if not args.fixture:
            meta = F.build_fixture(fx)
            print(f"[fixture] built {len(C.list_cells(fx))} cells in {meta['seconds']}s")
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
    test_fixture_determinism_and_restore()
    print(f"ALL research.common TESTS PASSED ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
