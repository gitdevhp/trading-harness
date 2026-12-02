"""Tests for the Step 0 b modules (ladder, memory_mechanism, lesson_backtest,
regime_evidence, power).

    python3 -m research.tests.test_step0_b [--fixture DIR]

Builds a fixture campaign (research.common.fixture, with BASE and the logged
HARNESS+MEMORY rerun) in a temporary directory unless --fixture points at one,
runs every module end to end, and checks the schema, the integrity identities
(H(p_final) == executed, LambdaHarness(1, on) == executed, the cached harness ==
LambdaHarness bit for bit), the gap decomposition identity, the Fisher test,
the feature and variance-component estimators, the bullet parser, and the
power formulas against Monte Carlo simulation. No GPU, no network.
"""
import argparse
import json
import math
import os
import shutil
import tempfile
import time

import numpy as np
import pandas as pd

from research.common import campaign as C
from research.common import fixture as F
from research.common import harness_replay as H
from research.common import stats as S
from research.step0 import ladder as L
from research.step0 import lesson_backtest as LB
from research.step0 import memory_mechanism as MM
from research.step0 import power as P
from research.step0 import regime_evidence as RE
from research.step0 import report

SYSTEMS = F.DEFAULT_SYSTEMS + ("base", "memlog")
B, PERM = 199, 199


def _strict_json(path):
    def bad(token):
        raise AssertionError(f"{path}: non-JSON constant {token}")
    with open(path) as f:
        return json.loads(f.read(), parse_constant=bad)


def check_schema(out, cid):
    data = _strict_json(os.path.join(out, f"{cid}.json"))
    assert data["check"] == cid, (data["check"], cid)
    assert set(data) >= {"check", "title", "gate", "results"}
    assert set(data["gate"]) == {"rule", "outcome", "decision"}
    assert data["gate"]["rule"] == report.gate_rule(cid) and not data["gate"]["rule"].startswith("MISSING"), cid
    assert isinstance(data["gate"]["decision"], str) and data["gate"]["decision"]
    md = open(os.path.join(out, f"{cid}.md")).read().splitlines()
    assert 5 < len(md) <= 70, (cid, len(md))
    return data


# ---------------------------------------------------------------------------
# End to end on the fixture
# ---------------------------------------------------------------------------

def test_ladder(fx, out):
    t0 = time.time()
    res = L.run(fx, out, boot=B)
    data = check_schema(out, "0.4_ladder")
    integ = data["results"]["integrity"]
    assert integ["passed"] and integ["n_mismatches"] == 0 and integ["n_ace_decisions"] > 0, integ
    assert integ["cached_harness_equals_ConvictionHarness"] is True
    assert integ["max_abs_r_exec_minus_logged_nav_ratio"] < 1e-7  # results.json rounds NAV to the cent
    assert not data["results"]["missing"], data["results"]["missing"]
    incr = data["results"]["increments"]
    assert set(incr) >= {"memory", "debater", "harness", "base"}
    for sysdir in ("memory", "base", "memlog"):
        assert abs(incr[sysdir]["pooled"]["DEBATE"]["mean"]) < 1e-12, "no rounds: p1 = p_final"
    # increments add up: OVERLAY + SELECTION + DEBATE = r_exec - r_EW
    for sysdir, v in incr.items():
        p = v["pooled"]
        lhs = p["OVERLAY"]["mean"] + p["SELECTION"]["mean"] + p["DEBATE"]["mean"]
        assert abs(lhs - (p["r_exec"] - p["r_ew"])) < 1e-9, sysdir
    # HARNESS fallbacks show up as an EW-shaped pre-overlay proposal
    with open(os.path.join(fx, "FIXTURE.json")) as f:
        meta = json.load(f)
    po = data["results"]["harness_pre_overlay"]
    fb = {(k.split("/")[0], k.split("/")[1], d) for k, ds in meta["fallback_dates"].items() if k.endswith("/harness")
          for d in ds}
    near = {(r["run"], r["universe"], r["date"]) for r in po["per_decision"] if r["pre_overlay_shape_l1_from_ew_pp"] < 0.5}
    assert fb <= near, "every HARNESS fallback month is recovered as an equal-weight proposal"
    assert po["max_reproduction_l1_pp"] < 1e-3
    assert data["results"]["sweep_harness_reproduction_max_l1_pp"] < 1e-3
    # path ladder: each ace system's total return is its results.json NAV ratio
    paths = data["results"]["path_ladder_pct"]
    assert all("EW" in e and "H(EW)" in e for e in paths.values())
    sweep = data["results"]["sweep"]
    assert set(sweep["pooled_memory_minus_twin"]) == {"final|exposure_on", "final|exposure_off", "p1|exposure_on",
                                                      "p1|exposure_off"}
    print(f"[ladder] schema, integrity (H(p_final) == executed on {integ['n_ace_decisions']} decisions), "
          f"increments add up, HARNESS fallbacks recovered ({time.time() - t0:.1f}s)")
    return res


def test_lambda_harness_reproduces_executed(fx):
    camp = L.Campaign(fx)
    n, rng = 0, np.random.default_rng(0)
    for cell in camp.cells:
        if cell.kind != "ace":
            continue
        rows = camp.rows(cell)
        hc = camp.harness(rows[0]["u"])
        for r in rows:
            lh = H.LambdaHarness(r["u"], 1.0, True, r["params"])
            out = lh.apply(r["p_final"], r["date"])
            assert C.l1_pp(out, r["executed"]) < 1e-9, (cell, r["date"])
            assert abs(L.net(out, r["pre"], r["rets"]) - r["r_exec"]) < 1e-12
            # the cached harness performs LambdaHarness's arithmetic exactly, at every setting
            props = [r["p_final"], r["p1"], C.equal_weight(r["u"].anon_universe)]
            w = {a: float(rng.uniform(0, 30)) for a in r["u"].anon_universe} | {"CASH": float(rng.uniform(0, 40))}
            props.append(w)
            for p in props:
                for lam in L.LAMBDAS:
                    for exp in (True, False):
                        ref = H.LambdaHarness(r["u"], lam, exp, r["params"]).apply(p, r["date"])
                        assert hc.apply(p, r["date"], lam, exp, r["params"]) == ref, (cell, r["date"], lam, exp)
            n += 1
        if n > 120:
            break
    print(f"[ladder] LambdaHarness(1, on) reproduces executed weights and returns; cached harness == "
          f"LambdaHarness bit for bit at every lam/exposure ({n} decisions)")


def test_memory(fx, out):
    t0 = time.time()
    MM.run(fx, out, boot=B, n_perm=PERM)
    data = check_schema(out, "0.5_memory")
    res = data["results"]
    assert not res["missing"], res["missing"]
    dec = res["decomposition"]
    assert dec["pairs"] and dec["pooled"]
    for name, v in dec["pairs"].items():
        assert v["max_identity_error"] < 1e-12, name
        m = v["mean_pp"]
        assert abs(m["exposure"]["mean"] + m["selection"]["mean"] + m["cost"]["mean"] - m["gap"]["mean"]) < 1e-9
    sh = dec["pooled"]["share_of_gap"]
    assert abs(sh["exposure"] + sh["selection"] + sh["cost"] - 1.0) < 1e-9
    # (ii) ADAP equals DEBATER+STOP before its memory is first shown (the fixture LLM is deterministic)
    adap = res["adap_first_exposure"]
    assert adap["n_cells"] == 6 and all(c["identical_before"] for c in adap["cells"] if c["n_before"])
    assert abs(adap["mean_before"]["mean"]) < 1e-12
    # (iii) month-1 placebo: identical prompts give identical month-1 proposals
    plc = res["month1_placebo"]
    ref = plc["reference debater-debater_stop"]
    assert ref["n"] == 6 and ref["n_identical"] == 6 and ref["all_same_state"]
    assert plc["memory-base"]["all_same_state"] and plc["memory_month1_saw_empty_line"]["n_with_empty_line"] == 6
    # (iv) critic: Fisher table recomputed from the raw logs
    tab = {True: [0, 0], False: [0, 0]}
    for cell in C.list_cells(fx):
        if cell.sysdir not in MM.CRITIC_SYSDIRS:
            continue
        for rec in C.read_jsonl(cell.files["decisions"]):
            saw = MM._saw_memory(cell.sysdir, rec)
            for rd in rec["rounds"]:
                if rd.get("reviewed"):
                    acc = rd.get("verdict") == "accept" and rd.get("parse_ok") is True
                    tab[saw][0 if acc else 1] += 1
    fz = res["critic"]["fisher_accepts_vs_memory_seen"]
    assert [fz["table"]["saw_memory"]["accept"], fz["table"]["saw_memory"]["not_accept"]] == tab[True]
    assert [fz["table"]["no_memory"]["accept"], fz["table"]["no_memory"]["not_accept"]] == tab[False]
    assert abs(fz["p_two_sided"] - S.fisher_exact_2x2([tab[True], tab[False]])[1]) < 1e-12
    # (v) truncations: sidecar totals
    tr = res["truncations"]
    assert set(tr["solver_rate"]) >= {"memory", "debater", "base"} and all(v == 0 for v in tr["solver_rate"].values())
    # (vi) confirmation rows
    conf = res["confirmation"]
    assert conf["n_decisions"] > 0 and all(0 <= r["rate"] <= 1 for r in conf["rows"])
    print(f"[memory] schema, decomposition identity, ADAP pre-exposure identity, month-1 placebo, Fisher table "
          f"from raw logs, truncations, confirmation ({time.time() - t0:.1f}s)")


def test_decomposition_identity_synthetic():
    rng = np.random.default_rng(1)
    for _ in range(200):
        assets = ["ASSET_A", "ASSET_B", "ASSET_C"]
        rets = {a: float(rng.normal(0, 0.08)) for a in assets}
        rows = []
        for _k in range(2):
            x = {a: float(rng.uniform(0, 40)) for a in assets}
            x["CASH"] = 100 - sum(x.values()) if sum(x.values()) < 100 else 0.0
            pre = {a: float(rng.uniform(0, 40)) for a in assets} | {"CASH": 0.0}
            rows.append({"executed": x, "rets": rets, "r_exec": L.net(x, pre, rets)})
        (em, sm, rm, fm), (et, st, rt, ft) = MM._components(rows[0]), MM._components(rows[1])
        gap = rm - rt
        assert abs((em - et) * st + em * (sm - st) - (fm - ft) - gap) < 1e-14
    print("[memory] gap = exposure + selection + cost exactly on 200 random pairs")


def test_fisher_known():
    for table, p_two, p_greater in (([[8, 2], [1, 5]], 0.034965034965034975, 0.024475524475524483),
                                    ([[11, 1758], [0, 1386]], 0.0034398130918382296, 0.0016984901321600212),
                                    ([[3, 1], [1, 3]], 0.48571428571428565, 0.24285714285714283)):
        assert abs(S.fisher_exact_2x2(table)[1] - p_two) < 1e-12, table
        assert abs(S.fisher_exact_2x2(table, "greater")[1] - p_greater) < 1e-12, table
    print("[memory] Fisher exact test matches scipy on known tables (incl. the plan's 11/1769 vs 0/1386)")


def test_lesson(fx, out):
    t0 = time.time()
    LB.run(fx, out)
    data = check_schema(out, "0.5b_lesson_backtest")
    res = data["results"]
    assert res["n_bullets"] > 0 and res["parse_rate"] is not None and not res["missing"]
    for b in res["bullets"]:
        if b.get("backtest"):
            for w in ("pre", "in"):
                bt = b["backtest"][w]
                assert all((m < "2024-01") == (w == "pre") for m in bt["months"]), "windows do not overlap"
    o = data["gate"]["outcome"]
    assert o["n_pass_both"] == sum(b["passes_both"] for b in res["bullets"])
    print(f"[lesson] schema, {res['n_bullets']} bullets, parse rate {res['parse_rate']:.2f}, windows disjoint "
          f"({time.time() - t0:.1f}s)")


def test_parser():
    cases = {
        "Rule 48ae922105: cap at 7% when 1M-Vol > 30%": ([("1M-Vol", ">", 30.0)], -1),
        "When 6M-Mom > 15% AND price is above both 50d-SMA and 200d-SMA, strong trending regime justifies a "
        "position >= 12%": ([("6M-Mom", ">", 15.0), ("SMA50", "above", None), ("SMA200", "above", None)], +1),
        "When 1M-Mom and 6M-Mom are both positive and price is above 200d-SMA, momentum is confirmed - sizing up to "
        "15% is warranted": ([("1M-Mom", ">", 0.0), ("6M-Mom", ">", 0.0), ("SMA200", "above", None)], +1),
        "When price is below 200d-SMA AND 6M-Mom < -5%, regime is bearish - cap that asset at 5% or less":
            ([("6M-Mom", "<", -5.0), ("SMA200", "below", None)], -1),
        "When 1M-Vol > 35% on an asset already allocated >= 15%, reduce to under 10% to control tail risk":
            ([("1M-Vol", ">", 35.0)], -1),
        "Overweight assets with 6M-Mom between 10% and 30% and 1M-Vol under 25%":
            ([("6M-Mom", ">=", 10.0), ("6M-Mom", "<=", 30.0), ("1M-Vol", "<", 25.0)], +1),
        "Raise cash to 20% when 6M-Mom < 0": ([("6M-Mom", "<", 0.0)], -1),
        "Trim positions where 1-month momentum exceeds 20% and price is far above its 20-day SMA":
            ([("1M-Mom", ">", 20.0), ("SMA20", "above", None)], -1),
    }
    for text, (conds, direction) in cases.items():
        rule, reason = LB.parse_bullet(text)
        assert rule is not None, (text, reason)
        got = {(c["field"], c["op"], c.get("value")) for c in rule["conditions"]}
        assert got == set(conds), (text, got)
        assert rule["direction"] == direction, text
    for text, reason in (("When the majority of assets show price below 50d-SMA, raise CASH above 20%",
                          "universe-level condition"),
                         ("If the 50d-SMA is above the 200d-SMA, increase weight", "SMA compared with another SMA"),
                         ("Monthly 15bps fee means turnover above 60% costs over 9bps net drag", "no screener condition"),
                         ("When 1M-Vol is elevated, cut exposure", "screener field without a readable threshold"),
                         ("Rotate between 6M-Mom > 10% names and reduce laggards with 1M-Mom < -5% while adding "
                          "winners", "both directions")):
        rule, got = LB.parse_bullet(text)
        assert rule is None and got.startswith(reason), (text, got)
    c = LB.parse_bullet("Concentrate in names with 6M-Mom > 30% or 1M-Mom > 10%")[0]
    assert c["combine"] == "or"
    print(f"[lesson] bullet parser: {len(cases)} rule forms parsed, 5 unparseable forms rejected with reasons")


def test_screener_fields(fx):
    camp = L.Campaign(fx)
    cell = [c for c in camp.cells if c.kind == "ace"][0]
    u = camp.universe(cell)
    for d in ("2023-03-01", "2023-08-01", "2024-06-03"):
        fields = LB.screener_fields(u, d)
        for a in u.anon_universe:
            t = u.reverse_map[a]
            c = u.data_cache[a].loc[:d]["Close"]
            cp = float(c.iloc[-1])
            exp = {"Price": cp, "SMA20": float(c.tail(20).mean()) if len(c) >= 20 else cp,
                   "SMA200": float(c.tail(200).mean()) if len(c) >= 200 else cp,
                   "6M-Mom": (cp / float(c.iloc[-126]) - 1) * 100 if len(c) >= 126 else 0.0,
                   "1M-Vol": float(c.tail(21).pct_change().std() * math.sqrt(252) * 100) if len(c) >= 21 else 0.0}
            for k, v in exp.items():
                assert abs(fields[t][k] - v) <= 0.005 + 1e-9, (d, t, k, fields[t][k], v)
            assert fields[t]["n_closes"] == len(c)
    rule = LB.parse_bullet("When 6M-Mom > 0%, size up")[0]
    early = LB.screener_fields(u, "2023-03-01")
    assert not LB.rule_computable(rule, early), "6M-Mom needs 126 closes"
    print("[lesson] screener fields equal the production formulas (as printed); computability by history")


def test_regime(fx, out):
    t0 = time.time()
    RE.run(fx, out, boot=B, n_perm=PERM)
    data = check_schema(out, "0.6_regimes")
    res = data["results"]
    assert not res["missing"], res["missing"]
    assert "debater-debater_stop" in res["pairs"] and "memory pooled" in res["pairs"]
    plc = res["pairs"]["debater-debater_stop"]["slopes"]
    assert all(s.get("p_wcb") is not None and s.get("p_perm") is not None for s in plc.values())
    assert data["gate"]["outcome"]["placebo_rejection_rate"] == np.mean([s["p_wcb"] < 0.05 for s in plc.values()])
    assert res["position_bias"]["canonical_run"] == "run1"
    assert res["mde"]["pair"].startswith("memory-") and res["mde"]["mde_pp"] > 0
    feats = {(r["universe"], r["date"]): r for r in res["features"]}
    assert all(r["PERSIST3"] is not None and r["DISP"] is not None for r in feats.values())
    # variants: ids and the lag-1 features equal lag-0 features one trading day earlier
    RE.run(fx, out, exclude_runs=("run1",), boot=B, n_perm=PERM)
    ex = check_schema(out, "0.6_regimes_excl_run1")
    assert ex["results"]["variant"]["runs"] == ["run2", "run3"]
    assert ex["gate"]["decision"].count("not applicable") == 1  # position bias needs the canonical run
    RE.run(fx, out, info_lag=1, boot=B, n_perm=PERM)
    lag = check_schema(out, "0.6_regimes_lag1")
    camp = L.Campaign(fx)
    ft0 = RE.FeatureTable(camp, 0)
    cell = [c for c in camp.cells if c.kind == "ace" and c.universe == "mag7"][0]
    days = camp.universe(cell).common_trading_days()
    for r in lag["results"]["features"][:5]:
        prev = days[days.index(r["date"]) - 1]
        f0 = ft0.at(r["universe"], prev)
        for k in RE.FEATURES:
            assert (f0[k] is None and r[k] is None) or abs(f0[k] - r[k]) < 1e-9, (k, r["date"])
    print(f"[regime] schema (3 variants), placebo calibration, permutation p, lag-1 features = lag-0 features of "
          f"the previous day ({time.time() - t0:.1f}s)")


def test_features_synthetic():
    rng = np.random.default_rng(3)
    n_days, n_assets = 300, 6
    # persistent cross-section: asset a drifts at its own fixed rate every day
    drift = np.linspace(-0.002, 0.003, n_assets)
    Pm = 100 * np.cumprod(1 + drift + 1e-6 * rng.standard_normal((n_days, n_assets)), axis=0)
    f = RE.features_at(Pm, n_days - 1)
    assert f["PERSIST3"] > 0.99, f["PERSIST3"]
    assert f["BREADTH"] == 0.5 or 0 <= f["BREADTH"] <= 1
    # identical assets: correlation 1, dispersion 0, breadth all-or-none
    base = 100 * np.cumprod(1 + 0.01 * rng.standard_normal(n_days))
    same = np.repeat(base[:, None], n_assets, axis=1)
    g = RE.features_at(same, n_days - 1)
    assert abs(g["CORR63"] - 1) < 1e-12 and abs(g["DISP"]) < 1e-9 and g["BREADTH"] in (0.0, 1.0)
    e = base[1:] / base[:-1] - 1
    assert abs(g["UVOL21"] - np.std(e[-21:], ddof=1) * math.sqrt(252) * 100) < 1e-9
    assert abs(g["VOLSHOCK"] - g["UVOL21"] / (np.std(e[-252:], ddof=1) * math.sqrt(252) * 100)) < 1e-9
    lvl = np.concatenate([[1.0], np.cumprod(1 + e)])
    assert abs(g["TREND"] - (lvl[-1] / lvl[-200:].mean() - 1) * 100) < 1e-9
    short = RE.features_at(Pm, 50)
    assert short["PERSIST3"] is None and short["CORR63"] is None and short["DISP"] is not None
    print("[regime] feature definitions on synthetic closes (persistence 1, correlation 1, vol, trend)")


def test_variance_components():
    rng = np.random.default_rng(4)
    sm, su, sr, sru, se = 0.5, 0.4, 0.3, 0.35, 1.0
    est = []
    for _ in range(40):
        runs, unis, months = 6, 12, 24
        a, b, c = rng.normal(0, sm, months), rng.normal(0, su, unis), rng.normal(0, sr, runs)
        g = rng.normal(0, sru, (runs, unis))
        recs = [{"run": f"r{r}", "universe": f"u{u}", "month": f"m{m:02d}",
                 "d": a[m] + b[u] + c[r] + g[r, u] + rng.normal(0, se)}
                for r in range(runs) for u in range(unis) for m in range(months)]
        est.append(RE.variance_components(pd.DataFrame(recs))["variance_pp2"])
    mean = {k: np.mean([e[k] for e in est]) for k in est[0]}
    for k, true in (("month", sm ** 2), ("universe", su ** 2), ("run", sr ** 2), ("run_universe", sru ** 2),
                    ("residual", se ** 2)):
        assert abs(mean[k] - true) < 0.35 * true + 0.02, (k, mean[k], true)
    print("[regime] method-of-moments variance components recover simulated month/universe/run/run:universe/"
          "residual variances")


def test_block_permutation():
    rng = np.random.default_rng(5)
    months = [f"2024-{m:02d}" for m in range(2, 8)]  # 6 blocks: exact (720 permutations)
    unis = ["u1", "u2"]
    table = {(u, m): float(rng.normal()) for u in unis for m in months}
    xs, us, ms = [], [], []
    for u in unis:
        for m in months:
            for _ in range(2):
                xs.append(table[(u, m)] + float(rng.normal(0, 0.5)))
                us.append(u)
                ms.append(m)
    res = L.month_block_perm_corr(xs, us, ms, table, n_perm=9999)
    assert res["exact"] and res["n_perm"] == 720
    import itertools
    y = np.array([table[(u, m)] for u, m in zip(us, ms)])
    assert abs(res["r"] - S.spearman(xs, y)) < 1e-12
    cnt = 0
    for perm in itertools.permutations(range(len(months))):
        mp = {months[i]: months[perm[i]] for i in range(len(months))}
        ys = [table[(u, mp[m])] for u, m in zip(us, ms)]
        cnt += abs(S.spearman(xs, ys)) >= abs(res["r"]) - 1e-12
    assert abs(res["p_two"] - cnt / 720) < 1e-12
    print("[stats] month-block permutation correlation equals brute-force enumeration")


def test_no_base(tmp):
    """The real Step 0 situation: no BASE cells, so HARNESS+MEMORY's twin is the ReAct HARNESS cell."""
    fx = os.path.join(tmp, "nobase")
    F.build_fixture(fx, runs=("run1", "run2"), universes={"mag7": F.DEFAULT_UNIVERSES["mag7"]},
                    systems=("harness", "memory", "debater", "debater_stop", "adap"))
    out = os.path.join(tmp, "out_nobase")
    L.run(fx, out, boot=B)
    MM.run(fx, out, boot=B, n_perm=PERM)
    RE.run(fx, out, boot=B, n_perm=PERM)
    lad = check_schema(out, "0.4_ladder")
    sw = lad["gate"]["outcome"]["sweep"]
    assert sw["pairs"] == ["memory-harness", "adap-debater_stop"] and sw["logged_only_pairs"] == ["adap-debater_stop"]
    assert lad["results"]["integrity"]["passed"] and lad["results"]["sweep_harness_reproduction_max_l1_pp"] < 1e-3
    assert lad["results"]["integrity"]["harness_replay_reproduces_nav"]["n_ok"] == 2
    mem = check_schema(out, "0.5_memory")
    pair = mem["results"]["decomposition"]["pairs"]["memory-harness"]
    assert pair["n"] == 22 and pair["max_identity_error"] < 1e-12
    reg = check_schema(out, "0.6_regimes")
    assert reg["results"]["mde"]["pair"] == "memory-harness"
    print("[no BASE] HARNESS+MEMORY is paired with the ReAct HARNESS cell (rebuilt proposals in the sweep, "
          "logged-only sensitivity without it)")


def test_missing_files(fx, tmp):
    """A campaign with missing pieces still yields every JSON, naming what is missing."""
    broken = os.path.join(tmp, "broken")
    shutil.copytree(fx, broken)
    for name in os.listdir(os.path.join(broken, "price_cache")):
        if "__ALFA__" in name and name.startswith("ace"):
            os.remove(os.path.join(broken, "price_cache", name))
    os.remove(C.list_cells(broken, runs=["run2"], universes=["mag7"], sysdirs=["memory"])[0].files["tokens"])
    out = os.path.join(tmp, "out_broken")
    L.run(broken, out, boot=B)
    MM.run(broken, out, boot=B, n_perm=PERM)
    LB.run(broken, out)
    RE.run(broken, out, boot=B, n_perm=PERM)
    for cid in ("0.4_ladder", "0.5_memory", "0.5b_lesson_backtest", "0.6_regimes"):
        d = check_schema(out, cid)
        assert any("ALFA" in m or "missing" in m for m in d["results"]["missing"]), cid
    empty = os.path.join(tmp, "empty")
    os.makedirs(empty)
    out2 = os.path.join(tmp, "out_empty")
    L.run(empty, out2, boot=B)
    MM.run(empty, out2, boot=B, n_perm=PERM)
    LB.run(empty, out2)
    RE.run(empty, out2, boot=B, n_perm=PERM)
    P.run(out2)
    for cid in ("0.4_ladder", "0.5_memory", "0.5b_lesson_backtest", "0.6_regimes", "power"):
        d = check_schema(out2, cid)
        assert "not applicable" in d["gate"]["decision"], (cid, d["gate"]["decision"])
    print("[robustness] missing price files and sidecars are named, not fatal; an empty campaign gives "
          "'not applicable' decisions")


# ---------------------------------------------------------------------------
# power
# ---------------------------------------------------------------------------

def test_power_formulas():
    rng = np.random.default_rng(6)
    design = P.study4_design()
    s = P.design_summary(design)
    assert s["N"] == 408 and s["n_months"] == 21 and s["n_streams"] == 24
    assert abs(P.heldout_mde(0.3, 1.2)["se"] - 0.0909) < 5e-4 and abs(P.heldout_mde(0.3, 1.2)["mde"] - 0.226) < 1e-3
    months = np.array([d[0] for d in design])
    unis = np.array([d[1] for d in design])
    streams = pd.factorize(pd.Series([str(d[2]) for d in design]))[0]
    sm, se_, su, ss = 0.4, 1.3, 0.2, 0.3
    R = 4000
    means = np.empty(R)
    for i in range(R):
        d = (rng.normal(0, sm, 21)[months] + rng.normal(0, su, 8)[unis] + rng.normal(0, ss, 24)[streams]
             + rng.normal(0, se_, len(design)))
        means[i] = d.mean()
    se_formula = P.paired_mean_se(design, sm, se_, su, ss)
    assert abs(means.std() / se_formula - 1) < 0.05, (means.std(), se_formula)
    # rejection rate at the MDE is the nominal power (known-SE z test, month shocks only)
    se0 = P.paired_mean_se(design, sm, se_)
    delta = P.mde(se0)
    zc = P.quantile(0.95)
    rej = 0
    for _ in range(R):
        d = delta + rng.normal(0, sm, 21)[months] + rng.normal(0, se_, len(design))
        rej += d.mean() / se0 > zc
    assert abs(rej / R - 0.80) < 0.025, rej / R
    # with the month-clustered SE estimated from the data, the test is close to nominal size
    rej0 = 0
    for _ in range(600):
        d = rng.normal(0, sm, 21)[months] + rng.normal(0, se_, len(design))
        sums = np.bincount(months, weights=d - d.mean(), minlength=21)
        se_hat = math.sqrt(21 / 20 * (sums ** 2).sum()) / len(d)
        rej0 += d.mean() / se_hat > P.quantile(0.95, 20)
    assert rej0 / 600 < 0.09, rej0 / 600
    print(f"[power] SE formula vs simulation {means.std() / se_formula:.3f}; power at the MDE {rej / R:.3f} "
          f"(nominal 0.80); clustered-SE size {rej0 / 600:.3f}")


def test_noninferiority_and_budget():
    rng = np.random.default_rng(7)
    design = P.study4_design()
    months = np.array([d[0] for d in design])
    N = len(design)
    for act, eff in ((0.10, -1.0), (0.25, -0.5), (0.5, -0.25)):
        th = P.noninferiority(act, eff, 1.4, 0.3, design)
        R = 3000
        means = np.empty(R)
        for i in range(R):
            A = rng.random(N) < act
            vg = A * (eff + rng.normal(0, 0.3, 21)[months] + rng.normal(0, 1.4, N))
            means[i] = vg.mean()
        assert abs(means.mean() - th["mean"]) < 0.01
        assert abs(means.std() / th["se"] - 1) < 0.06, (act, eff, means.std(), th["se"])
        emp = np.mean(means - P.quantile(0.95) * th["se"] > P.NI_MARGIN)
        assert abs(emp - th["p_pass"]) < 0.03, (act, eff, emp, th["p_pass"])
    assert abs(P.noninferiority(0.10, -1.0, 1.4, 0.3)["p_pass"] - 0.97) < 0.01  # the plan's example
    # Spearman's null variance is 1/(n-1); the evidence budget's pooled-IC SD matches simulation
    n = 12
    rhos = [S.spearman(rng.normal(size=n), rng.normal(size=n)) for _ in range(4000)]
    assert abs(np.var(rhos) * (n - 1) - 1) < 0.06
    ic, sd, U = 0.10, 0.10, 4
    b = P.evidence_budget(ic, sd, n, U)
    sims = []
    for _ in range(1500):
        icm = rng.normal(ic, sd)
        vals = []
        for _u in range(U):
            x = rng.normal(size=n)
            y = icm * x + math.sqrt(max(1 - icm ** 2, 0.0)) * rng.normal(size=n)
            vals.append(S.spearman(x, y))
        sims.append(np.mean(vals))
    assert abs(np.std(sims) / b["per_month_sd"] - 1) < 0.08, (np.std(sims), b["per_month_sd"])
    assert abs(P.t_after(b["months"], ic, sd, n, U) - 3.0) < 1e-9
    print("[power] non-inferiority dilution mean/SE/pass probability vs simulation; Spearman null variance; "
          "evidence-budget per-month SD vs simulation")


def test_power_cli(tmp):
    src = os.path.join(tmp, "pw")
    os.makedirs(src)

    def write(name, data):
        with open(os.path.join(src, name), "w") as f:
            json.dump(data, f)

    write("0.6_regimes.json", {"check": "0.6_regimes", "gate": {}, "results": {"mde": {
        "pair": "memory-harness", "inputs": {"sigma_month": 0.3, "sigma_e": 1.2, "sigma_stream": 0.1,
                                             "sigma_universe": 0.0}}}})
    write("0.6_regimes_excl_run1.json", {"check": "0.6_regimes_excl_run1", "gate": {}, "results": {"mde": {
        "pair": "memory-harness", "inputs": {"sigma_month": 0.9, "sigma_e": 3.0, "sigma_stream": 0.1,
                                             "sigma_universe": 0.0}}}})
    res = P.run(src)
    assert res["gate"]["outcome"]["scenario"] == "0.6_path_level"
    assert abs(res["gate"]["outcome"]["mde_pp"] - P.heldout_mde(0.3, 1.2)["mde"]) < 1e-12
    assert "keep 8 universes" in res["gate"]["decision"]
    write("0.7_same_state_noise.json", {"check": "0.7_same_state_noise",
                                        "gate": {"outcome": {"sigma_shadow_pp": 2.0}}, "results": {}})
    res = P.run(src)
    assert res["gate"]["outcome"]["scenario"] == "0.7_same_state"
    assert res["gate"]["outcome"]["inputs"] == {"sigma_month": 0.3, "sigma_e": 2.0, "sigma_stream": 0.0,
                                                "sigma_universe": 0.0}
    write("0.1_integrity.json", {"check": "0.1_integrity", "gate": {"outcome": {"run1": {"verdict": "exclude"},
                                                                                 "run2": {"verdict": "clean"}}}})
    res = P.run(src)
    assert res["results"]["measured"]["regime_file"] == "0.6_regimes_excl_run1.json"
    assert res["gate"]["outcome"]["inputs"]["sigma_month"] == 0.9 and "add the next 2 baskets" in res["gate"]["decision"]
    assert P.main(["--out", os.path.join(tmp, "pw2"), "--from", src, "--campaign", "unused"]) == 0
    check_schema(os.path.join(tmp, "pw2"), "power")
    print("[power] CLI reads 0.6 (primary variant chosen by 0.1) and 0.7 outputs; gate decision follows the MDE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", help="existing fixture campaign built with systems incl. base and memlog")
    args = ap.parse_args()
    t0 = time.time()
    test_fisher_known()
    test_parser()
    test_decomposition_identity_synthetic()
    test_features_synthetic()
    test_variance_components()
    test_block_permutation()
    test_power_formulas()
    test_noninferiority_and_budget()
    with tempfile.TemporaryDirectory() as tmp:
        fx = args.fixture
        if not fx:
            fx = os.path.join(tmp, "campaign")
            meta = F.build_fixture(fx, systems=SYSTEMS)
            print(f"[fixture] built {len(C.list_cells(fx))} cells in {meta['seconds']}s")
        out = os.path.join(tmp, "out")
        test_ladder(fx, out)
        test_lambda_harness_reproduces_executed(fx)
        test_memory(fx, out)
        test_lesson(fx, out)
        test_screener_fields(fx)
        test_regime(fx, out)
        P.main(["--out", out, "--campaign", fx])
        check_schema(out, "power")
        test_power_cli(tmp)
        test_missing_files(fx, tmp)
        test_no_base(tmp)
    print(f"ALL research.step0 b TESTS PASSED ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
