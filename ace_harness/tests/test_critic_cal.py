"""Offline tests for the calibrated rubric critic (critic_cal.py) and
ConvictionHarness.explain(). No LLM, no network.
Run: python -m ace_harness.tests.test_critic_cal
"""
import contextlib
import copy
import hashlib
import io
import json
import os
import random
import re
import tempfile

import numpy as np
import pandas as pd

from ace_harness.tests import cal_util
from ace_harness.tests import golden_util as gu

_NATIVE = (bool, int, float, str, type(None))


def _assert_native(obj, where="value"):
    """Every leaf is a Python bool/int/float/str/None; containers are dict/list."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert isinstance(k, str), f"{where}: non-str key {k!r}"
            _assert_native(v, f"{where}[{k!r}]")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_native(v, f"{where}[{i}]")
    else:
        assert type(obj) in _NATIVE, f"{where}: {type(obj).__module__}.{type(obj).__name__} is not Python-native"


def _universe(tickers, seed, drifts=None, noise=0.015, n_days=520, info_lag=0):
    """Like golden_util.make_universe, with per-asset drift/noise control."""
    from ace_harness.market import MarketUniverse
    rng = np.random.default_rng(seed)
    u = MarketUniverse(list(tickers), info_lag=info_lag)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    for i, anon in enumerate(u.anon_universe):
        drift = drifts[i] if drifts is not None else 0.0002 + 0.0003 * (i % 3)
        sd = noise[i] if isinstance(noise, (list, tuple)) else noise
        prices = 100 * np.cumprod(1 + rng.normal(drift, sd, n_days))
        u.data_cache[anon] = pd.DataFrame({"Open": prices, "Close": prices}, index=dates)
    return u


def _tickers(n):
    return [f"T{i:02d}" for i in range(n)]


def _state(u, weights=None, value=1_000_000.0):
    n = len(u.anon_universe)
    alloc = dict(weights) if weights else {a: 100.0 / n for a in u.anon_universe} | {"CASH": 0.0}
    return {"cash": 12345.0, "cash_pct": alloc.get("CASH", 0.0), "portfolio_value": value, "allocations_pct": alloc}


def _random_proposal(rng, assets):
    w = {a: (0.0 if rng.random() < 0.35 else rng.uniform(0.5, 40.0)) for a in assets}
    if rng.random() < 0.08:
        w = {a: 0.0 for a in assets}
    w["CASH"] = rng.choice([0.0, 0.0, rng.uniform(0.0, 40.0)])
    total = sum(w.values())
    return {k: v / total * 100.0 for k, v in w.items()} if total > 0 else {a: 0.0 for a in assets} | {"CASH": 100.0}


class ScriptChat:
    """agents.chat stub: replies from a list (or a callable), records each request."""

    def __init__(self, replies):
        self.replies = replies
        self.requests = []

    def __call__(self, model, messages, temperature=0.0, max_tokens=700, stop=None):
        self.requests.append({"model": model, "messages": copy.deepcopy(messages), "temperature": temperature,
                              "max_tokens": max_tokens, "stop": stop})
        if callable(self.replies):
            out = self.replies(len(self.requests), messages)
        else:
            out = self.replies[len(self.requests) - 1]
        return out if isinstance(out, str) else json.dumps(out)


@contextlib.contextmanager
def _patched_chat(stub):
    import ace_harness.agents as agents_mod
    saved = agents_mod.chat
    agents_mod.chat = stub
    try:
        yield stub
    finally:
        agents_mod.chat = saved


def _reply(**kw):
    base = {"C1": 3, "C3": 2, "C4": 4,
            "deviation": {"asset": "ASSET_B", "direction": "overweight", "metric": "6M-Mom", "value": "-8.00%"},
            "feedback": "Cut ASSET_B: 6M-Mom is -8.00%.",
            "lessons": [{"lesson": "When 6M-Mom < -5% and price is below 200d-SMA, cap the asset at 5%",
                         "confidence": "high"}],
            "should_store": True, "cited_id": "", "should_refine": True}
    for k, v in kw.items():
        if v is cal_util.DROP:
            base.pop(k, None)
        else:
            base[k] = v
    return json.dumps(base)


# --- 1. explain() ---------------------------------------------------------------
def _recompose(ex, p, assets):
    """Rebuild apply()'s output from explain()'s parts."""
    out = {}
    for a in assets:
        w = float(p.get(a, 0.0))
        out[a] = max(0.0, w * ex["multiplier"][a]) * ex["vol_scale"] * ex["breadth_multiplier"]
    total_assets = sum(out.values())
    cash = max(0.0, 100.0 - total_assets)
    total = total_assets + cash
    if total <= 0:
        return {a: 0.0 for a in assets} | {"CASH": 100.0}
    return {k: v / total * 100.0 for k, v in (out | {"CASH": cash}).items()}


def test_explain_recomposes_apply():
    from ace_harness.risk_harness import ConvictionHarness
    universes = [gu.make_universe(), _universe(_tickers(12), seed=3), _universe(_tickers(30), seed=11),
                 _universe(_tickers(8), seed=5, noise=0.03), _universe(_tickers(6), seed=9, info_lag=1)]
    dates = ["2023-06-01", "2024-03-01", "2024-09-03", "2024-12-02"]
    rng = random.Random(20261230)
    n_checked = 0
    for u in universes:
        h = ConvictionHarness(u)
        params0 = copy.deepcopy(h.params)
        assets = list(u.anon_universe)
        for _ in range(40):
            date = rng.choice(dates)
            p = _random_proposal(rng, assets)
            p_copy = copy.deepcopy(p)
            before = h.apply(p, date)
            ex = h.explain(p, date)
            assert p == p_copy, "explain mutated its input"
            assert h.params == params0, "explain mutated the harness"
            assert ex["executed"] == before == h.apply(p, date), "explain's executed must be apply()'s output"
            rec = _recompose(ex, p, assets)
            for k in before:
                assert abs(rec[k] - before[k]) < 1e-6, (k, rec[k], before[k])
            _assert_native(ex, "explain")
            json.dumps(ex)  # no default= needed
            assert set(ex["scores"]) == set(ex["multiplier"]) == set(assets)
            step2 = sum(max(0.0, float(p.get(a, 0.0)) * ex["multiplier"][a]) for a in assets)
            assert abs(ex["overlay_total_pct"] - step2) < 1e-6
            if step2 > 0:
                assert ex["est_vol"] is not None and ex["vol_binds"] == (ex["est_vol"] > 0.25)
                if ex["vol_binds"]:
                    assert abs(ex["vol_scale"] - 0.22 / ex["est_vol"]) < 1e-12
            else:
                assert ex["est_vol"] is None and ex["vol_binds"] is False and ex["vol_scale"] == 1.0
            assert ex["breadth_n"] == len(assets) and 0 <= ex["breadth_above"] <= len(assets)
            assert abs(ex["breadth_ratio"] - ex["breadth_above"] / len(assets)) < 1e-12
            pre_cash = ex["overlay_total_pct"] * ex["vol_scale"] * ex["breadth_multiplier"]
            assert abs(ex["pre_cash_total_pct"] - pre_cash) < 1e-6
            assert ex["capped_at_100"] == (ex["pre_cash_total_pct"] > 100.0)
            n_checked += 1
    assert n_checked == 200
    # an all-zero proposal: step 3 is skipped
    u = universes[0]
    ex = ConvictionHarness(u).explain({a: 0.0 for a in u.anon_universe} | {"CASH": 100.0}, "2024-06-03")
    assert ex["est_vol"] is None and ex["executed"]["CASH"] == 100.0
    print(f"[critic_cal] explain(): recomposition == apply() within 1e-6 on {n_checked} proposals "
          f"({len(universes)} universes, incl. info_lag 1); no mutation; Python-native values")


# --- 2. the harness text's claims -------------------------------------------------
def test_harness_text_properties():
    from ace_harness import critic_cal
    from ace_harness.risk_harness import ConvictionHarness, GPTInstitutionalRiskHarness
    text = critic_cal.HARNESS_TEXT
    d = ConvictionHarness.DEFAULT_PARAMS
    assert f"above {d['max_vol']:.0%}" in text and f"so that it is {d['target_vol']:.0%}" in text
    assert f"x{d['breadth_min_multiplier']:.2f} (under 20%)" in text
    assert "no position caps, no stop-losses and no drawdown guard" in text

    rng = random.Random(7)
    for u in (gu.make_universe(), _universe(_tickers(12), seed=3)):
        h = ConvictionHarness(u)
        assets = list(u.anon_universe)
        for date in ("2024-03-01", "2024-09-03"):
            ex = h.explain({a: 1.0 for a in assets}, date)
            assert all(-0.55 <= s <= 0.80 for s in ex["scores"].values())
            assert all(0.45 * 0.86 - 1e-12 <= m <= 1.80 * 1.14 + 1e-12 for m in ex["multiplier"].values())
            best = max(assets, key=lambda a: ex["scores"][a])
            worst = min(assets, key=lambda a: ex["scores"][a])
            assert abs(ex["multiplier"][best] / (1 + ex["scores"][best]) - 1.14) < 1e-9
            assert abs(ex["multiplier"][worst] / (1 + ex["scores"][worst]) - 0.86) < 1e-9
            for _ in range(10):
                p = _random_proposal(rng, assets)
                out = h.apply(p, date)
                # zeros stay zero
                assert all(out[a] == 0.0 for a in assets if p.get(a, 0.0) == 0.0)
                # the CASH key is never read
                for cash in (0.0, 37.5, 999.0):
                    assert h.apply(dict(p, CASH=cash), date) == out

    # when vol targeting binds, the output is invariant to proportional scaling of the asset weights
    u = _universe(_tickers(6), seed=21, noise=0.035)
    h = ConvictionHarness(u)
    assets = list(u.anon_universe)
    p = {assets[0]: 60.0, assets[1]: 40.0, "CASH": 0.0}
    ex = h.explain(p, "2024-06-03")
    assert ex["vol_binds"], ex["est_vol"]
    for c in (0.9, 1.5, 3.0):
        scaled = {a: v * c for a, v in p.items() if a != "CASH"} | {"CASH": 100.0 - 100.0 * c}
        assert h.explain(scaled, "2024-06-03")["vol_binds"]
        out_c = h.apply(scaled, "2024-06-03")
        assert all(abs(out_c[k] - ex["executed"][k]) < 1e-6 for k in out_c), (c, out_c, ex["executed"])

    # no per-asset cap: a 100% proposal on a top-score, low-vol asset executes above 50%
    drifts = [0.004] + [0.0004] * 7
    noise = [0.001] + [0.01] * 7
    u = _universe(_tickers(8), seed=4, drifts=drifts, noise=noise)
    h = ConvictionHarness(u)
    top = u.anon_universe[0]
    p = {a: 0.0 for a in u.anon_universe} | {top: 100.0, "CASH": 0.0}
    ex = h.explain(p, "2024-06-03")
    assert max(ex["scores"], key=ex["scores"].get) == top and not ex["vol_binds"]
    assert ex["executed"][top] > 50.0, ex["executed"]

    # check_harness: only an unmodified ConvictionHarness
    u = gu.make_universe()
    critic_cal.check_harness(ConvictionHarness(u))

    class Sub(ConvictionHarness):
        pass
    tuned = ConvictionHarness(u)
    tuned.update_params({"target_vol": 0.02})
    for bad in (GPTInstitutionalRiskHarness(u), Sub(u), tuned, ConvictionHarness(u, params={"max_vol": 0.3}), None):
        try:
            critic_cal.check_harness(bad)
        except ValueError:
            continue
        raise AssertionError(f"check_harness accepted {bad!r}")
    print("[critic_cal] harness text: numbers match DEFAULT_PARAMS and apply(); zeros stay zero; CASH ignored; "
          "vol-bound output scale-invariant; no per-asset cap; check_harness rejects others")


# --- 3. parse_rubric ---------------------------------------------------------------
def test_parse_rubric_table():
    from ace_harness import critic_cal as cc
    assets = ["ASSET_A", "ASSET_B", "ASSET_C"]

    for good in (3, 3.0, "3", "+3", " 4 ", 0, "0"):
        r = cc.parse_rubric(_reply(C1=good), assets)
        assert r["parse_ok"] and r["scores"]["C1"] == int(str(good).strip().lstrip("+").split(".")[0]), good
        assert type(r["scores"]["C1"]) is int
    for name in cc.RUBRIC_ITEMS:
        for bad in (5, -1, 2.5, True, False, "high", "3.0", "-1", None, [3], {"v": 3}, float("nan"), "٣",
                    cal_util.DROP):
            r = cc.parse_rubric(_reply(**{name: bad}), assets)
            assert not r["parse_ok"] and r["parse_error"] == f"bad_item:{name}", (name, bad, r)
            assert r["scores"] is None and r["lessons"] == [] and r["feedback"] == "" and not r["cites_memory"]
            dec = cc.decide(r, 0)
            assert not dec["accept"] and dec["verdict"] == "revise" and dec["total"] is None
            assert not dec["store_signal"] and not dec["refine_signal"]

    # JSON inside surrounding text is accepted
    r = cc.parse_rubric("Here is my review:\n```json\n" + _reply() + "\n```\nThanks.", assets)
    assert r["parse_ok"] and r["scores"] == {"C1": 3, "C3": 2, "C4": 4}
    assert r["evidence_rule_ok"] and r["deviation"] == {"asset": "ASSET_B", "direction": "overweight",
                                                        "metric": "6M-Mom", "value": "-8.00%"}
    assert r["lessons"] and r["store_llm"] and r["refine_llm"] and r["flags_missing"] == []
    for text in ("I accept the proposal.", "{not json}", "", None):
        r = cc.parse_rubric(text, assets)
        assert not r["parse_ok"] and r["parse_error"] == "no_json" and r["flags_missing"] == list(cc._FLAG_KEYS)

    # deviation normalization and every defect
    ok = cc.parse_rubric(_reply(deviation={"asset": " asset_c ", "direction": "Underweight",
                                           "metric": "the 1m-vol figure", "value": 12.5}), assets)
    assert ok["deviation"] == {"asset": "ASSET_C", "direction": "underweight", "metric": "the 1m-vol figure",
                               "value": "12.5"} and ok["evidence_rule_ok"]
    good_dev = {"asset": "ASSET_B", "direction": "overweight", "metric": "6M-Mom", "value": "-8.00%"}
    defects = [None, "ASSET_B overweight", [good_dev], dict(good_dev, asset="ASSET_Z"), dict(good_dev, asset="CASH"),
               {k: v for k, v in good_dev.items() if k != "asset"}, dict(good_dev, direction="larger"),
               dict(good_dev, direction=None), dict(good_dev, metric="momentum"), dict(good_dev, metric=""),
               dict(good_dev, value="negative"), dict(good_dev, value=None), dict(good_dev, value=True),
               {k: v for k, v in good_dev.items() if k != "value"}]
    for dev in defects:
        r = cc.parse_rubric(_reply(deviation=dev, should_refine=True), assets)
        assert r["parse_ok"], dev  # a defective deviation is not a parse failure
        assert r["deviation"] is None and r["evidence_rule_ok"] is False and r["deviation_raw"] == dev, dev
        dec = cc.decide(r, 13)
        assert dec["refine_signal"] is False and dec["direction"] == "well_calibrated", dev
    # feedback goes to the Solver as written even when the evidence rule fails (registered rule)
    r = cc.parse_rubric(_reply(deviation=dict(good_dev, metric="momentum"), feedback="Trim B."), assets)
    assert r["feedback"] == "Trim B."

    # flags: the peer's "true ONLY if" defaults are False; missing keys are recorded
    r = cc.parse_rubric(_reply(should_store="false", should_refine="yes"), assets)
    assert r["store_llm"] is False and r["refine_llm"] is True
    r = cc.parse_rubric(_reply(should_store=cal_util.DROP, should_refine=cal_util.DROP), assets)
    assert r["store_llm"] is False and r["refine_llm"] is False
    assert r["flags_missing"] == ["should_store", "should_refine"]
    r = cc.parse_rubric(_reply(lessons="When 6M-Mom > 10% size up"), assets)
    assert r["parse_ok"] and r["lessons"] == []  # a bare string is not a lesson list

    # cited_id / cites_memory (AutoGovern's cites(rho, M)): only an id shown in this review counts
    ids = ["ris-00001", "con-00002"]
    for given, cid, cites in (("ris-00001", "ris-00001", True), ("[con-00002]", "con-00002", True),
                              (" ris-00001 ", "ris-00001", True), ("ris-00009", "ris-00009", False),
                              ("", "", False), (None, "", False), (False, "", False)):
        r = cc.parse_rubric(_reply(cited_id=given, should_store=False), assets, memory_ids=ids)
        assert r["cited_id"] == cid and r["cites_memory"] is cites, (given, r["cited_id"], r["cites_memory"])
    r = cc.parse_rubric(_reply(cited_id="ris-00001"), assets)  # no memory shown
    assert r["cites_memory"] is False
    r = cc.parse_rubric(_reply(cited_id="ris-00001", C4=9), assets, memory_ids=ids)  # parse failure
    assert r["cites_memory"] is False and r["cited_id"] == ""
    print("[critic_cal] parse_rubric: items, embedded JSON, no-JSON, every deviation defect, flags and "
          "cited_id/cites_memory parsed as specified")


# --- 4. decide ---------------------------------------------------------------------
def _parsed(total, dev=None, store=False, refine=True):
    c1 = min(4, total)
    c3 = min(4, total - c1)
    c4 = total - c1 - c3
    return {"parse_ok": True, "scores": {"C1": c1, "C3": c3, "C4": c4}, "deviation": dev,
            "evidence_rule_ok": dev is not None, "store_llm": store, "refine_llm": refine, "cites_memory": False}


def test_decide_rule():
    from ace_harness import critic_cal as cc
    over = {"asset": "ASSET_A", "direction": "overweight", "metric": "1M-Vol", "value": "40%"}
    under = dict(over, direction="underweight")
    for tau in range(0, cc.MAX_TOTAL + 2):
        for total in range(0, cc.MAX_TOTAL + 1):
            dec = cc.decide(_parsed(total, dev=over), tau)
            assert dec["total"] == total and dec["accept"] == (total >= tau), (tau, total)
            assert dec["verdict"] == dec["verdict_norm"] == ("accept" if total >= tau else "revise")
            assert dec["direction"] == ("well_calibrated" if total >= tau else "decrease_risk")
            assert dec["refine_signal"] == (total < tau)
        fail = {"parse_ok": False, "scores": None, "deviation": None, "evidence_rule_ok": False,
                "store_llm": True, "refine_llm": True, "cites_memory": True}
        dec = cc.decide(fail, tau)
        assert not dec["accept"] and dec["verdict"] == "revise" and dec["total"] is None
        assert not dec["store_signal"] and not dec["refine_signal"] and not dec["cites_memory"]
    assert cc.decide(_parsed(5, dev=under), 13)["direction"] == "increase_conviction"
    assert cc.decide(_parsed(5, dev=None), 13)["direction"] == "well_calibrated"
    assert cc.decide(_parsed(5, dev=None, refine=True), 13)["refine_signal"] is False
    assert cc.decide(_parsed(12, dev=over), None)["accept"] is False  # calibration: no threshold, no accept
    assert cc.decide(_parsed(3, store=True), 13)["store_signal"] is True   # store_signal does not need accept
    assert cc.decide(_parsed(12, store=True), 0)["store_signal"] is True
    for bad in (14, -1, True, 7.0, "7"):
        try:
            cc.decide(_parsed(5), bad)
        except ValueError:
            continue
        raise AssertionError(f"decide accepted tau={bad!r}")
    print("[critic_cal] decide: accept iff total >= tau for tau 0..13 x total 0..12; a parse failure is "
          "never an accept (tau=0 included); direction mapping holds")


# --- 5. prior block and task context ------------------------------------------------
def _critic(u=None, tau=13, **kw):
    from ace_harness.critic_cal import RubricCritic
    from ace_harness.risk_harness import ConvictionHarness
    u = u or gu.make_universe()
    return RubricCritic(ConvictionHarness(u), tau=tau, **kw), u


def test_prior_block_and_task_context():
    from ace_harness import critic_cal as cc
    from ace_harness.critic_cal import RubricCritic
    from ace_harness.risk_harness import ConvictionHarness
    critic, u = _critic()
    a, b = u.anon_universe[0], u.anon_universe[1]
    date, screener = "2024-06-03", u.get_market_screener("2024-06-03")
    state = _state(u)
    p1 = {x: 20.0 for x in u.anon_universe} | {b: 30.0, a: 10.0, "CASH": 0.0}
    p2 = dict(p1, **{b: 15.0, a: 25.0})
    h = ConvictionHarness(u)
    dev_b = {"asset": b, "direction": "overweight", "metric": "6M-Mom", "value": "-8.00%"}
    dev_bad = {"asset": a, "direction": "overweight", "metric": "momentum score", "value": "0.31"}
    replies = [_reply(deviation=dev_b), "garbage", _reply(deviation=None), _reply(deviation=dev_b),
               _reply(deviation=None), _reply(), _reply(deviation=dev_bad), _reply(), _reply(deviation="none"),
               _reply(), _reply(), _reply()]
    with _patched_chat(ScriptChat(replies)) as chat:
        try:
            critic.intra_task_review(date, screener, "status", p1, round_num=1)
            raise AssertionError("review without begin_task must raise")
        except RuntimeError:
            pass
        assert chat.requests == []
        critic.begin_task(date, state)
        r1 = critic.intra_task_review(date, screener, "status", p1, round_num=1)
        r2 = critic.intra_task_review(date, screener, "status", p2, round_num=2)
        r3 = critic.intra_task_review(date, screener, "status", p2, round_num=3)
        users = [q["messages"][1]["content"] for q in chat.requests]
        assert "Previous round" not in users[0] and r1["rubric"]["prior_round"] is None
        expected = (f"Previous round (1): you named {b} overweight (6M-Mom = -8.00%). Since then on {b}: "
                    f"p {p1[b]:.1f} -> {p2[b]:.1f}, H(p) {h.apply(p1, date)[b]:.1f} -> {h.apply(p2, date)[b]:.1f}.")
        assert users[1].endswith("\n\n" + expected), users[1][-300:]
        assert r2["rubric"]["prior_round"] == 1 and not r2["parse_ok"]
        assert users[2].endswith("\n\nPrevious round (2): your reply could not be parsed.")
        assert r3["rubric"]["prior_round"] == 2

        # begin_task resets the prior; a new task's round 2 has no prior block
        critic.begin_task("2024-07-01", _state(u))
        critic.intra_task_review("2024-07-01", screener, "status", p1, round_num=2)
        assert "Previous round" not in chat.requests[-1]["messages"][1]["content"]
        critic.begin_task("2024-07-01", _state(u))
        critic.intra_task_review("2024-07-01", screener, "status", p1, round_num=1)   # names no deviation
        critic.intra_task_review("2024-07-01", screener, "status", p1, round_num=2)
        assert chat.requests[-1]["messages"][1]["content"].endswith(
            "\n\nPrevious round (1): you named no deviation.")
        # a named deviation that fails the evidence rule (metric not a screener field): its feedback still
        # goes to the Solver, so the next round must not say "you named no deviation"
        critic.begin_task("2024-07-01", _state(u))
        rb = critic.intra_task_review("2024-07-01", screener, "status", p1, round_num=1)
        assert rb["parse_ok"] and rb["rubric"]["deviation"] is None and not rb["rubric"]["evidence_rule_ok"]
        assert rb["rubric"]["deviation_raw"] == dev_bad and rb["feedback"] and rb["direction"] == "well_calibrated"
        critic.intra_task_review("2024-07-01", screener, "status", p1, round_num=2)
        assert chat.requests[-1]["messages"][1]["content"].endswith(
            "\n\n" + cc.USER_TEMPLATES["prior_invalid"].format(r=1)), chat.requests[-1]["messages"][1]["content"][-300:]
        assert "your feedback was passed to the Solver as written" in cc.USER_TEMPLATES["prior_invalid"]
        # "deviation": "none" names no deviation
        critic.begin_task("2024-07-01", _state(u))
        critic.intra_task_review("2024-07-01", screener, "status", p1, round_num=1)
        critic.intra_task_review("2024-07-01", screener, "status", p1, round_num=2)
        assert chat.requests[-1]["messages"][1]["content"].endswith(
            "\n\nPrevious round (1): you named no deviation.")
        for raw, named in ((None, False), (False, False), ("", False), (" None ", False), ("null", False),
                           ({}, False), ({"asset": "", "metric": None}, False), ([], False),
                           ({"asset": "ASSET_A"}, True), ("cut ASSET_A", True), (dev_bad, True), (True, True)):
            assert cc.deviation_named(raw) is named, (raw, named)

        # wrong date, sizing context, too many rounds
        for kwargs, exc in (({"current_date": "2024-08-01"}, RuntimeError), ({"n_universe_stocks": 5}, ValueError),
                            ({"round_num": 4}, ValueError)):
            call = dict(current_date="2024-07-01", screener_text=screener, portfolio_status_text="status",
                        proposed_allocations=p1, round_num=1) | kwargs
            try:
                critic.intra_task_review(**call)
                raise AssertionError(f"{kwargs} must raise {exc.__name__}")
            except exc:
                pass

        # portfolio_status_text is ignored; begin_task deep-copies the state; `cash` is never read
        critic.begin_task("2024-07-01", state)
        s1 = critic.intra_task_review("2024-07-01", screener, "status A", p1)["rubric"]["messages_sha256"]
        state["allocations_pct"][a] = 99.0
        state["cash"] = -1.0
        critic.begin_task("2024-07-01", _state(u) | {"cash": 5e9})
        s2 = critic.intra_task_review("2024-07-01", screener, "status B", p1)["rubric"]["messages_sha256"]
        assert s1 == s2

    # with_task_context: begin_task(date, state) then the wrapped decision function, unchanged
    calls = []

    def decision_fn(current_date, portfolio_state, decision_log, rebalance_days):
        calls.append((current_date, portfolio_state, decision_log, rebalance_days, critic._task_date))
        return {"CASH": 100.0}, {"meta": 1}
    decision_fn.marker = "kept"
    wrapped = cc.with_task_context(decision_fn, critic)
    st = _state(u)
    assert wrapped("2024-09-03", st, {}, 20) == ({"CASH": 100.0}, {"meta": 1})
    assert calls == [("2024-09-03", st, {}, 20, "2024-09-03")] and critic._prior is None
    assert wrapped.marker == "kept"

    # constructor checks
    h = ConvictionHarness(u)
    RubricCritic(h, calibration=True)
    for kwargs in ({"tau": None}, {"tau": 14}, {"tau": -1}, {"tau": True}, {"tau": 7.0},
                   {"tau": 3, "calibration": True}, {"tau": 3, "max_rounds": 0}):
        try:
            RubricCritic(h, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"RubricCritic accepted {kwargs}")
    # check_harness runs at every review: tuned params are refused after construction
    critic = RubricCritic(ConvictionHarness(u), tau=7)
    critic.begin_task(date, _state(u))
    critic.risk_harness.update_params({"target_vol": 0.02})
    try:
        with _patched_chat(ScriptChat([_reply()])):
            critic.intra_task_review(date, screener, "status", p1)
        raise AssertionError("a tuned harness must be refused at review time")
    except ValueError:
        pass
    print("[critic_cal] prior block only from round 2 (right asset and change, unparsed, invalid-deviation and "
          "no-deviation variants); begin_task resets it and is required; with_task_context wires it")


# --- 6. prompt invariants -------------------------------------------------------------
def test_prompt_invariants_and_review_shape():
    from ace_harness import critic_cal as cc
    from ace_harness import llm_client
    from ace_harness.memory import ExperienceMemory
    from ace_harness.tests.test_core import with_real_chat

    u = gu.make_universe()
    date, screener = "2024-06-03", u.get_market_screener("2024-06-03")
    p = {x: 10.0 for x in u.anon_universe} | {u.anon_universe[2]: 45.0, "CASH": 15.0}
    state = _state(u, {x: 18.0 for x in u.anon_universe} | {"CASH": 10.0})
    mem = ExperienceMemory()
    mem.seed_with_principles()
    playbook = mem.format_for_prompt()

    built = {}
    for key, kwargs in (("t0", {"tau": 0}), ("t7", {"tau": 7}), ("t13", {"tau": 13}),
                        ("cal", {"tau": None, "calibration": True})):
        critic, _ = _critic(u, **kwargs)
        for pb in (None, playbook):
            for r in (1, 2):
                prior = None if r == 1 else {"round": 1, "alloc": p, "h_p": {}, "deviation": None, "parse_ok": True}
                built[(key, pb is None, r)] = critic.build_messages(date, screener, state, p, playbook_text=pb,
                                                                    round_num=r, prior=prior)
    for (key, nopb, r), (msgs, view) in built.items():
        assert msgs == built[("t7", nopb, r)][0], "tau must not change any message"
        system, user = msgs[0]["content"], msgs[1]["content"]
        assert not re.search(r"\btau\b", system + user, re.IGNORECASE)
        assert system.startswith(cc.SYSTEM_PREFIX)
        assert llm_client.classify_role(msgs) == "debater" and gu.role_of(system) == "debater"
        assert "used only if" not in system and "is used only" not in system
        for legacy_claim in ("position caps, drawdown limits", "drawdown guards)", "risk constraints are handled",
                             "saves a Consolidator call"):
            assert legacy_claim not in system, legacy_claim
        assert cc.HARNESS_TEXT in system
        if nopb:
            assert "Experience memory context" not in system
        else:  # byte-identical to the legacy Debater's memory block
            assert f"\n\nExperience memory context:\n{playbook}\n" in system
        assert f"(round {r} of at most 3)" in system
        # render_messages needs only plain Python values: a JSON round trip of its inputs changes nothing
        rt = json.loads(json.dumps({"state": cc._state_view(state), "p": p, "vp": view["explain_p"],
                                    "ve": view["explain_ew"]}))
        prior = None if r == 1 else {"round": 1, "alloc": p, "h_p": {}, "deviation": None, "parse_ok": True}
        again = cc.render_messages(date, screener, rt["state"], rt["p"], rt["vp"], rt["ve"],
                                   None if nopb else playbook, r, 3, prior)
        assert again == msgs
        _assert_native(view["rubric_view"], "rubric_view")

    # the user prompt layout: every asset once, sorted by (-|D|, label), CASH last
    msgs, view = built[("t7", True, 1)]
    user = msgs[1]["content"]
    rows = user.split("asset | holding | p | H(p) | H(EW) | D\n")[1].split("\n\n")[0].split("\n")
    labels = [r.split(" | ")[0] for r in rows]
    assert labels[-1] == "CASH" and sorted(labels[:-1]) == sorted(u.anon_universe)
    d = {a: view["h_p"][a] - view["h_ew"][a] for a in u.anon_universe}
    assert labels[:-1] == sorted(u.anon_universe, key=lambda a: (-abs(d[a]), a))
    nums = cc.view_numbers(cc._state_view(state), p, view["explain_p"], view["explain_ew"])
    turnover = sum(abs(view["h_p"][a] - state["allocations_pct"][a]) for a in u.anon_universe) / 100.0
    assert abs(nums["turnover_frac"] - turnover) < 1e-12
    assert abs(nums["fee_usd"] - turnover * 0.0015 * state["portfolio_value"]) < 1e-6
    assert abs(nums["harness_cash_added_pp"] - (view["h_p"]["CASH"] - 15.0)) < 1e-12
    assert f"Estimated turnover to execute H(p): {100 * turnover:.1f}% of portfolio value" in user
    assert "Portfolio Value: $1,000,000.00 | Cash: 10.0%" in user

    # template_sha256: stable, 64 hex, and sensitive to the prompt text
    s = cc.template_sha256()
    assert re.fullmatch(r"[0-9a-f]{64}", s) and s == cc.template_sha256()
    saved = cc.HARNESS_TEXT
    try:
        cc.HARNESS_TEXT = saved + " "
        assert cc.template_sha256() != s
    finally:
        cc.HARNESS_TEXT = saved
    assert cc.template_sha256() == s

    # the live call: temperature 0, RUBRIC_MAX_TOKENS, role "debater", unparsed replies counted
    critic, _ = _critic(u, tau=7)
    seen = []

    def stub(model, messages, **kw):
        seen.append(kw)
        n = len(seen)
        if n == 1:
            return _reply(cited_id="con-00001", should_store=False)
        return "not json" if n == 2 else _reply(cited_id="[con-00001]")
    with with_real_chat(stub):
        critic.begin_task(date, state)
        rev = critic.intra_task_review(date, screener, "status", p, playbook_text=playbook, round_num=1)
        bad = critic.intra_task_review(date, screener, "status", p, playbook_text=playbook, round_num=2)
        nomem = critic.intra_task_review(date, screener, "status", p, playbook_text=None, round_num=3)
        roles = llm_client.get_token_counts_by_role()
        assert set(roles) == {"debater"} and roles["debater"]["calls"] == 3 and roles["debater"]["unparsed"] == 1
    assert all(kw.get("temperature") == 0.0 and kw.get("max_tokens") == cc.RUBRIC_MAX_TOKENS == 800 for kw in seen)

    # the review dict: frozen keys (spec 3.6) plus cites_memory / cited_id (amendment A1), all Python-native
    top = {"verdict", "verdict_norm", "parse_ok", "direction", "feedback", "lessons", "should_store",
           "should_refine", "store_signal", "refine_signal", "cites_memory", "cited_id", "rubric"}
    rubric = {"version", "tau", "scores", "total", "accept", "parse_ok", "parse_error", "deviation", "deviation_raw",
              "evidence_rule_ok", "store_llm", "refine_llm", "store_signal", "refine_signal", "flags_missing",
              "prior_round", "view", "messages_sha256", "cites_memory", "cited_id"}
    view_keys = {"est_vol_p", "vol_binds_p", "est_vol_ew", "vol_binds_ew", "breadth_ratio", "breadth_multiplier",
                 "harness_cash_added_pp", "turnover_frac", "fee_usd", "h_ew"}
    for review in (rev, bad, nomem):
        assert set(review) == top and set(review["rubric"]) == rubric and set(review["rubric"]["view"]) == view_keys
        _assert_native(review, "review")
        json.dumps(review)
        assert review["should_store"] == review["store_signal"] and review["should_refine"] == review["refine_signal"]
    assert rev["parse_ok"] and rev["rubric"]["total"] == 9 and rev["verdict"] == "accept" and rev["rubric"]["accept"]
    assert rev["cites_memory"] is True and rev["cited_id"] == "con-00001" and rev["rubric"]["cites_memory"] is True
    assert rev["store_signal"] is False and rev["refine_signal"] is False   # accepted: no refinement
    assert not bad["parse_ok"] and bad["verdict"] == "revise" and bad["lessons"] == [] and bad["feedback"] == ""
    assert not bad["store_signal"] and not bad["refine_signal"] and not bad["cites_memory"]
    assert bad["rubric"]["parse_error"] == "no_json" and bad["rubric"]["total"] is None
    assert nomem["parse_ok"] and nomem["cites_memory"] is False and nomem["cited_id"] == "con-00001"
    messages, _ = critic.build_messages(date, screener, state, p, playbook_text=playbook, round_num=1)
    assert rev["rubric"]["messages_sha256"] == cc.messages_sha256(messages) == hashlib.sha256(
        json.dumps(messages, ensure_ascii=False).encode("utf-8")).hexdigest()
    print("[critic_cal] prompts: role 'debater', tau absent, no 'used only if', truthful harness text, legacy "
          "memory block; render is pure; review keys and Python-native values; tokens attributed to debater")


# --- 7. load_tau and the CLI -------------------------------------------------------------
def test_load_tau_refusals_and_cli():
    from ace_harness import critic_cal as cc
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "tau.json")
        rec = cal_util.write_tau_file(path, 7)
        assert set(rec) == set(cc.REQUIRED_TAU_KEYS)
        got = cc.load_tau(path, max_rounds=3)
        with open(path, "rb") as f:
            assert got["tau_file_sha256"] == hashlib.sha256(f.read()).hexdigest()
        assert got["tau_file"] == os.path.abspath(path) and got["tau"] == 7
        assert cc.load_tau(os.path.relpath(path))["tau_file"] == os.path.abspath(path)
        for tau in (0, 13):
            cal_util.write_tau_file(path, tau)
            assert cc.load_tau(path)["tau"] == tau

        D = cal_util.DROP
        valid = cal_util.valid_tau_record(7)
        inputs, cells, by_sysdir = valid["inputs"], valid["inputs"]["cells"], valid["by_sysdir"]
        assert len(cells) == 54 and [c["cell"] for c in cells] == cc.registered_cells()
        bad_cases = [({k: D}, "missing keys") for k in cc.REQUIRED_TAU_KEYS] + [
            ({"status": "failed"}, "status"),
            ({"tau": 14}, "tau must be"), ({"tau": -1}, "tau must be"), ({"tau": True}, "tau must be"),
            ({"tau": 7.0}, "tau must be"), ({"tau": "7"}, "tau must be"), ({"tau": None}, "tau must be"),
            ({"tau_rule": "median"}, "tau_rule"),
            ({"rubric_version": "rubric_cal_v0"}, "rubric_version"),
            ({"template_sha256": "0" * 64}, "template-sha"),
            ({"items": ["C1", "C3h", "C4"]}, "items"), ({"items": ["C1", "C2", "C3", "C4"]}, "items"),
            ({"item_max": 5}, "item_max"), ({"item_max": True}, "item_max"),
            ({"max_rounds": 2}, "max_rounds"),
            ({"max_tokens": 600}, "max_tokens"),
            ({"model": "some/other-model"}, "model"),
            ({"temperature": 0.7}, "temperature"), ({"temperature": False}, "temperature"),
            ({"info_lag": 1}, "info_lag"), ({"info_lag": False}, "info_lag"),
            ({"serving": dict(cal_util.VALID_SERVING, prefix_caching="on")}, "prefix_caching"),
            ({"serving": dict(cal_util.VALID_SERVING, vllm_log_prefix_caching="True")}, "vllm_log_prefix_caching"),
            ({"serving": dict(cal_util.VALID_SERVING, vllm_log_prefix_caching=True)}, "vllm_log_prefix_caching"),
            ({"serving": None}, "prefix_caching"),
            ({"n_rows": 548}, "n_rows"), ({"n_expected": 0, "n_rows": 0}, "n_rows"),
            ({"parse_rate": 0.89}, "parse_rate"), ({"parse_rate": None}, "parse_rate"),
            ({"uses_outcomes": True}, "uses_outcomes"), ({"uses_outcomes": None}, "uses_outcomes"),
            ({"git_dirty": True}, "git_dirty"), ({"git_dirty": None}, "git_dirty"),
            ({"prereg": dict(cal_util.VALID_PREREG, tag="other-tag")}, "git tag -a autogov-cal-prereg"),
            ({"prereg": dict(cal_util.VALID_PREREG, head_contains_tag=False)}, "git push origin autogov-cal-prereg"),
            ({"prereg": dict(cal_util.VALID_PREREG, doc_unchanged=False)}, "git diff autogov-cal-prereg"),
            ({"prereg": {}}, "prereg.tag"),
            ({"prereg": dict(cal_util.VALID_PREREG, doc_template_sha_matches=False)}, "template_sha256 line"),
            ({"prereg": dict(cal_util.VALID_PREREG, code_unchanged_since_tag=False)}, "registered code changed"),
            ({"prereg": {k: v for k, v in cal_util.VALID_PREREG.items() if k != "code_unchanged_since_tag"}},
             "git tag -f -a autogov-cal-prereg"),
            # the registered calibration set: runs 1-3 x six universes x debater/debater_stop/adap, nothing else
            ({"inputs": dict(inputs, cells=cells[:-3])}, "3 missing"),
            ({"inputs": dict(inputs, cells=[c for c in cells if c["run"] != "run3"])}, "18 missing"),
            ({"inputs": dict(inputs, cells=[c for c in cells if c["universe"] != "volatile25"])},
             "no UNIVERSES or LABEL_SEEDS override"),
            ({"inputs": dict(inputs, cells=cells + [dict(cells[0], run="run4")])}, "not registered"),
            ({"inputs": dict(inputs, cells=cells + [cells[0]])}, "listed twice"),
            ({"inputs": dict(inputs, cells=None)}, "not a list"), ({"inputs": None}, "not a list"),
            ({"by_sysdir": {k: v for k, v in by_sysdir.items() if k != "adap"}}, "by_sysdir"),
            ({"by_sysdir": dict(by_sysdir, adap=dict(by_sysdir["adap"], n=0))}, "by_sysdir"),
            ({"by_sysdir": dict(by_sysdir, adap=dict(by_sysdir["adap"], n=152))}, "by_sysdir"),
        ]
        for overrides, needle in bad_cases:
            cal_util.write_tau_file(path, overrides.pop("tau", 7), **overrides)
            try:
                cc.load_tau(path, max_rounds=3)
            except ValueError as exc:
                assert needle in str(exc), (overrides, needle, str(exc))
                continue
            raise AssertionError(f"load_tau accepted {overrides}")
        cal_util.write_tau_file(path, 7)
        try:
            cc.load_tau(path, max_rounds=2)
            raise AssertionError("load_tau must check max_rounds against the run's")
        except ValueError as exc:
            assert "max_rounds" in str(exc)
        for content in (b"", b"not json", b"[1, 2]", b"\xff\xfe"):
            with open(path, "wb") as f:
                f.write(content)
            try:
                cc.load_tau(path)
                raise AssertionError(f"load_tau accepted {content!r}")
            except ValueError:
                pass
        try:
            cc.load_tau(os.path.join(tmp, "missing.json"))
            raise AssertionError("load_tau accepted a missing file")
        except ValueError as exc:
            assert "cannot read" in str(exc)

        # CLI
        cal_util.write_tau_file(path, 7)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            assert cc.main(["check-tau", path, "--max_rounds", "3"]) == 0
        assert out.getvalue().startswith("ok tau=7 ") and err.getvalue() == ""
        cal_util.write_tau_file(path, 7, git_dirty=True)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            assert cc.main(["check-tau", path, "--max_rounds", "3"]) == 1
        assert out.getvalue() == "" and "git_dirty" in err.getvalue()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert cc.main(["template-sha"]) == 0
        line = out.getvalue().strip()
        assert cc.PREREG_SHA_RE.fullmatch(line) and line == f"template_sha256: {cc.template_sha256()}"
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert cc.main(["template-sha", "--hex"]) == 0
        assert out.getvalue().strip() == cc.template_sha256()
    print(f"[critic_cal] load_tau: valid file accepted (tau_file, tau_file_sha256 added); {len(bad_cases)} "
          f"refusal cases each rejected with a reason; check-tau / template-sha CLI")


# --- the critic inside the unchanged ADAP-v2 loop ------------------------------------------------
def _rubric_override(bits, system):
    """HashChat debater_override: a rubric reply derived from the request hash; 1 in 10 is garbage."""
    if bits % 10 == 0:
        return "I cannot score this."
    dev = None if bits % 4 == 0 else {"asset": "ASSET_" + "ABCDE"[(bits >> 3) % 5],
                                      "direction": ("overweight", "underweight")[(bits >> 5) % 2],
                                      "metric": "6M-Mom", "value": f"{(bits >> 7) % 30 - 10}.00%"}
    ids = re.findall(r"^\[([a-z]{1,3}-\d{5})\]", system, re.MULTILINE)
    return {"C1": (bits >> 9) % 5, "C3": (bits >> 12) % 5, "C4": (bits >> 15) % 5, "deviation": dev,
            "feedback": f"Adjust per screener ({bits % 997}).", "lessons": [
                {"lesson": f"When 6M-Mom > {(bits >> 18) % 20}% size up to {5 + (bits >> 22) % 10}%",
                 "confidence": ("high", "medium", "low")[(bits >> 26) % 3]}],
            "should_store": bool((bits >> 28) & 1), "cited_id": ids[0] if ids and (bits >> 29) & 1 else "",
            "should_refine": bool((bits >> 30) & 1)}


def test_live_loop_with_autogov_v2():
    """RubricCritic as make_autogover_v2's critic (remo and autogov presets, run as
    run_monthly will wire them): the loop runs, accept iff total >= tau, a parse
    failure is never admitted, and the decision-log wrapper serializes every record."""
    from ace_harness import accounting, engine_monthly, governance
    from ace_harness.agents import Consolidator, Solver
    from ace_harness.autogov_v2 import make_autogover_v2
    from ace_harness.critic_cal import RubricCritic, with_task_context
    from ace_harness.memory import ExperienceMemory
    from ace_harness.risk_harness import ConvictionHarness

    for preset, tau in (("remo", 6), ("autogov", 7)):
        u = gu.make_universe()
        chat = gu.HashChat(u.anon_universe, debater_override=_rubric_override)
        with _patched_chat(chat), tempfile.TemporaryDirectory() as tmp:
            rh = ConvictionHarness(u)
            critic = RubricCritic(rh, tau=tau, max_rounds=3)
            reviews = []
            review_fn = critic.intra_task_review
            critic.intra_task_review = lambda *a, **k: reviews.append(review_fn(*a, **k)) or reviews[-1]
            cfg = governance.make_config(preset, max_rounds=3, debater_sizing_context=False, use_risk_tuner=False)
            solver = Solver(u, include_screener_tool=True, fallback_mode="equal_weight", max_tokens=800,
                            prompt_style="monthly")
            fn = make_autogover_v2(u, solver, critic, Consolidator(), ExperienceMemory(),
                                   os.path.join(tmp, "pb.txt"), cfg, risk_harness=rh, verbose=False)
            fn = with_task_context(fn, critic)
            log = os.path.join(tmp, "decisions.jsonl")
            fn = accounting.wrap_with_decision_log(fn, log, u, rh)
            engine_monthly.run_backtest(u, fn, "2024-01-02", "2024-12-31", 1e6, os.path.join(tmp, "r.json"), 20)
            records = accounting.read_decisions(log)
        assert len(records) == 11
        n_reviews = n_accept = n_fail = 0
        for rec in records:
            gov = rec["governance"]
            assert gov["stop_reason"] in ("accept", "g_ref", "exhausted"), gov["stop_reason"]  # never parse_fail
            for i, rd in enumerate(rec["rounds"]):
                assert rd["reviewed"] and rd["round"] == i + 1
                n_reviews += 1
                n_fail += not rd["parse_ok"]
                n_accept += rd["verdict"] == "accept"
            last = rec["rounds"][-1]
            assert rec["admitted"] == (last["verdict"] == "accept")
            if not last["parse_ok"]:
                assert not rec["admitted"]
        debater_calls = [c for c in chat.calls if c[0] == "debater"]
        assert len(debater_calls) == len(reviews) == n_reviews and n_fail > 0 and 0 < n_accept < len(records)
        assert critic._task_date == records[-1]["date"]
        for rv in reviews:
            rb = rv["rubric"]
            assert rb["tau"] == tau and rv["verdict"] == ("accept" if rb["parse_ok"] and rb["total"] >= tau
                                                          else "revise")
            if not rb["parse_ok"]:
                assert not rv["store_signal"] and not rv["refine_signal"] and rv["lessons"] == []
        assert any(rv["rubric"]["prior_round"] for rv in reviews)
        assert any(rv["cites_memory"] for rv in reviews)  # ids are read from the memory block actually shown
    print("[critic_cal] live loop: RubricCritic runs inside make_autogover_v2 (remo, autogov presets) with "
          "with_task_context; no parse_fail stop; unparsed reviews never admitted; records serialize")


# --- 6 (last). the registered template sha ---------------------------------------------------
def test_prereg_doc_template_sha():
    """Fails until research/docs/autogov_cal_prereg.md carries the line; the
    final integration run (before tagging) must pass it."""
    from ace_harness import critic_cal as cc
    doc = os.path.join(cc._REPO_ROOT, cc.PREREG_DOC)
    found = cc.prereg_template_shas()
    current = cc.template_sha256()
    assert os.path.isfile(doc), (
        f"{cc.PREREG_DOC} does not exist yet. Run `{cc.TEMPLATE_SHA_COMMAND}` and put its output line "
        f"(template_sha256: {current}) in the doc before tagging")
    assert len(found) == 1, (
        f"{cc.PREREG_DOC} must contain exactly one line 'template_sha256: <64 hex>' (found {len(found)}). Run "
        f"`{cc.TEMPLATE_SHA_COMMAND}` and paste its output line: template_sha256: {current}")
    assert found[0] == current, (
        f"{cc.PREREG_DOC} registers template_sha256 {found[0]}, but this code renders {current}. Before the "
        f"tag: update the doc's line with `{cc.TEMPLATE_SHA_COMMAND}`. After the tag: the critic prompt must not "
        f"change; revert the change or log it under Deviations")
    print(f"[critic_cal] template_sha256 {current} matches {cc.PREREG_DOC}")


def run_all():
    test_explain_recomposes_apply()
    test_harness_text_properties()
    test_parse_rubric_table()
    test_decide_rule()
    test_prior_block_and_task_context()
    test_prompt_invariants_and_review_shape()
    test_load_tau_refusals_and_cli()
    test_live_loop_with_autogov_v2()
    test_prereg_doc_template_sha()   # last: fails until owner B's prereg doc has the line
    print("CRITIC_CAL TESTS PASSED")


if __name__ == "__main__":
    run_all()
