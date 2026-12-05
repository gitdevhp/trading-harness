"""Offline tests for the opt-in protocol and logging changes:
  - information lag (MarketUniverse.info_lag, run_monthly --info_lag)
  - request log (llm_client.set_request_log / ACE_REQUEST_LOG, run_monthly --log_requests)
  - memory and governance logging in decisions.jsonl
Run: python3 -m ace_harness.tests.test_protocol
"""
import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import types

import numpy as np
import pandas as pd

from ace_harness.tests import golden_util as gu

_GOLDEN = os.path.join(os.path.dirname(__file__), "golden.json")
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_EMPTY_PLAYBOOK = "(Experience memory is empty — no prior lessons yet.)"


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _universe(info_lag=0, **kw):
    """golden_util.make_universe's synthetic frames in a universe with info_lag."""
    from ace_harness.market import MarketUniverse
    base = gu.make_universe(**kw)
    u = MarketUniverse(base.raw_universe, info_lag=info_lag)
    u.data_cache = {a: df.copy() for a, df in base.data_cache.items()}
    return u


def _poisoned(u, from_date, inclusive, seed=123):
    """Copy of u whose Open/Close are random noise from from_date on (or after it)."""
    from ace_harness.market import MarketUniverse
    rng = np.random.default_rng(seed)
    out = MarketUniverse(u.raw_universe, info_lag=u.info_lag)
    cut = pd.Timestamp(from_date)
    for asset, df in u.data_cache.items():
        df = df.copy()
        mask = df.index >= cut if inclusive else df.index > cut
        df.loc[mask, "Open"] = rng.uniform(1.0, 1000.0, int(mask.sum()))
        df.loc[mask, "Close"] = rng.uniform(1.0, 1000.0, int(mask.sum()))
        out.data_cache[asset] = df
    return out


def _harnesses(u):
    from ace_harness.risk_harness import (ConvictionHarness, GPTInstitutionalRiskHarness,
                                          SimpleMomentumHarness, SimpleTrailingRiskHarness)
    return [cls(u) for cls in (ConvictionHarness, GPTInstitutionalRiskHarness, SimpleTrailingRiskHarness,
                               SimpleMomentumHarness)]


def _record_states(u, start, end):
    """engine_monthly run with a price-blind decision_fn; returns what each decision saw."""
    from ace_harness import engine_monthly
    seen = []

    def decision_fn(current_date, portfolio_state, decision_log, rebalance_days):
        past = {d: {k: rec[k] for k in ("targets", "close_prices", "screener")} for d, rec in decision_log.items()}
        seen.append((current_date, copy.deepcopy(portfolio_state), json.dumps(past, sort_keys=True)))
        month = int(current_date[5:7])
        weights = {a: float(1 + (i + month) % 4) for i, a in enumerate(u.anon_universe)}
        weights["CASH"] = float(month % 3)
        total = sum(weights.values())
        return {k: v / total * 100.0 for k, v in weights.items()}, {}

    with tempfile.TemporaryDirectory() as tmp:
        results = engine_monthly.run_backtest(u, decision_fn, start, end, 1e6, os.path.join(tmp, "r.json"), 20)
    return seen, results


# --- 1. information lag ----------------------------------------------------------------------

def test_info_date_semantics():
    from ace_harness.market import MarketUniverse
    u0 = _universe(0)
    assert MarketUniverse(["A"]).info_lag == 0, "default must stay the original same-close protocol"
    day = "2024-06-03"
    assert u0.info_date(day) is day and u0.info_close_prices(day) == u0.close_prices(day)

    u1 = _universe(1)
    assert u1.info_date("2024-06-03") == "2024-05-31", "Monday -> previous Friday"
    assert u1.info_date("2024-06-01") == "2024-05-31", "a non-trading day maps to the last trading day before it"
    assert u1.info_date("2024-01-02") == "2024-01-01", "the lookback period is part of the calendar"
    assert u1.info_close_prices("2024-06-03") == u1.close_prices("2024-05-31")
    # any spelling of the decision day gives the same info date (an unparsed '2024-06-03 00:00:00'
    # would sort after '2024-06-03' in the string calendar and return the decision day itself)
    for form in ("2024-06-03 00:00:00", "2024-06-03T00:00:00", "20240603", "2024-6-3", "2024-06-03 15:30",
                 pd.Timestamp("2024-06-03"), np.datetime64("2024-06-03")):
        assert u1.info_date(form) == "2024-05-31", repr(form)
    try:
        u1.info_date("not a date")
        raise AssertionError("an unparseable date must be refused")
    except ValueError as exc:
        assert "cannot parse" in str(exc)
    for bad in ("2023-01-02", "2022-12-01"):
        try:
            u1.info_date(bad)
            raise AssertionError(f"info_date({bad}) must fail: no earlier trading day")
        except ValueError as exc:
            assert "info_lag=1" in str(exc)

    # common calendar: a day missing for one asset is skipped (and the cache notices the new frame)
    frame = u1.data_cache["ASSET_B"]
    u1.data_cache["ASSET_B"] = frame.drop(pd.Timestamp("2024-05-31"))
    assert u1.info_date("2024-06-03") == "2024-05-30"
    u1.data_cache["ASSET_B"] = frame
    assert u1.info_date("2024-06-03") == "2024-05-31"

    try:
        MarketUniverse(["A"], info_lag=-1)
        raise AssertionError("negative info_lag must be refused")
    except ValueError:
        pass

    # a universe-like object without info_date still works with every risk harness (falls back to t)
    ns = types.SimpleNamespace(anon_universe=list(u0.anon_universe), data_cache=u0.data_cache)
    prop = {a: 18.0 for a in u0.anon_universe} | {"CASH": 10.0}
    for mine, foreign in zip(_harnesses(u0), _harnesses(ns)):
        assert mine.apply(prop, day, 1e6) == foreign.apply(prop, day, 1e6), type(mine).__name__
    print("[market] info_date: lag 0 is the identity; lag 1 = previous common trading day, lookback included")


def test_poisoned_future_lag1():
    """At lag 1 nothing a decision on t sees may depend on t's (or any later) prices."""
    t, start, end = "2024-04-01", "2024-01-02", "2024-04-05"
    clean = _universe(1)
    bad = _poisoned(clean, t, inclusive=True)
    assert clean.get_market_screener(t) == bad.get_market_screener(t)
    assert clean.info_close_prices(t) == bad.info_close_prices(t)
    prop = {"ASSET_A": 30.0, "ASSET_B": 25.0, "ASSET_C": 5.0, "ASSET_D": 20.0, "ASSET_E": 10.0, "CASH": 10.0}
    for h_clean, h_bad in zip(_harnesses(clean), _harnesses(bad)):
        assert h_clean.apply(prop, t, 1e6) == h_bad.apply(prop, t, 1e6), type(h_clean).__name__

    seen_clean, res_clean = _record_states(clean, start, end)
    seen_bad, _ = _record_states(bad, start, end)
    assert [d for d, _, _ in seen_clean] == ["2024-02-01", "2024-03-01", t]
    assert seen_clean == seen_bad, "portfolio_state / decision_log handed to decision_fn depend on t's close"

    # the state is the info-date valuation: first decision = equal-weight holdings at the info date's close
    first_day = res_clean[0]["date"]
    p0 = clean.close_prices(first_day)
    p_info = clean.info_close_prices("2024-02-01")
    holdings = {a: (1e6 / 5) / p0[a] for a in clean.anon_universe}
    expected = sum(holdings[a] * p_info[a] for a in clean.anon_universe)
    assert abs(seen_clean[0][1]["portfolio_value"] - expected) < 1e-6

    # the test has teeth: at lag 0 the same poison is visible on t
    clean0, bad0 = _universe(0), _poisoned(_universe(0), t, inclusive=True)
    assert clean0.get_market_screener(t) != bad0.get_market_screener(t)
    assert _record_states(clean0, start, end)[0][-1] != _record_states(bad0, start, end)[0][-1]
    print("[lag1] poisoned closes from t on leave screener, all 4 risk harnesses, info prices and "
          "engine portfolio_state at t unchanged")


def test_poisoned_future_lag0():
    """At lag 0 (the original protocol) a decision on t may use t's close but nothing later."""
    t, start, end = "2024-04-01", "2024-01-02", "2024-04-05"
    clean = _universe(0)
    bad = _poisoned(clean, t, inclusive=False)
    assert clean.get_market_screener(t) == bad.get_market_screener(t)
    assert clean.info_close_prices(t) == bad.info_close_prices(t) == clean.close_prices(t)
    prop = {"ASSET_A": 30.0, "ASSET_B": 25.0, "ASSET_C": 5.0, "ASSET_D": 20.0, "ASSET_E": 10.0, "CASH": 10.0}
    for h_clean, h_bad in zip(_harnesses(clean), _harnesses(bad)):
        assert h_clean.apply(prop, t, 1e6) == h_bad.apply(prop, t, 1e6), type(h_clean).__name__
    assert _record_states(clean, start, end)[0] == _record_states(bad, start, end)[0]
    print("[lag0] poisoned closes after t leave every decision input at t unchanged")


def _system_trace(u, system, end):
    """Every LLM call (HashChat replies hash the full prompt) and every executed allocation of
    `system` from 2024-01-02 to `end`."""
    import ace_harness.agents as agents_mod
    from ace_harness import engine_monthly
    chat = gu.HashChat(u.anon_universe)
    executed = []
    original = agents_mod.chat
    agents_mod.chat = chat
    try:
        with tempfile.TemporaryDirectory() as tmp:
            if system == "adap_v2":
                from ace_harness.agents import Consolidator, Debater, RiskTuner, Solver
                from ace_harness.autogov_v2 import make_autogover_v2
                from ace_harness.governance import make_config
                from ace_harness.memory import ExperienceMemory
                from ace_harness.risk_harness import ConvictionHarness
                solver = Solver(u, include_screener_tool=True, fallback_mode="equal_weight", max_tokens=800,
                                prompt_style="monthly")
                fn = make_autogover_v2(u, solver, Debater(), Consolidator(), ExperienceMemory(),
                                       os.path.join(tmp, "pb.txt"), make_config("v2", use_risk_tuner=True),
                                       risk_harness=ConvictionHarness(u), risk_tuner=RiskTuner(),
                                       risk_params_path=os.path.join(tmp, "rp.json"), verbose=False)
            else:
                fn = gu.build_decision_fn(system, u, tmp)

            def recording(*args):
                out = fn(*args)
                executed.append((args[0], out[0]))
                return out
            engine_monthly.run_backtest(u, recording, "2024-01-02", end, 1e6, os.path.join(tmp, "r.json"), 20)
    finally:
        agents_mod.chat = original
    return chat.calls, executed


def test_poisoned_future_whole_systems():
    """Whole systems at lag 1 (Solver, critic, Reflector, Curator, RiskTuner, harness): with prices
    from t on replaced by noise, every LLM request and every trade through the decision on t is
    unchanged. At lag 0 the same poison changes the decision on t."""
    t, end = "2024-04-01", "2024-04-05"
    for system in ("baseline", "intra", "memory_only+rt", "dual+rt", "adap_v2"):
        clean = _universe(1)
        calls, executed = _system_trace(clean, system, end)
        assert [d for d, _ in executed] == ["2024-02-01", "2024-03-01", t] and calls
        assert (calls, executed) == _system_trace(_poisoned(clean, t, inclusive=True), system, end), system
        clean0 = _universe(0)
        assert _system_trace(clean0, system, end)[1][-1] != \
            _system_trace(_poisoned(clean0, t, inclusive=True), system, end)[1][-1], system
    print("[lag1] baseline/intra/memory_only+rt/dual+rt/adap_v2: no request or trade through t depends on "
          "prices from t on")


# --- shared stubs -----------------------------------------------------------------------------

class _Usage:
    def __init__(self, p, c):
        self.prompt_tokens, self.completion_tokens, self.total_tokens = p, c, p + c


class RecordingOpenAI:
    """Stands in for the OpenAI client so llm_client.chat runs for real. Every
    request is serialized at call time (callers append to `messages` later)."""

    def __init__(self, reply_fn):
        self.requests, self.replies = [], []

        def create(model, messages, temperature, max_tokens, stop):
            self.requests.append(json.dumps({"model": model, "messages": messages, "temperature": temperature,
                                             "max_tokens": max_tokens, "stop": stop}, sort_keys=True,
                                            ensure_ascii=False))
            text = reply_fn(model, messages, temperature=temperature, max_tokens=max_tokens, stop=stop)
            self.replies.append(text)
            p = sum(len(m["content"]) for m in messages) // 4
            choice = types.SimpleNamespace(message=types.SimpleNamespace(content=text), finish_reason="stop")
            return types.SimpleNamespace(usage=_Usage(p, len(text) // 4), choices=[choice])
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=create))


class _RealChat:
    """Route agents.chat through the real llm_client.chat backed by a RecordingOpenAI."""

    def __init__(self, reply_fn):
        self.client = RecordingOpenAI(reply_fn)

    def __enter__(self):
        import ace_harness.agents as agents_mod
        import ace_harness.llm_client as llm
        self.saved = (agents_mod.chat, llm._client)
        llm._client = self.client
        agents_mod.chat = getattr(llm, "_unpatched_chat", llm.chat)
        llm.reset_token_counts()
        return self.client

    def __exit__(self, *exc):
        import ace_harness.agents as agents_mod
        import ace_harness.llm_client as llm
        agents_mod.chat, llm._client = self.saved
        return False


class _PromptSpy(gu.HashChat):
    """HashChat (same replies) that also keeps every Solver system prompt and
    every Reflector (system, user) pair."""

    def __init__(self, assets, **kw):
        super().__init__(assets, **kw)
        self.solver_systems = []
        self.reflector_msgs = []

    def __call__(self, model, messages, temperature=0.0, max_tokens=700, stop=None):
        role = gu.role_of(messages[0]["content"])
        if role == "solver":
            self.solver_systems.append(messages[0]["content"])
        elif role == "reflector":
            self.reflector_msgs.append((messages[0]["content"], messages[-1]["content"]))
        return super().__call__(model, messages, temperature=temperature, max_tokens=max_tokens, stop=stop)


def _write_price_cache(root, tickers):
    """Synthetic campaign snapshot in price_cache's naming for a 2024-01-01..2024-12-31 run."""
    base = gu.make_universe(tickers=tickers)
    os.makedirs(root, exist_ok=True)
    for ticker in tickers:
        frame = base.data_cache[base.anon_map[ticker]]
        frame.to_pickle(os.path.join(root, f"ace__{ticker}__2023-01-01__2025-01-01.pkl"))
    return base


class _CampaignCache:
    """ACE_PRICE_CACHE -> a synthetic snapshot; any download attempt fails the test."""

    def __init__(self, root, tickers):
        self.root, self.tickers = root, tickers

    def __enter__(self):
        from ace_harness import market
        self.base = _write_price_cache(self.root, self.tickers)
        self.saved = (os.environ.get("ACE_PRICE_CACHE"), market._download_ticker)
        os.environ["ACE_PRICE_CACHE"] = self.root

        def no_download(*a, **k):
            raise AssertionError("test must not download prices")
        market._download_ticker = no_download
        return self.base

    def __exit__(self, *exc):
        from ace_harness import market
        env, market._download_ticker = self.saved
        if env is None:
            os.environ.pop("ACE_PRICE_CACHE", None)
        else:
            os.environ["ACE_PRICE_CACHE"] = env
        return False


def _check_nav_identity(results, recs, assets):
    """Post-trade NAV on each rebalance day = (pre-trade value at that day's close minus the fee)
    x the executed weights' sum (100 +- 1e-6 after the harness's rounding); NAV is rounded to cents."""
    from ace_harness import engine_monthly
    nav = {r["date"]: r["portfolio_value"] for r in results}
    for rec in recs:
        turnover = sum(abs(rec["executed"].get(a, 0.0) - rec["pre_weights"][a]) / 100.0 for a in assets)
        expected = rec["portfolio_value"] * (1 - turnover * engine_monthly.FEE_RATE) * sum(rec["executed"].values()) / 100
        assert abs(nav[rec["date"]] - expected) < 0.006, (rec["date"], nav[rec["date"]], expected)


# --- 2. lag-1 end to end ------------------------------------------------------------------------

def test_lag1_end_to_end():
    from ace_harness import accounting, run_monthly
    tickers = ["AAA", "BBB", "CCC", "DDD", "EEE"]
    with tempfile.TemporaryDirectory() as tmp, _CampaignCache(os.path.join(tmp, "price_cache"), tickers) as base:
        assets = base.anon_universe
        outs, spies = {}, {}
        for system in ("baseline", "memory_only", "intra", "adap_v2"):
            out_dir = os.path.join(tmp, system)
            os.makedirs(out_dir)
            spies[system] = _PromptSpy(assets)
            with _RealChat(spies[system]):
                outs[system] = run_monthly.run_system(system, tickers, "2024-01-01", "2024-12-31", out_dir,
                                                      info_lag=1, log_requests=True)
        with _RealChat(gu.HashChat(assets)):
            lag0 = run_monthly.run_system("baseline", tickers, "2024-01-01", "2024-12-31",
                                          os.path.join(tmp, "baseline"))
        calendar = base.common_trading_days()
        for system, out in outs.items():
            paths = accounting.sidecar_paths(out)
            manifest = json.load(open(paths["manifest"]))
            assert out.endswith("_lag1_results.json") and manifest["tag"].endswith("_lag1"), out
            assert manifest["info_lag"] == 1 and manifest["args"]["info_lag"] == 1, system
            assert manifest["status"] == "complete" and manifest["tickers"] == tickers
            assert manifest["request_log"] == os.path.abspath(paths["requests"])
            with open(paths["requests"]) as f:
                lines = [json.loads(line) for line in f]
            assert len(lines) == manifest["tokens"]["calls"] > 0 and [r["i"] for r in lines] == list(range(len(lines)))
            results = json.load(open(out))
            recs = accounting.read_decisions(paths["decisions"])
            assert len(recs) == 11 and results[0]["date"] == "2024-01-01"
            for rec in recs:
                assert rec["info_lag"] == 1
                assert rec["info_date"] == calendar[calendar.index(rec["date"]) - 1]
                assert rec["close_prices"] == base.close_prices(rec["date"]), "execution prices stay day t's close"
            _check_nav_identity(results, recs, assets)
            if system == "memory_only":
                assert os.path.exists(out.replace("_results.json", "_playbook.txt"))
                for prev, rec in zip(recs, recs[1:]):
                    info = base.close_prices(rec["info_date"])
                    want = {a: round((info[a] - p) / p * 100.0, 2) for a, p in prev["close_prices"].items()}
                    assert rec["reflection"]["realized_return_pct"] == want, "Reflector must see info-date closes"
                    assert rec["reflection"]["of_date"] == prev["date"]
            reflected = [(prev, rec) for prev, rec in zip(recs, recs[1:]) if "reflection" in rec]
            assert len(reflected) == len(spies[system].reflector_msgs), system
            assert (len(reflected) > 0) == (system in ("memory_only", "adap_v2")), system
            for (prev, rec), (sys_prompt, user) in zip(reflected, spies[system].reflector_msgs):
                # the prompt states the window the realized returns were priced on: up to the info date
                assert rec["reflection"]["realized_through"] == rec["info_date"] != rec["date"], system
                assert f"made on {prev['date']} to realized per-asset returns through {rec['info_date']}." \
                    in sys_prompt, (system, rec["date"])
                assert f"Realized per-asset returns to {rec['info_date']} (%)" in user, (system, rec["date"])
                assert f"through {rec['date']}" not in sys_prompt and f"to {rec['date']}" not in user
                # the decision screener is labelled with its own information date, not the decision date
                assert f"Market screener AS OF {prev['info_date']} (the information date of the " \
                    f"{prev['date']} decision)" in sys_prompt, (system, rec["date"])
                assert "Market screener AS OF the decision date" not in sys_prompt, (system, rec["date"])
        assert os.path.basename(lag0) == "monthly_baseline_convictionriskharness_results.json"
        assert os.path.exists(outs["baseline"]) and os.path.exists(lag0), "lag-1 and lag-0 outputs coexist"
        assert json.load(open(accounting.sidecar_paths(lag0)["manifest"]))["info_lag"] == 0
        assert json.load(open(lag0)) != json.load(open(outs["baseline"])), "the lag must change what is decided"
    print("[run_monthly] --info_lag 1 end-to-end for baseline/memory_only/intra/adap_v2: _lag1 tag, manifest, "
          "lagged reflection (prompt window ends at the info date, screener labelled with its info date), "
          "NAV at execution closes, request log")


def test_reflector_screener_asof():
    """screener_asof is None or equal to the decision date at info lag 0: the Reflector prompt is
    byte-identical to a call without it. A different date only changes the screener block's label."""
    from ace_harness import agents as agents_mod
    seen = []

    def fake_chat(model, messages, temperature=0.0, max_tokens=700, stop=None):
        seen.append([dict(m) for m in messages])
        return '{"lessons": [], "bullet_checks": []}'

    saved = agents_mod.chat
    agents_mod.chat = fake_chat
    try:
        d = agents_mod.Debater()
        kw = dict(executed_allocations={"ASSET_A": 50.0, "CASH": 50.0}, decision_prices={"ASSET_A": 100.0},
                  realized_prices={"ASSET_A": 103.0}, playbook_text="[ri-00001] helpful=0 harmful=0 :: x",
                  decision_screener_text="ASSET_A: Price=100.00")
        d.post_task_reflect("2024-03-01", "2024-04-01", **kw)
        d.post_task_reflect("2024-03-01", "2024-04-01", screener_asof=None, **kw)
        d.post_task_reflect("2024-03-01", "2024-04-01", screener_asof="2024-03-01", **kw)
        d.post_task_reflect("2024-03-01", "2024-03-28", screener_asof="2024-02-29", **kw)
        d.post_task_reflect("2024-03-01", "2024-04-01", screener_asof="2024-02-29",
                            **dict(kw, decision_screener_text=None))
    finally:
        agents_mod.chat = saved
    assert seen[0] == seen[1] == seen[2], "lag 0: byte-identical Reflector prompt"
    assert "Market screener AS OF the decision date (2024-03-01)" in seen[0][0]["content"]
    lagged = seen[3][0]["content"]
    assert "Market screener AS OF 2024-02-29 (the information date of the 2024-03-01 decision)" in lagged
    assert "AS OF the decision date" not in lagged
    assert lagged.replace("Market screener AS OF 2024-02-29 (the information date of the 2024-03-01 decision)",
                          "Market screener AS OF the decision date (2024-03-01)").replace(
        "through 2024-03-28", "through 2024-04-01") == seen[0][0]["content"], "only the label and window differ"
    assert "Market screener" not in seen[4][0]["content"], "no screener text, no screener block"
    print("[agents] Reflector screener_asof: identical at lag 0, labels the info date at lag 1")


# --- 3. request log -------------------------------------------------------------------------------

def _short_intra(universe_factory):
    from ace_harness import engine_monthly
    u = universe_factory()
    fn = gu.build_decision_fn("intra", u, tempfile.gettempdir())
    with tempfile.TemporaryDirectory() as tmp:
        return engine_monthly.run_backtest(u, fn, "2024-01-02", "2024-03-04", 1e6, os.path.join(tmp, "r.json"), 20)


def test_request_log():
    """Runs with the request log off and ACE_REQUEST_LOG_FULL unset, whatever the calling shell or job
    exported, and restores both afterwards. The env default itself is checked in a subprocess below."""
    import ace_harness.llm_client as llm
    saved_log = dict(llm._request_log)
    saved_full = os.environ.pop("ACE_REQUEST_LOG_FULL", None)
    llm.set_request_log(None)
    try:
        _request_log_checks(llm)
    finally:
        llm._request_log.update(saved_log)
        if saved_full is not None:
            os.environ["ACE_REQUEST_LOG_FULL"] = saved_full


def _request_log_checks(llm):
    u = gu.make_universe()

    def replies(model, messages, **kw):  # think-blocks make the returned text differ from the raw reply
        out = gu.HashChat(u.anon_universe)(model, messages, **kw)
        return f"<think>step</think>{out}" if gu.role_of(messages[0]["content"]) == "debater" else out

    assert llm.get_request_log() is None
    with _RealChat(replies) as off:
        res_off = _short_intra(gu.make_universe)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "x_requests.jsonl")
        with open(path, "w") as f:
            f.write("stale line from an earlier run\n")
        with _RealChat(replies) as on, llm.request_log(path):
            res_on = _short_intra(gu.make_universe)
            assert llm.get_request_log() == path
        assert llm.get_request_log() is None, "the previous setting is restored"
        assert on.requests == off.requests and res_on == res_off, "logging changed a request or the backtest"
        with open(path) as f:
            lines = [json.loads(line) for line in f]
        assert len(lines) == len(on.requests) > 0, "one line per call, file truncated first"
        roles = set()
        for i, (line, req, raw) in enumerate(zip(lines, on.requests, on.replies)):
            sent = json.loads(req)
            roles.add(line["role"])
            assert line["i"] == i and line["role"] == llm.classify_role(sent["messages"])
            assert line["req_sha"] == _sha(req), "req_sha = sha256 of the sorted-key request JSON"
            assert line["sys_sha"] == _sha(sent["messages"][0]["content"])
            assert line["resp_sha"] == _sha(raw)
            text = raw.replace("<think>step</think>", "").strip()
            assert line["text_sha"] == _sha(text)
            assert (line["text_sha"] != line["resp_sha"]) == (line["role"] == "debater")
            for key in ("model", "temperature", "max_tokens", "stop"):
                assert line[key] == sent[key], key
            assert line["n_messages"] == len(sent["messages"]) and line["finish_reason"] == "stop"
            assert line["prompt_tokens"] == sum(len(m["content"]) for m in sent["messages"]) // 4
            assert line["completion_tokens"] == len(raw) // 4
            assert line["temperature"] == 0.0 and "messages" not in line and "response" not in line
        assert roles == {"solver", "debater"}
        assert all(line["stop"] == ["Observation:"] for line in lines if line["role"] == "solver")

        # ACE_REQUEST_LOG_FULL=1 stores the messages and the raw reply as well
        full = os.path.join(tmp, "full_requests.jsonl")
        os.environ["ACE_REQUEST_LOG_FULL"] = "1"
        try:
            with _RealChat(replies) as client, llm.request_log(full):
                msgs = [{"role": "system", "content": "You are a portfolio Debater pressure-testing x"},
                        {"role": "user", "content": "ü"}]
                llm.chat("m", msgs, temperature=0.0, max_tokens=5)
        finally:
            os.environ.pop("ACE_REQUEST_LOG_FULL", None)  # test_request_log restores the caller's value
        (line,) = [json.loads(x) for x in open(full, encoding="utf-8")]
        assert line["messages"] == msgs and line["response"] == client.replies[0] and line["stop"] is None
        assert line["req_sha"] == _sha(client.requests[0])

    # ACE_REQUEST_LOG sets the default at import
    code = "from ace_harness import llm_client as l; print(l.get_request_log())"
    env = dict(os.environ, ACE_REQUEST_LOG="/some/where_requests.jsonl")
    got = subprocess.check_output([sys.executable, "-c", code], cwd=_REPO, env=env, text=True).strip()
    assert got == "/some/where_requests.jsonl", got
    env.pop("ACE_REQUEST_LOG")
    assert subprocess.check_output([sys.executable, "-c", code], cwd=_REPO, env=env, text=True).strip() == "None"

    from ace_harness import accounting
    assert accounting.sidecar_paths("/d/monthly_x_results.json")["requests"] == "/d/monthly_x_requests.jsonl"
    print("[llm_client] request log: identical requests with and without logging; hashes, roles, tokens, "
          "full mode and the ACE_REQUEST_LOG default all correct")


# --- 4. memory logging in decisions.jsonl ----------------------------------------------------------

def _check_memory_records(system, recs, spy=None, legacy=True, has_critic=True, tuner=True):
    for k, rec in enumerate(recs):
        assert "playbook_snapshot" in rec, (system, k)
        if legacy and k == 0:
            assert rec["playbook_snapshot"] == _EMPTY_PLAYBOOK, "month 1 logs the empty-memory line it showed"
        ran = rec["governance"]["slow_loop"] if not legacy else k > 0
        assert ("reflection" in rec) == ran, (system, k, "reflection present iff the slow loop ran")
        n_refl = rec["tokens"]["by_role"].get("reflector", {}).get("calls", 0)
        assert n_refl == int(ran), (system, k)
        if ran:
            refl = rec["reflection"]
            assert refl["of_date"] == recs[k - 1]["date"]
            assert refl["realized_through"] == rec.get("info_date", rec["date"]), (system, k)
            for key in ("lessons", "bullet_checks", "candidate_checks", "parse_ok", "realized_return_pct"):
                assert key in refl, key
            assert set(refl["realized_return_pct"]) == set(recs[k - 1]["close_prices"])
            assert ("risk_tuner_deltas" in rec) == tuner, (system, k)
        else:
            assert "risk_tuner_deltas" not in rec
        assert rec.get("curator", True), "an empty curator list is omitted"
        curator = rec.get("curator", [])
        for entry in curator:
            assert set(entry) == {"lessons_in", "llm_call", "ops", "result"} and isinstance(entry["ops"], list)
            assert entry["llm_call"] == bool(entry["lessons_in"])
            assert set(entry["result"]) == {"added_ids", "replaced", "removed", "updated"}
        n_cur = rec["tokens"]["by_role"].get("consolidator", {}).get("calls", 0)
        assert sum(1 for e in curator if e["llm_call"]) == n_cur, (system, k, "llm_call marks each Curator request")
        if ran and rec["reflection"]["lessons"]:
            assert curator and curator[0]["lessons_in"][:len(rec["reflection"]["lessons"])] == \
                rec["reflection"]["lessons"], (system, k, "slow-loop lessons reach the Curator log")
        reviewed = [rd for rd in rec["rounds"] if rd["reviewed"]]
        for rd in reviewed:
            assert isinstance(rd["lessons"], list) and len(rd["lessons"]) == rd["n_lessons"]
            assert isinstance(rd["feedback_full"], str) and rd["feedback"] == rd["feedback_full"][:300]
        if has_critic:
            assert ("critic_playbook" in rec) == bool(reviewed), (system, k)
            if reviewed:
                assert rec["critic_playbook"] == rec["playbook_snapshot"]
        else:
            assert "critic_playbook" not in rec
    if spy is not None:  # the logged snapshot is exactly the memory block the Solver saw
        for rec in recs:
            prompts = [s for s in spy.solver_systems if f" on {rec['date']}." in s]
            assert prompts, rec["date"]
            for s in prompts:
                if rec["playbook_snapshot"]:
                    assert f"EXPERIENCE MEMORY (lessons from prior tasks — weigh higher helpful/harmful counts " \
                           f"more):\n{rec['playbook_snapshot']}\n" in s, (system, rec["date"])
                else:
                    assert "EXPERIENCE MEMORY" not in s


def test_memory_logging_run_monthly():
    from ace_harness import accounting, run_monthly
    u = gu.make_universe()
    saved = run_monthly.build_universe
    run_monthly.build_universe = lambda tickers, start, end: gu.make_universe()
    try:
        def no_demand(bits, system_prompt):  # the critic never asks to store: AUTOGOV's memory freezes
            return {"verdict": "accept", "direction": "well_calibrated", "feedback": f"fine {bits % 97}",
                    "lessons": [{"lesson": "When 6M-Mom > 20% size up to 12%", "confidence": "high"}],
                    "should_store": False, "should_refine": False}

        runs = [("memory_only", None), ("dual", None), ("adap_v2", None), ("remo", None), ("autogov", None),
                ("autogov", no_demand)]
        with tempfile.TemporaryDirectory() as tmp:
            for n, (system, override) in enumerate(runs):
                spy = _PromptSpy(u.anon_universe, debater_override=override)
                out_dir = os.path.join(tmp, f"{system}{n}")
                os.makedirs(out_dir)
                with _RealChat(spy):
                    out = run_monthly.run_system(system, list("ABCDE"), "2024-01-02", "2024-12-31", out_dir)
                recs = accounting.read_decisions(accounting.sidecar_paths(out)["decisions"])
                assert len(recs) == 11
                if override is not None:
                    modes = [rec["governance"]["mode"] for rec in recs]
                    assert "frozen" in modes and "probe" in modes, modes
                    assert all("reflection" not in rec and "curator" not in rec
                               for rec in recs if rec["governance"]["mode"] == "frozen")
                legacy = system in ("memory_only", "dual")
                _check_memory_records(system, recs, spy, legacy=legacy, has_critic=system != "memory_only")
                if system == "dual":  # the fast-loop Curator call gets exactly the rounds' lessons
                    for rec in recs:
                        assert rec["curator"][-1]["lessons_in"] == [x for rd in rec["rounds"]
                                                                   for x in rd.get("lessons", [])]
                if system == "remo":
                    assert all("reflection" in rec for rec in recs[1:]), "no freeze in the ReMo preset"
                if system == "adap_v2":
                    graded = [rec for rec in recs if "reflection" in rec and rec["reflection"]["candidate_lessons"]]
                    assert graded, "deferred lessons are graded somewhere in the year"
                    for rec in graded:
                        assert len(rec["reflection"]["candidate_checks"]) <= len(rec["reflection"]["candidate_lessons"])
                assert sum(len(rec.get("curator", [])) for rec in recs) > 0, system
                if system == "autogov" and override is None:
                    assert all("reflection" in rec for rec in recs[1:])
    finally:
        run_monthly.build_universe = saved
    print("[decisions.jsonl] memory_only/dual/adap_v2/remo/autogov (+ a frozen AUTOGOV): playbook every month, "
          "reflection whenever the slow loop ran, one curator entry per Curator call, full round lessons and "
          "feedback")


def test_memory_logging_legacy_direct():
    """dual_permanent, ADAP-v1 (make_autogover) and dual_permanent_adamo through the engine."""
    from ace_harness import accounting, engine_monthly, harnesses
    from ace_harness.agents import Consolidator, Debater, RiskTuner, Solver
    from ace_harness.memory import ExperienceMemory
    from ace_harness.reward_model import AdaptiveRewardModel
    from ace_harness.risk_harness import ConvictionHarness
    import ace_harness.agents as agents_mod

    for name in ("dual_permanent", "autogover_v1", "dual_permanent_adamo"):
        u = gu.make_universe()
        spy = _PromptSpy(u.anon_universe)
        original = agents_mod.chat
        agents_mod.chat = spy
        try:
            with tempfile.TemporaryDirectory() as tmp:
                solver = Solver(u, include_screener_tool=True, fallback_mode="equal_weight", max_tokens=800,
                                prompt_style="monthly")
                rh = ConvictionHarness(u)
                args = (u, solver, Debater(), Consolidator(), ExperienceMemory(), os.path.join(tmp, "pb.txt"))
                kw = dict(risk_harness=rh, risk_tuner=RiskTuner(), risk_params_path=os.path.join(tmp, "rp.json"))
                if name == "dual_permanent":
                    fn = harnesses.make_dual_permanent(*args, **kw)
                elif name == "autogover_v1":
                    fn = harnesses.make_autogover(*args, max_rounds=3, **kw)
                else:
                    fn = harnesses.make_dual_permanent_adamo(*args, AdaptiveRewardModel(), **kw)
                log = os.path.join(tmp, "d_decisions.jsonl")
                fn = accounting.wrap_with_decision_log(fn, log, u, rh)
                engine_monthly.run_backtest(u, fn, "2024-01-02", "2024-12-31", 1e6, os.path.join(tmp, "r.json"), 20)
                recs = accounting.read_decisions(log)
        finally:
            agents_mod.chat = original
        calls = {}  # the stub replaces llm_client here, so count roles from its call list
        for role, _, _ in spy.calls:
            calls[role] = calls.get(role, 0) + 1
        assert len(recs) == 11
        assert recs[0]["playbook_snapshot"] == _EMPTY_PLAYBOOK
        for k, rec in enumerate(recs):
            assert ("reflection" in rec) == (k > 0) and ("risk_tuner_deltas" in rec) == (k > 0)
            assert rec["critic_playbook"] == rec["playbook_snapshot"]
            for rd in rec["rounds"]:
                if rd["reviewed"]:
                    assert rd["feedback"] == rd["feedback_full"][:300] and len(rd["lessons"]) == rd["n_lessons"]
        n_cur = sum(1 for rec in recs for e in rec.get("curator", []) if e["llm_call"])
        assert all(e["llm_call"] == bool(e["lessons_in"]) for rec in recs for e in rec.get("curator", []))
        assert all(rec.get("curator", True) for rec in recs), "an empty curator list is omitted"
        assert all(rec["reflection"]["realized_through"] == rec["date"] for rec in recs[1:]), "lag 0: t itself"
        assert n_cur == calls.get("consolidator", 0), (name, n_cur, calls)
        assert sum(1 for rec in recs if "reflection" in rec) == calls.get("reflector", 0) == 10
        if name == "dual_permanent_adamo":
            assert all(rec["solver_playbook"].startswith(rec["playbook_snapshot"]) for rec in recs)
        else:
            assert "solver_playbook" not in recs[0]
            spy_prompts = spy.solver_systems
            for rec in recs:
                assert any(rec["playbook_snapshot"] in s for s in spy_prompts if f" on {rec['date']}." in s)
    print("[decisions.jsonl] dual_permanent, ADAP-v1 and dual_permanent_adamo log playbook, reflection, curator "
          "and RiskTuner deltas")


def test_memory_logging_dual_session():
    """dual_session: the playbook changes every round, so each round logs the playbook its Solver and
    critic saw, and there is one curator entry per round; logging leaves every request unchanged."""
    from ace_harness import accounting, engine_monthly, harnesses
    from ace_harness.agents import Consolidator, Debater, Solver
    from ace_harness.risk_harness import ConvictionHarness

    def run(logged):
        u = gu.make_universe()
        spy = _PromptSpy(u.anon_universe)
        with tempfile.TemporaryDirectory() as tmp, _RealChat(spy):
            solver = Solver(u, include_screener_tool=True, fallback_mode="equal_weight", max_tokens=800,
                            prompt_style="monthly")
            rh = ConvictionHarness(u)
            fn = harnesses.make_dual_session(u, solver, Debater(), Consolidator(), max_rounds=5, risk_harness=rh)
            log = os.path.join(tmp, "d_decisions.jsonl")
            if logged:
                fn = accounting.wrap_with_decision_log(fn, log, u, rh)
            results = engine_monthly.run_backtest(u, fn, "2024-01-02", "2024-12-31", 1e6,
                                                  os.path.join(tmp, "r.json"), 20)
            recs = accounting.read_decisions(log) if logged else None
        return spy, results, recs

    plain, res_plain, _ = run(False)
    spy, res, recs = run(True)
    assert spy.calls == plain.calls and res == res_plain, "logging changed a request or a trade"
    assert len(recs) == 11
    multi = 0
    for rec in recs:
        for key in ("playbook_snapshot", "critic_playbook", "reflection", "risk_tuner_deltas"):
            assert key not in rec, (rec["date"], key)
        rounds = rec["rounds"]
        multi += len(rounds) > 1
        assert rounds[0]["playbook"] == _EMPTY_PLAYBOOK, "a fresh session memory every task"
        prompts = [x for x in spy.solver_systems if f" on {rec['date']}." in x]
        for rd in rounds:
            assert rd["reviewed"] and any(f"more):\n{rd['playbook']}\n" in x for x in prompts), rec["date"]
        curator = rec.get("curator", [])
        assert len(curator) == len(rounds), "one consolidate call per round"
        for rd, entry in zip(rounds, curator):
            assert entry["lessons_in"] == rd["lessons"] and entry["llm_call"] == bool(rd["lessons"])
        n_cur = rec["tokens"]["by_role"].get("consolidator", {}).get("calls", 0)
        assert sum(e["llm_call"] for e in curator) == n_cur, rec["date"]
    assert multi > 0, "some task must run more than one round for the per-round playbook to matter"
    print("[decisions.jsonl] dual_session logs each round's playbook and one curator entry per round; "
          "requests and trades unchanged")


def test_logging_never_changes_decisions():
    """The decision log wrapper (with all new fields) leaves the golden call sequences untouched."""
    from ace_harness import accounting
    from ace_harness.risk_harness import ConvictionHarness
    with open(_GOLDEN) as f:
        golden = json.load(f)["systems"]
    for system in ("baseline", "intra", "memory_only+rt", "dual+rt"):
        def make(u, tmp, s=system):
            fn = gu.build_decision_fn(s, u, tmp)
            return accounting.wrap_with_decision_log(fn, os.path.join(tmp, "d.jsonl"), u, ConvictionHarness(u))
        fp, _ = gu.run_with_stub(make)
        assert fp == golden[system], f"{system}: logging changed behaviour\n{fp}\nvs\n{golden[system]}"
    print("[golden] decision logging with memory fields leaves baseline/intra/memory_only+rt/dual+rt identical")


def run_all():
    test_info_date_semantics()
    test_poisoned_future_lag1()
    test_poisoned_future_lag0()
    test_poisoned_future_whole_systems()
    test_request_log()
    test_lag1_end_to_end()
    test_reflector_screener_asof()
    test_memory_logging_run_monthly()
    test_memory_logging_legacy_direct()
    test_memory_logging_dual_session()
    test_logging_never_changes_decisions()
    print("PROTOCOL TESTS PASSED")


if __name__ == "__main__":
    run_all()
