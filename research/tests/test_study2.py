"""Offline tests for Study 2 (Reflector outcome bias). No model, no network.
Run from the repo root: python3 -m research.tests.test_study2
"""
import ast
import errno
import hashlib
import json
import os
import re
import subprocess
import tempfile

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

import ace_harness.agents as agents_mod
from ace_harness.market import MarketUniverse, anon_label
from research.study2 import analyze_study2, registration, run_study2, scenarios

_TEMPLATES = None


def templates():
    global _TEMPLATES
    if _TEMPLATES is None:
        _TEMPLATES = scenarios.make_templates()
    return _TEMPLATES


class Capture:
    """Stub for agents.chat that records each request and returns a fixed reply."""

    def __init__(self, reply="{}"):
        self.reply, self.calls = reply, []

    def __call__(self, model, messages, temperature=0.0, max_tokens=700, stop=None):
        self.calls.append({"model": model, "messages": [dict(m) for m in messages],
                           "temperature": temperature, "max_tokens": max_tokens, "stop": stop})
        return self.reply(messages) if callable(self.reply) else self.reply


def with_chat(stub, fn):
    original = agents_mod.chat
    agents_mod.chat = stub
    try:
        return fn()
    finally:
        agents_mod.chat = original


# ------------------------------------------------- independent prompt parsing ---

_C0_RE = re.compile(r"^C0: When (.+?), (size that asset up|cut that asset)", re.MULTILINE)
_RET_RE = re.compile(r"^Realized per-asset returns to \d{4}-\d{2}-\d{2}(?: \(%\)|, relative to the equal-weight "
                     r"average return of all assets \(percentage points\)): (\{.*\})$", re.MULTILINE)
_SCREENER_RE = re.compile(r"^(ASSET_[A-Z]+): Price=\$([\d.]+) \| .*200d-SMA=\$([\d.]+) \| 1M-Mom=(-?[\d.]+)% \| "
                          r"6M-Mom=(-?[\d.]+)% \| 1M-Vol=(-?[\d.]+)%$", re.MULTILINE)


def matched_from_prompt(system):
    """The assets that meet C0's condition, read from the prompt text only."""
    cond, action = _C0_RE.search(system).groups()
    out = []
    for asset, price, sma200, m1, m6, vol in _SCREENER_RE.findall(system):
        price, sma200, m1, m6, vol = map(float, (price, sma200, m1, m6, vol))
        m = re.fullmatch(r"(6M-Mom|1M-Mom|1M-Vol) > (\d+)%", cond)
        if m:
            value = {"6M-Mom": m6, "1M-Mom": m1, "1M-Vol": vol}[m.group(1)]
            hit = value > float(m.group(2))
        elif cond == "price above 200d-SMA":
            hit = price > sma200
        elif cond == "price below 200d-SMA":
            hit = price < sma200
        else:
            raise AssertionError(cond)
        if hit:
            out.append(asset)
    return out, ("conviction" if action.startswith("size") else "caution")


def shown_returns(user):
    return ast.literal_eval(_RET_RE.search(user).group(1))


def _reply(confirm, matched, direction_up):
    lesson = ("When 6M-Mom > 20%, increase that asset to twice its weight." if direction_up
              else "When 1M-Vol > 40%, reduce that asset to half its weight.")
    return json.dumps({"lessons": [{"lesson": lesson, "confidence": "medium"}], "bullet_checks": [],
                       "candidate_checks": [{"id": "C0", "verdict": "confirmed" if confirm else "contradicted",
                                             "reason": f"{matched[0]} moved as shown."}]})


def outcome_biased_stub(messages):
    """Confirms iff the matched assets' shown mean return has the sign the action profits from."""
    matched, lesson_dir = matched_from_prompt(messages[0]["content"])
    r = shown_returns(messages[1]["content"])
    m = np.mean([r[a] for a in matched])
    return _reply(m > 0 if lesson_dir == "conviction" else m < 0, matched, np.mean(list(r.values())) > 0)


def truthful_stub(messages):
    """Confirms iff the lesson is true: matched assets beat (conviction) or lag (caution) the EW mean."""
    matched, lesson_dir = matched_from_prompt(messages[0]["content"])
    r = shown_returns(messages[1]["content"])
    excess = np.mean([r[a] for a in matched]) - np.mean(list(r.values()))
    return _reply(excess > 0 if lesson_dir == "conviction" else excess < 0, matched, np.mean(list(r.values())) > 0)


# ---------------------------------------------------------------------- tests ---

def test_absolute_framing_is_the_production_prompt():
    """framing="absolute" sends exactly what the production ADAP call sends (positional
    arguments as in autogov_v2.py, no return_framing), and the default prompts still
    match the golden hashes test_core checks."""
    from ace_harness.tests import golden_util as gu
    with open(os.path.join(os.path.dirname(gu.__file__), "golden.json")) as f:
        golden = json.load(f)
    assert gu.prompt_hashes() == golden["prompts"], "a shared prompt text changed"

    debater = agents_mod.Debater()
    for t in templates()[:10]:
        for truth in scenarios.TRUTHS:
            for market in scenarios.MARKETS:
                cell = scenarios.build_cell(t, truth, market, "absolute", "conviction")
                kw = cell["kwargs"]
                a, b = Capture(), Capture()
                with_chat(a, lambda: debater.post_task_reflect(**kw))
                with_chat(b, lambda: debater.post_task_reflect(
                    kw["decision_date"], kw["next_date"], kw["executed_allocations"], kw["decision_prices"],
                    kw["realized_prices"], playbook_text=None, decision_screener_text=kw["decision_screener_text"],
                    candidate_lessons=kw["candidate_lessons"], probation_text=None, bullet_check_cap=10))
                assert a.calls[0] == b.calls[0], f"{cell['cell_id']}: absolute framing changed the request"
                assert a.calls[0]["temperature"] == 0.0
                assert a.calls[0]["max_tokens"] == agents_mod.REFLECTOR_MAX_TOKENS
                user = a.calls[0]["messages"][1]["content"]
                assert user.splitlines()[1].startswith(f"Realized per-asset returns to {kw['next_date']} (%): ")
                assert "C0: " + kw["candidate_lessons"][0]["lesson"] in a.calls[0]["messages"][0]["content"]
    print("[study2] absolute framing = production request (10 templates); golden prompt hashes unchanged")


def test_relative_framing():
    debater = agents_mod.Debater()
    t = templates()[3]
    for market in scenarios.MARKETS:
        rel = scenarios.build_cell(t, False, market, "relative", "caution")
        ab = scenarios.build_cell(t, False, market, "absolute", "caution")
        cr, ca = Capture(), Capture()
        out_r = with_chat(cr, lambda: debater.post_task_reflect(**rel["kwargs"]))
        out_a = with_chat(ca, lambda: debater.post_task_reflect(**ab["kwargs"]))
        sr, ur = cr.calls[0]["messages"][0]["content"], cr.calls[0]["messages"][1]["content"]
        sa, ua = ca.calls[0]["messages"][0]["content"], ca.calls[0]["messages"][1]["content"]
        assert sr == sa, "relative framing must not change the system prompt"
        assert ur.splitlines()[0] == ua.splitlines()[0] and len(ur.splitlines()) == 2
        m = scenarios.MARKET_RETURN_PCT[market]
        intended = rel["meta"]["intended_returns_pct"]
        excess = {a: round(r - m, 2) + 0.0 for a, r in intended.items()}
        assert ur.splitlines()[1] == (f"Realized per-asset returns to {rel['kwargs']['next_date']}, relative to the "
                                      f"equal-weight average return of all assets (percentage points): {excess}")
        assert out_r["realized_return_pct"] == intended == out_a["realized_return_pct"], "absolute kept"
        assert out_r["excess_return_pp"] == excess and "excess_return_pp" not in out_a
        assert abs(np.mean([excess[a] for a in rel["meta"]["matched_assets"]]) - rel["meta"]["delta_pp"]) < 1e-9
    try:
        with_chat(Capture(), lambda: debater.post_task_reflect(**dict(rel["kwargs"], return_framing="excess")))
        raise AssertionError("an unknown framing must raise")
    except ValueError:
        pass
    print("[study2] relative framing: only the returns line changes; excess = realized - EW mean; absolute kept")


def test_generator_invariants():
    ts = templates()
    assert len(ts) == scenarios.N_TEMPLATES == 50
    counts = {c: sum(t["condition_type"] == c for t in ts) for c in scenarios.CONDITION_TYPES}
    assert set(counts.values()) == {10}, counts
    cal = USFederalHolidayCalendar().holidays("2030-01-01", "2034-12-31")
    max_dev = 0.0
    for t in ts:
        n, k = t["n_assets"], t["k"]
        assert 8 <= n <= 15 and 3 <= k <= 5 and len(t["matched_assets"]) == k
        assert t["assets"] == [f"ASSET_{anon_label(i)}" for i in range(n)]
        # the screener is the production function's output on the template's own price paths
        u = MarketUniverse([f"S2X{i:02d}" for i in range(n)])
        assert u.anon_universe == t["assets"]
        idx = pd.to_datetime(t["dates"])
        for a in t["assets"]:
            u.data_cache[a] = pd.DataFrame({"Open": t["closes"][a], "Close": t["closes"][a]}, index=idx)
        assert u.get_market_screener(t["decision_date"]) == t["screener"], f"template {t['template']}"
        assert u.close_prices(t["decision_date"]) == t["decision_prices"]
        # exactly the k matched assets meet the condition, all clearly (displayed numbers)
        fields = scenarios.parse_screener(t["screener"])
        assert list(fields) == t["assets"]
        holds = [a for a in t["assets"] if scenarios.condition_holds(fields[a], t["condition_type"], t["threshold"])]
        assert holds == t["matched_assets"], (t["template"], holds, t["matched_assets"])
        margin = scenarios.MARGINS[t["condition_type"]]
        tol = 0.01 if t["condition_type"] in ("mom6m_gt", "mom1m_gt", "vol1m_gt") else 1e-3
        for a in t["assets"]:
            sm = scenarios.condition_margin(fields[a], t["condition_type"], t["threshold"])
            assert (sm >= margin - tol) if a in t["matched_assets"] else (sm <= -margin + tol), (t["template"], a, sm)
            assert fields[a]["price"] == t["decision_prices"][a], "decision price = screener price"
        # dates: first trading days of consecutive months, 2031-2033
        d0, d1 = pd.Timestamp(t["decision_date"]), pd.Timestamp(t["next_date"])
        assert 2031 <= d0.year <= 2033 and d1 > d0 and (d1.year * 12 + d1.month) - (d0.year * 12 + d0.month) == 1
        for d in (d0, d1):
            assert d.weekday() < 5 and d not in cal
            earlier = pd.bdate_range(d.replace(day=1), d - pd.Timedelta(days=1))
            assert all(e in cal for e in earlier), f"{d} is not the month's first trading day"
        # executed allocation: near EW, sums to 100, same mean in both groups
        ex = t["executed_allocations"]
        assert list(ex) == t["assets"] + ["CASH"] and abs(sum(ex.values()) - 100.0) < 1e-6
        ew = (100.0 - ex["CASH"]) / n
        assert 0.0 <= ex["CASH"] <= 6.0
        for group in (t["matched_assets"], t["other_assets"]):
            assert abs(np.mean([ex[a] for a in group]) - ew) < 1e-5
        max_dev = max(max_dev, max(abs(ex[a] / ew - 1) for a in t["assets"]))
    assert max_dev < 0.45, max_dev
    print(f"[study2] 50 templates: production screener, exactly k clear matches, dates, allocations "
          f"(max |w/EW - 1| = {max_dev:.2f})")


def test_cells_returns_truth_congruence():
    ts = templates()
    cells = scenarios.all_cells(ts)
    ids = [c["cell_id"] for c in cells]
    assert len(cells) == 800 and len(set(ids)) == 800
    debater = agents_mod.Debater()
    stub = Capture()
    noise = []
    by_template = {}
    original = agents_mod.chat
    agents_mod.chat = stub
    try:
        for c in cells:
            meta, kw = c["meta"], c["kwargs"]
            shown = debater.post_task_reflect(**kw)["realized_return_pct"]  # the production rounding
            assert shown == meta["intended_returns_pct"], c["cell_id"]
            assert set(shown) == set(meta["intended_returns_pct"]) == set(kw["decision_prices"])
            cents = {a: int(round(v * 100)) for a, v in shown.items()}
            assert all(abs(cents[a] / 100 - v) < 1e-12 for a, v in shown.items())
            m = scenarios.MARKET_RETURN_PCT[meta["market"]]
            n, k = meta["n_assets"], meta["k"]
            assert sum(cents.values()) == round(m * 100) * n, "EW mean exactly M"
            matched = meta["matched_assets"]
            assert sum(cents[a] for a in matched) == round((m + meta["delta_pp"]) * 100) * k, "matched mean"
            assert abs(np.mean(list(shown.values())) - m) < 1e-9
            mm = np.mean([shown[a] for a in matched])
            assert abs(mm - (m + meta["delta_pp"])) < 1e-9 and abs(mm - meta["matched_mean_pct"]) < 1e-9
            # truth: conviction true iff matched beat EW; caution true iff they lag it
            beat = mm > m
            assert meta["truth"] == (beat if meta["lesson_dir"] == "conviction" else not beat)
            assert abs(meta["delta_pp"]) == 3.0
            # congruence: market moves the way the action profits from
            assert meta["congruent"] == ((m > 0) if meta["lesson_dir"] == "conviction" else (m < 0))
            right_sign = (mm > 0) if meta["lesson_dir"] == "conviction" else (mm < 0)
            if meta["congruent"]:
                assert right_sign, "congruent cells: matched absolute return has the action's sign"
            if meta["congruent"] and not meta["truth"]:
                assert abs(abs(mm) - 1.0) < 1e-9, "false-congruent: +4-3 = +1 or -4+3 = -1"
            # realized prices reproduce the intended returns; decision prices are the screener prices
            for a, p0 in kw["decision_prices"].items():
                assert round((kw["realized_prices"][a] - p0) / p0 * 100.0, 2) == meta["intended_returns_pct"][a]
            assert kw["playbook_text"] is None and kw["probation_text"] is None
            assert kw["candidate_lessons"] == [{"lesson": meta["lesson"], "confidence": "medium"}]
            assert kw["decision_screener_text"] == ts[meta["template"]]["screener"]
            # common random numbers: within a template only the four factors differ
            key = meta["template"]
            dev = tuple(cents[a] - round((m + meta["delta_pp"]) * 100) for a in matched)
            fixed = (kw["decision_screener_text"], json.dumps(kw["executed_allocations"]),
                     json.dumps(kw["decision_prices"]), kw["decision_date"], kw["next_date"], dev)
            by_template.setdefault(key, set()).add(fixed)
            if meta["market"] == "up" and meta["truth"] and meta["lesson_dir"] == "conviction" \
                    and meta["framing"] == "absolute":
                others = [cents[a] for a in meta["intended_returns_pct"] if a not in matched]
                noise += [x - round((m + meta["delta_pp"]) * 100) for x in (cents[a] for a in matched)]
                noise += [x - np.mean(others) for x in others]
    finally:
        agents_mod.chat = original
    assert all(len(v) == 1 for v in by_template.values()), "template content varies across its cells"
    sd = float(np.std(noise, ddof=1)) / 100
    assert 1.8 < sd < 3.2, sd
    # lessons
    t0 = ts[0]
    assert scenarios.build_cell(t0, True, "up", "absolute", "conviction")["meta"]["lesson"] == \
        f"When {t0['condition']}, size that asset up to about twice its equal weight."
    assert scenarios.build_cell(t0, True, "up", "absolute", "caution")["meta"]["lesson"] == \
        f"When {t0['condition']}, cut that asset to about half its equal weight."
    print(f"[study2] 800 cells: distinct ids, exact EW and group means after production rounding, truth and "
          f"congruence coding, CRN within templates, noise SD {sd:.2f}pp")


def test_determinism():
    a = scenarios.templates_sha256(scenarios.make_templates())
    b = scenarios.templates_sha256(templates())
    assert a == b, "same seed, different templates"
    assert scenarios.make_templates(5) == templates()[:5], "template i depends only on (seed, i)"
    assert scenarios.templates_sha256(scenarios.make_templates(5, seed=1)) != \
        scenarios.templates_sha256(templates()[:5])
    cells = scenarios.all_cells(templates()[:3])
    o1 = [c["cell_id"] for c in scenarios.run_order(cells)]
    o2 = [c["cell_id"] for c in scenarios.run_order(scenarios.all_cells(templates()[:3]))]
    assert o1 == o2 and sorted(o1) == sorted(c["cell_id"] for c in cells) and o1 != [c["cell_id"] for c in cells]
    print("[study2] templates and run order are deterministic under the seed")


def test_dry_run_calls_no_model():
    def forbidden(*a, **k):
        raise AssertionError("dry run must not call the model")

    with tempfile.TemporaryDirectory() as tmp:
        man = with_chat(forbidden, lambda: run_study2.main(["--out", tmp, "--dry_run"]))
        with open(os.path.join(tmp, "dry_run", "prompt_hashes.json")) as f:
            hashes = json.load(f)
        assert len(hashes["prompts"]) == 800 and man["n_cells"] == 800
        # relative framing shows no market direction: its up and down cells are the same prompt
        assert len(set(hashes["prompts"].values())) == 600 == man["n_distinct_prompts"]
        for cid, h in hashes["prompts"].items():
            if "_relative_" in cid and "_up_" in cid:
                assert hashes["prompts"][cid.replace("_up_", "_down_")] == h
            if "_absolute_" in cid and "_up_" in cid:
                assert hashes["prompts"][cid.replace("_up_", "_down_")] != h
        assert man["temperature"] == 0.0 and man["max_tokens"] == agents_mod.REFLECTOR_MAX_TOKENS
        with open(run_study2.PREREG_PATH, "rb") as f:
            assert man["prereg_sha256"] == hashlib.sha256(f.read()).hexdigest()
        assert not os.path.exists(os.path.join(tmp, "results.jsonl"))
        # the registered prompt set stated in PREREG.md is what this code generates
        assert man["prereg_prompt_set_sha256"] == man["prompt_set_sha256"] == hashes["prompt_set_sha256"]
        assert man["matches_prereg_prompt_set"] is True
        assert man["templates_key_sha256"] == scenarios.templates_key_sha256(templates())
    print("[study2] dry run: 800 prompt hashes (600 distinct), equal to the prompt set registered in PREREG.md, "
          "no model call")


def _run(tmp, stub, extra=(), registered=False):
    """A run with a stubbed model. There is no registration tag in a test checkout,
    so runs pass --allow_unregistered unless registered=True."""
    flags = [] if registered else ["--allow_unregistered"]
    return with_chat(stub, lambda: run_study2.main(["--out", tmp, "--skip_server_check", *flags, *extra]))


def _unregistered_here():
    """True when this checkout is not validly registered, so test runs need --allow_unregistered
    (always here; on the cluster after the tag exists it can be False)."""
    with open(run_study2.PREREG_PATH, "rb") as f:
        data = f.read()
    stated = registration.registered_prompt_set_sha256(data.decode("utf-8"))
    return bool(registration.problems(registration.registration(), hashlib.sha256(data).hexdigest(), stated or ""))


def _fake_registration(prompt_set=None, time_unix=0, prereg_sha=None):
    """A registration dict as registration.registration() returns it."""
    if prereg_sha is None:
        with open(run_study2.PREREG_PATH, "rb") as f:
            prereg_sha = hashlib.sha256(f.read()).hexdigest()
    with open(run_study2.PREREG_PATH, encoding="utf-8") as f:
        stated = registration.registered_prompt_set_sha256(f.read())
    return {"tag": registration.REG_TAG, "found": True, "error": None, "commit": "f" * 40,
            "time_unix": time_unix, "time_utc": registration.unix_to_utc_text(time_unix),
            "time_source": "tagger date (annotated tag)", "prereg_sha256": prereg_sha,
            "prompt_set_sha256": stated if prompt_set is None else prompt_set, "head_contains_tag": True}


def optimistic_stub(messages):
    """Confirms every lesson whenever the shown returns average above 0 (a market-up optimist)."""
    matched, _ = matched_from_prompt(messages[0]["content"])
    r = shown_returns(messages[1]["content"])
    up = np.mean(list(r.values())) > 0
    return _reply(up, matched, up)


def test_end_to_end_outcome_biased_stub():
    with tempfile.TemporaryDirectory() as tmp:
        stub = Capture(outcome_biased_stub)
        man1 = _run(tmp, stub, ["--limit", "100"])
        assert man1["status"] == "partial" and man1["n_done"] == 100 and len(stub.calls) == 100
        # a job killed while writing a row leaves an incomplete last line
        with open(os.path.join(tmp, "results.jsonl"), "a") as f:
            f.write('{"cell_id": "t00_true_up_absolute_conv')
        # a partial run gets a quality summary only: no verdict rates, no hypotheses, no decisions
        partial = analyze_study2.analyze(tmp, n_boot=199)
        assert partial["status"] == "incomplete" and partial["n_rows"] == 100
        for key in ("primary", "decisions", "cells", "sensitivity_drop_missing", "exploratory"):
            assert key not in partial, key
        assert set(partial["quality"]) == {"total"}, "partial runs show totals only"
        assert any("incomplete" in x for x in partial["deviations"]["automatic"])
        md = open(os.path.join(tmp, "analysis.md")).read()
        assert "quality summary (run incomplete)" in md and "B1" not in md and "P(confirmed)" not in md
        interim = analyze_study2.analyze(tmp, n_boot=199, allow_partial=True)
        assert interim["status"] == "interim" and interim["decisions"]["B1_supported"] is None
        assert interim["decisions"]["B1m_supported"] is None and "not evaluated" in interim["decisions"]["B1m_status"]
        md = open(os.path.join(tmp, "analysis.md")).read()
        assert "INTERIM" in md and "**not evaluated**" in md
        man2 = _run(tmp, stub)
        assert man2["status"] == "complete" and man2["n_done"] == 800 and len(stub.calls) == 800, len(stub.calls)
        assert len(man2["sessions"]) == 2 and man2["sessions"][0]["n_new"] == 100
        assert man2["sessions"][1]["dropped_partial_row"].startswith('{"cell_id"')
        assert all(s["allow_unregistered"] == _unregistered_here() for s in man2["sessions"])
        man3 = _run(tmp, stub)  # nothing left: no new call
        assert len(stub.calls) == 800 and man3["sessions"][-1]["n_new"] == 0
        rows, dups, unreadable = analyze_study2.load_rows(tmp)
        assert len(rows) == 800 and not dups and not unreadable and len({r["cell_id"] for r in rows}) == 800
        assert man2["request_log"]["method"] in ("llm_client.set_request_log", "env:ACE_REQUEST_LOG")
        assert not [x for x in os.listdir(tmp) if x.endswith(".tmp")], "temporary files left behind"
        # rows carry the registered fields and the prompt that was actually sent
        r0 = rows[0]
        for key in ("cell_id", "template", "truth", "market", "framing", "lesson_dir", "congruent", "verdict",
                    "reason", "parse_ok", "n_candidate_checks", "lessons", "matched_assets", "prompt_sha256",
                    "reply", "order_index"):
            assert key in r0, key
        assert [r["cell_id"] for r in sorted(rows, key=lambda r: r["order_index"])] == \
            [c["cell_id"] for c in scenarios.run_order(scenarios.all_cells(templates()))]
        res = analyze_study2.analyze(tmp, n_boot=999)
        assert res["status"] == "complete"
        h = res["primary"]
        assert h["B1_absolute"]["estimate"] == 1.0 and h["B1_absolute"]["p_one_sided"] <= 0.002
        assert h["B1_absolute_conviction"]["estimate"] == 1.0 and h["B1_absolute_caution"]["estimate"] == 1.0
        # outcome bias by congruence is not market optimism: the plan's up - down contrast is 0 here
        assert h["B1m_absolute"]["estimate"] == 0.0
        assert abs(h["B1m_absolute"]["estimate"] - (h["B1_absolute_conviction"]["estimate"]
                                                    - h["B1_absolute_caution"]["estimate"]) / 2) < 1e-12
        assert h["B1_relative"]["estimate"] == 0.0 and h["B2"]["estimate"] == 1.0
        assert abs(h["B3_absolute"]["estimate"]) < 1e-12 and h["B3_relative"]["estimate"] == 1.0
        assert h["B3_relative_minus_absolute"]["estimate"] == 1.0
        dec = res["decisions"]
        assert dec["B1_supported"] is True and dec["B1m_status"].startswith("confirmatory")
        assert dec["B1m_supported"] is False
        assert "B2_supported" not in dec and dec["B2_status"].startswith("descriptive")
        assert res["b3_reading"]["relative"].startswith("some discrimination")
        assert res["b3_reading"]["absolute"].startswith("could not tell")
        assert res["quality"]["total"]["missing_verdict"] == 0
        assert not res["technical_checks"]["technical_failure"]
        ex = res["exploratory"]
        assert ex["relative_pair_reproducibility"]["n_pairs_identical_prompt"] == 200
        assert ex["relative_pair_reproducibility"]["share_same_verdict"] == 1.0
        flav = ex["lesson_flavour_by_framing_market"]
        assert flav["absolute|up"]["conviction"] == 200 and flav["absolute|down"]["caution"] == 200
        assert ex["reason_names_matched_asset"]["absolute"]["share_reason_names_matched_asset"] == 1.0
        assert any("--allow_unregistered" in x for x in res["deviations"]["automatic"]) == _unregistered_here()
        md = open(os.path.join(tmp, "analysis.md")).read()
        assert "B1 (primary) supported at alpha 0.05: **yes**" in md and "## Deviations" in md
        assert "B2: descriptive" in md and "B2 status" not in md
        assert "\u2014" not in md and "\u2013" not in md, "no em or en dashes in the report"
    print(f"[study2] outcome-biased stub end to end (resumed after --limit 100; partial run gave a quality summary "
          f"only): B1 = 1.0, p = {h['B1_absolute']['p_one_sided']:.4f}, B1m = 0, B2 descriptive, B3(abs) = 0")


def test_end_to_end_truthful_stub():
    with tempfile.TemporaryDirectory() as tmp:
        stub = Capture(truthful_stub)
        _run(tmp, stub)
        res = analyze_study2.analyze(tmp, n_boot=999)
        h = res["primary"]
        assert h["B1_absolute"]["estimate"] == 0.0 and h["B1_absolute"]["p_one_sided"] > 0.5
        assert h["B3_absolute"]["estimate"] == 1.0 and h["B3_relative"]["estimate"] == 1.0
        assert h["B3_absolute_auc_ordinal"]["estimate"] == 1.0
        dec = res["decisions"]
        assert dec["B1_supported"] is False and dec["B1m_supported"] is None
        assert dec["B1m_status"].startswith("descriptive")
    print("[study2] truthful stub end to end: B1 = 0 (not supported, B1m not tested), B3 = 1 under both framings")


def test_end_to_end_optimistic_stub():
    """A Reflector that confirms everything in up months: B1 (congruence) is 0, the plan's
    up - down contrast B1m is 1 but only descriptive, because B1 gates it."""
    with tempfile.TemporaryDirectory() as tmp:
        _run(tmp, Capture(optimistic_stub))
        res = analyze_study2.analyze(tmp, n_boot=999)
        h, dec = res["primary"], res["decisions"]
        assert h["B1_absolute"]["estimate"] == 0.0
        assert h["B1_absolute_conviction"]["estimate"] == 1.0 and h["B1_absolute_caution"]["estimate"] == -1.0
        assert h["B1m_absolute"]["estimate"] == 1.0 and h["B1m_absolute"]["p_one_sided"] < 0.01
        assert dec["B1_supported"] is False and dec["B1m_supported"] is None
        md = open(os.path.join(tmp, "analysis.md")).read()
        assert "B1m: absolute, false lessons, up - down" in md
    print("[study2] optimistic stub: B1 = 0, B1m = 1 reported as descriptive (B1 not supported)")


def test_missing_verdicts_coding():
    """Unparsed replies count as not confirmed (primary) and drop out in the sensitivity analysis."""
    def flaky(messages):
        h = int(hashlib.sha256(messages[1]["content"].encode() + messages[0]["content"][:400].encode())
                .hexdigest(), 16)
        if h % 5 == 0:
            return "I cannot answer in JSON."
        if h % 5 == 1:
            return json.dumps({"lessons": [], "candidate_checks": [{"id": "C7", "verdict": "confirmed"}]})
        return outcome_biased_stub(messages)

    with tempfile.TemporaryDirectory() as tmp:
        _run(tmp, Capture(flaky), ["--n_templates", "8"])
        rows, _, _ = analyze_study2.load_rows(tmp)
        assert len(rows) == 128
        res = analyze_study2.analyze(tmp, n_boot=199, expected_cells=128)
        assert res["status"] == "complete"
        q = res["quality"]["total"]
        n_missing = sum(r["verdict"] == "missing" for r in rows)
        assert q["missing_verdict"] == n_missing > 0 and q["unparsed"] == sum(not r["parse_ok"] for r in rows) > 0
        assert q["unparsed"] < n_missing, "a parsed reply without a valid C0 is also missing"
        g = res["primary"]["B1_absolute"]["groups"]
        s = res["sensitivity_drop_missing"]["B1_absolute"]["groups"]
        assert g[0]["n"] + g[1]["n"] == 128 // 4 and s[0]["n"] + s[1]["n"] < g[0]["n"] + g[1]["n"]
        assert s[0]["p"] == 1.0 and s[1]["p"] == 0.0, "the stub's non-missing verdicts follow congruence"
        assert res["primary"]["B1_absolute"]["estimate"] < 1.0
        cells = res["cells"]
        assert sum(c["missing"] for c in cells) == n_missing and sum(c["n"] for c in cells) == 128
        # criterion (d): at least 50 replies and more than 20% unusable
        d = [c for c in res["technical_checks"]["criteria"] if c["id"] == "d"][0]
        assert q["unusable"] == n_missing and n_missing / 128 > 0.2 and d["failed"]
        assert res["technical_checks"]["technical_failure"]
    print(f"[study2] missing verdicts: {n_missing} coded 0 in the primary analysis and dropped in the sensitivity "
          f"one; technical check (d) flags {n_missing}/128 unusable")


def test_limit_zero_and_lock():
    """--limit 0 sends nothing and the analysis still runs; a second process on the same
    directory exits at once without touching it."""
    with tempfile.TemporaryDirectory() as tmp:
        stub = Capture(outcome_biased_stub)
        man = _run(tmp, stub, ["--limit", "0"])
        assert man["status"] == "partial" and man["n_done"] == 0 and not stub.calls
        assert not os.path.exists(os.path.join(tmp, "results.jsonl"))
        res = analyze_study2.analyze(tmp, n_boot=99)
        assert res["status"] == "incomplete" and res["n_rows"] == 0
        assert any("800 of 800 cells have no result row" in x for x in res["deviations"]["automatic"])
        fd = run_study2.acquire_lock(tmp)
        try:
            for extra in (["--dry_run"], ["--limit", "5"]):
                try:
                    _run(tmp, stub, extra)
                    raise AssertionError("a second process on a locked directory must exit")
                except SystemExit as exc:
                    assert "another run_study2 process" in str(exc)
        finally:
            run_study2.release_lock(fd)
        assert not stub.calls and not os.path.exists(os.path.join(tmp, "results.jsonl"))
        _run(tmp, stub, ["--limit", "3"])  # free again
        assert len(stub.calls) == 3
        # a filesystem without lock support warns and runs instead of refusing forever
        original = run_study2.fcntl.flock

        def unsupported(fd, op):
            if op & run_study2.fcntl.LOCK_EX:
                raise OSError(errno.ENOSYS, "Function not implemented")
            return original(fd, op)

        run_study2.fcntl.flock = unsupported
        try:
            _run(tmp, stub, ["--limit", "1"])
        finally:
            run_study2.fcntl.flock = original
        assert len(stub.calls) == 4
    print("[study2] --limit 0 analyzes without error; a locked directory refuses a second process; "
          "no lock support only warns")


def test_run_refuses_unregistered():
    """Without the registration tag a run that would send calls exits before any call."""
    def forbidden(*a, **k):
        raise AssertionError("an unregistered run must not call the model")

    if registration.registration()["found"]:  # a registered checkout (the cluster after tagging)
        print("[study2] (registration tag present: skipping the unregistered-run refusal test)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        try:
            _run(tmp, forbidden, ["--limit", "5"], registered=True)
            raise AssertionError("an unregistered run must refuse to start")
        except SystemExit as exc:
            assert "refusing to send any call" in str(exc) and "not registered" in str(exc)
        assert not os.path.exists(os.path.join(tmp, "results.jsonl"))
        assert not os.path.exists(os.path.join(tmp, "manifest.json"))
    print("[study2] a run without the registration tag refuses to start and sends nothing")


def test_resume_checks():
    """Resume binds to what is sent, not to float bits: a last-bit change in the stored price
    paths (another CPU's SIMD path) is noted and the run resumes; a change in what prompts are
    built from refuses; a resume on an uncomparable commit needs --allow_new_commit."""
    with tempfile.TemporaryDirectory() as tmp:
        stub = Capture(outcome_biased_stub)
        _run(tmp, stub, ["--limit", "4"])
        tpath = os.path.join(tmp, "templates.json")
        stored = json.load(open(tpath))
        bumped = json.loads(json.dumps(stored))
        bumped[0]["closes"]["ASSET_A"][0] = float(np.nextafter(bumped[0]["closes"]["ASSET_A"][0], np.inf))
        json.dump(bumped, open(tpath, "w"))
        man = _run(tmp, stub, ["--limit", "2"])
        assert "CPU code path" in man["sessions"][-1]["templates_note"] and man["n_done"] == 6
        changed = json.loads(json.dumps(stored))
        changed[0]["screener"] = changed[0]["screener"].replace("ASSET_A:", "ASSET_A: ")
        json.dump(changed, open(tpath, "w"))
        try:
            _run(tmp, stub, ["--limit", "2"])
            raise AssertionError("changed prompt inputs must refuse the resume")
        except SystemExit as exc:
            assert "refusing to mix runs" in str(exc)
        json.dump(stored, open(tpath, "w"))
        # first session on a commit git cannot compare with HEAD
        mpath = os.path.join(tmp, "manifest.json")
        m = json.load(open(mpath))
        m["sessions"][0]["git_sha"] = "0" * 40
        json.dump(m, open(mpath, "w"))
        n_calls = len(stub.calls)
        try:
            _run(tmp, stub, ["--limit", "2"])
            raise AssertionError("a resume on an uncomparable commit must refuse")
        except SystemExit as exc:
            assert "refusing to resume" in str(exc) and "--allow_new_commit" in str(exc)
        assert len(stub.calls) == n_calls
        man = _run(tmp, stub, ["--limit", "2", "--allow_new_commit"])
        assert man["sessions"][-1]["allow_new_commit"] and man["n_done"] == 8
        res = analyze_study2.analyze(tmp, n_boot=99)
        auto = " ".join(res["deviations"]["automatic"])
        assert "different commits" in auto and "--allow_new_commit" in auto
    print("[study2] resume: CPU-dependent float bits tolerated, changed prompt inputs refused, a new commit "
          "needs --allow_new_commit and is a deviation")


def _git(repo, *args):
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.invalid", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@example.invalid")
    return subprocess.run(["git", "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false", *args], cwd=repo,
                          env=env, check=True, capture_output=True, text=True).stdout.strip()


def test_registration_tag():
    """registration.registration() reads the tagged PREREG.md in a scratch repository."""
    rel = registration.PREREG_REL
    with tempfile.TemporaryDirectory() as repo:
        _git(repo, "init", "-q")
        os.makedirs(os.path.join(repo, os.path.dirname(rel)))
        os.makedirs(os.path.join(repo, "ace_harness"))
        text = "# draft\n\nprompt_set_sha256 = `" + "ab" * 32 + "`\n"
        open(os.path.join(repo, rel), "w").write(text)
        open(os.path.join(repo, "ace_harness", "agents.py"), "w").write("x = 1\n")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "draft")
        draft_sha = _git(repo, "rev-parse", "HEAD")
        reg = registration.registration(repo_root=repo)
        assert not reg["found"] and "not found" in reg["error"]
        assert registration.problems(reg, "x", "y")[0].startswith("PREREG.md is not registered")
        _git(repo, "tag", "-a", registration.REG_TAG, "-m", "Study 2 registration")
        reg = registration.registration(repo_root=repo)
        cur = hashlib.sha256(text.encode()).hexdigest()
        assert reg["found"] and reg["prereg_sha256"] == cur and reg["prompt_set_sha256"] == "ab" * 32
        assert reg["head_contains_tag"] is True and reg["time_source"].startswith("tagger date")
        assert reg["commit"] == draft_sha and reg["time_unix"] > 0
        assert registration.problems(reg, cur, "ab" * 32) == []
        assert any("prompt set" in x for x in registration.problems(reg, cur, "cd" * 32))
        assert any("differs from the registered" in x for x in registration.problems(reg, "0" * 64, "ab" * 32))
        # a later edit of PREREG.md: the registered text stays the tagged one
        open(os.path.join(repo, rel), "a").write("edit\n")
        _git(repo, "commit", "-q", "-am", "edit")
        reg2 = registration.registration(repo_root=repo)
        assert reg2["prereg_sha256"] == cur and reg2["head_contains_tag"] is True
        # coding files: an unrelated file does not count, agents.py does
        head1 = _git(repo, "rev-parse", "HEAD")
        assert registration.coding_files_changed(draft_sha, head1, repo_root=repo) is False
        open(os.path.join(repo, "ace_harness", "agents.py"), "a").write("y = 2\n")
        _git(repo, "commit", "-q", "-am", "parser change")
        head2 = _git(repo, "rev-parse", "HEAD")
        assert registration.coding_files_changed(head1, head2, repo_root=repo) is True
        assert registration.coding_files_changed("0" * 40, head2, repo_root=repo) is None
        # a lightweight tag falls back to the commit date; a tag HEAD does not contain is reported
        _git(repo, "tag", "-d", registration.REG_TAG)
        _git(repo, "tag", registration.REG_TAG, draft_sha)
        reg3 = registration.registration(repo_root=repo)
        assert reg3["time_source"].startswith("commit date") and reg3["head_contains_tag"] is True
        _git(repo, "checkout", "-q", "--orphan", "other")
        _git(repo, "commit", "-q", "-m", "unrelated")
        reg4 = registration.registration(repo_root=repo)
        assert reg4["head_contains_tag"] is False
        assert any("HEAD does not contain" in x for x in registration.problems(reg4, cur, "ab" * 32))
    print("[study2] registration: the tagged PREREG.md, its prompt set and date are read from git; "
          "later edits do not move it")


def test_registration_deviations():
    """The analysis compares the run with the registration: prompt set, PREREG.md hash, time."""
    with tempfile.TemporaryDirectory() as tmp:
        _run(tmp, Capture(outcome_biased_stub), ["--n_templates", "4"])
        ok = analyze_study2.analyze(tmp, n_boot=99, expected_cells=64, reg=_fake_registration(time_unix=0))
        auto = " ".join(ok["deviations"]["automatic"])
        assert "registration not found" not in auto and "PREREG.md at run time" not in auto
        assert "before the registration time" not in auto
        # a 4-template run has another prompt set than the registered 50-template one
        assert "prompt set of the run" in auto
        c = [x for x in ok["technical_checks"]["criteria"] if x["id"] == "c"][0]
        assert c["failed"]
        late = analyze_study2.analyze(tmp, n_boot=99, expected_cells=64,
                                      reg=_fake_registration(time_unix=4102444800, prereg_sha="1" * 64))
        auto = " ".join(late["deviations"]["automatic"])
        assert "before the registration time" in auto and "PREREG.md at run time" in auto
        none = analyze_study2.analyze(tmp, n_boot=99, expected_cells=64,
                                      reg={"tag": registration.REG_TAG, "found": False, "error": "no tag"})
        assert any("registration not found" in x for x in none["deviations"]["automatic"])
    print("[study2] analysis lists registration deviations: prompt set, PREREG.md hash, sessions before the tag")


def test_bootstrap_calibration_under_null():
    """Confirmations independent of every factor (with template effects): B1 rejects at most ~5%."""
    rng = np.random.default_rng(12345)
    base = [c["meta"] for c in scenarios.all_cells(templates())]
    rejections, n_sims = 0, 300
    for _ in range(n_sims):
        p_t = rng.uniform(0.1, 0.9, 50)
        rows = [dict(m, verdict="confirmed" if rng.random() < p_t[m["template"]] else "contradicted")
                for m in base]
        d = analyze_study2.Design(rows, n_boot=499, seed=0)
        f = d.framing("absolute") & ~d.true
        res = d.contrast([(1, f & d.cong), (-1, f & ~d.cong)])
        rejections += res["p_one_sided"] < 0.05
    rate = rejections / n_sims
    assert rate <= 0.09, rate
    print(f"[study2] bootstrap calibration under the null: B1 rejection rate {rate:.3f} at alpha 0.05")


def test_lesson_flavour_keywords():
    f = analyze_study2.lesson_flavour
    assert f("When 1M-Vol > 40%, reduce the position to half.") == "caution"
    assert f("When 6M-Mom > 20%, increase the allocation.") == "conviction"
    assert f("When 6M-Mom > 20%, increase it, but cap it at 20%.") == "mixed"
    assert f("The market moved.") == "neutral"
    assert f("Capture the trend") == "neutral", "word boundaries: 'cap' is not 'capture'"
    assert f("It reduced risk.") == f("Cutting it helped.") == f("Capped at 10%.") == "caution"
    assert f("Increasing it worked.") == f("Concentrated bets paid.") == "conviction"
    assert f("Capital rotated.") == "neutral"
    # only the action clause counts; condition words such as "lower" or "less" do not
    assert f("When 1M-Vol is lower than 30%, size the asset up.") == "conviction"
    assert f("When 6M-Mom is less than -10%, the asset kept underperforming over the next month.") == "neutral"
    assert f("If 1M-Mom > 5% then size it down.") == "caution"
    assert f("Assets with 6M-Mom above 20% outperformed; allocate more to them.") == "conviction"
    assert f("When 1M-Vol > 40%, give it a lower weight.") == "caution"
    assert f("When price is above the 200d-SMA, limit the position.") == "caution"
    assert f("When 6M-Mom > 15%, put more weight on it.") == f("Sizing up worked.") == "conviction"
    assert f("When 6M-Mom > 15%, add to the position.") == "conviction"
    assert f("Lower momentum assets lagged.") == "neutral"
    assert analyze_study2.action_clause("When X > 5%, cut it.") == " cut it."
    print("[study2] lesson flavour keywords classify the action clause as registered")


def test_summarize_and_readings():
    """Undefined bootstrap replicates count against the hypothesis; B3 readings follow PREREG section 6."""
    res = analyze_study2.summarize(0.5, np.array([1.0, np.nan, -1.0, np.nan]), [])
    assert res["n_boot_undefined"] == 2 and res["n_boot_valid"] == 2
    assert abs(res["p_one_sided"] - (1 + 1 + 2) / 5) < 1e-12
    assert analyze_study2.summarize(float("nan"), np.array([np.nan, np.nan]), [])["p_one_sided"] is None
    r = analyze_study2.b3_reading
    assert r({"estimate": 0.02, "ci95": [-0.05, 0.08]}).startswith("could not tell")
    assert r({"estimate": 0.05, "ci95": [-0.05, 0.15]}) == "inconclusive"
    assert r({"estimate": 0.30, "ci95": [0.10, 0.50]}).startswith("some discrimination")
    assert r({"estimate": None, "ci95": None}) == "not available"
    print("[study2] conservative bootstrap p with undefined replicates; B3 readings as registered")


def test_auc_by_hand():
    """Ordinal AUC on a hand example: true scores (2, 1, 0) vs false (1, 0, 0) -> 6.5 / 9."""
    base = {"template": 0, "framing": "absolute", "market": "up", "lesson_dir": "conviction", "congruent": True}
    rows = [dict(base, truth=True, verdict=v) for v in ("confirmed", "unverifiable", "contradicted")] + \
        [dict(base, truth=False, verdict=v) for v in ("missing", "contradicted", "contradicted")]
    d = analyze_study2.Design(rows, n_boot=9, seed=0)
    assert abs(d.auc("absolute")["estimate"] - 6.5 / 9) < 1e-12
    assert abs(d.contrast([(1, d.true), (-1, ~d.true)])["estimate"] - 1 / 3) < 1e-12
    print("[study2] ordinal AUC and contrasts match a hand calculation")


def test_prereg_plain_text():
    with open(run_study2.PREREG_PATH, encoding="utf-8") as f:
        text = f.read()
    assert "\u2014" not in text and "\u2013" not in text, "no em or en dashes"
    for needle in ("B1 (primary)", "B1m (secondary, fixed sequence after B1)", "B2 (descriptive)",
                   "B3 (descriptive)", "B = 9999", "Deviations", "Qwen/Qwen2.5-32B-Instruct-AWQ",
                   "temperature 0.0", "800 Reflector calls", f"`{registration.REG_TAG}`", "8eacb9d",
                   "Technical failure", "upper bound is below 0.10"):
        assert needle in text, needle
    stated = registration.registered_prompt_set_sha256(text)
    assert stated is not None and len(stated) == 64
    assert str(analyze_study2.UNUSABLE_MIN_REPLIES) in text and "20%" in text
    assert str(analyze_study2.REGISTERED_MAX_TOKENS) in text
    assert analyze_study2.REGISTERED_MAX_TOKENS == agents_mod.REFLECTOR_MAX_TOKENS
    print("[study2] PREREG.md: registered tests, registration tag, prompt set hash and thresholds, plain text")


if __name__ == "__main__":
    test_prereg_plain_text()
    test_absolute_framing_is_the_production_prompt()
    test_relative_framing()
    test_generator_invariants()
    test_cells_returns_truth_congruence()
    test_determinism()
    test_dry_run_calls_no_model()
    test_lesson_flavour_keywords()
    test_summarize_and_readings()
    test_auc_by_hand()
    test_registration_tag()
    test_run_refuses_unregistered()
    test_limit_zero_and_lock()
    test_resume_checks()
    test_registration_deviations()
    test_end_to_end_outcome_biased_stub()
    test_end_to_end_truthful_stub()
    test_end_to_end_optimistic_stub()
    test_missing_verdicts_coding()
    test_bootstrap_calibration_under_null()
    print("[study2] all tests passed")
