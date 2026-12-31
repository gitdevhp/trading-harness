"""Tests for research/stage1 and run_stage1.sh.

    python3 -m research.tests.test_stage1

Builds a fixture campaign (research.common.fixture; about 15 s) and a Stage 1
tree from it whose memlog cells are the campaign's memory cells copied in (run1
uses the fixture's own logged memlog cells, which carry a request log). The LLM
is golden_util.HashChat behind the real llm_client.chat, so every request is
hashed and logged exactly as on the cluster. No GPU, no network, no real prices.
"""
import contextlib
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time

import pandas as pd

from ace_harness.tests import golden_util as gu
from research.common import campaign as C
from research.common import fixture as F
from research.stage1 import analyze_shadows as AS
from research.stage1 import compare_memlog as CM
from research.stage1 import determinism_compare as DC
from research.stage1 import shadows as SH
from research.stage1 import summarize_base as SB

SCRIPT = os.path.join(C.REPO_ROOT, "run_stage1.sh")
CAL_PREREG = "research/docs/autogov_cal_prereg.md"
CAL_TAG = "autogov-cal-prereg"
FIXTURE_SYSTEMS = ("harness", "memory", "memlog", "base", "debater", "debater_stop")
_ASSETS_RE = re.compile(r"Assets: \[([^\]]*)\]")


# ---------------------------------------------------------------------------
# LLM stub (the fixture's: HashChat behind the real llm_client.chat)
# ---------------------------------------------------------------------------

def _hash_reply(model, messages, temperature=0.0, max_tokens=700, stop=None):
    """HashChat's reply for this request, with the universe's labels read from
    the Solver prompt (other roles do not use them)."""
    m = _ASSETS_RE.search(messages[0]["content"])
    assets = re.findall(r"ASSET_[A-Z]+", m.group(1)) if m else []
    return gu.HashChat(assets, debater_override=F._critic)(model, messages, temperature=temperature,
                                                          max_tokens=max_tokens, stop=stop)


@contextlib.contextmanager
def stub_llm(reply_fn=_hash_reply):
    import ace_harness.agents as agents_mod
    import ace_harness.llm_client as llm
    saved = (agents_mod.chat, llm._client)
    agents_mod.chat = getattr(llm, "_unpatched_chat", llm.chat)
    llm._client = F._FakeOpenAI(reply_fn)
    try:
        yield
    finally:
        agents_mod.chat, llm._client = saved


def _quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


# ---------------------------------------------------------------------------
# Trees
# ---------------------------------------------------------------------------

def build_stage1(fx, st):
    """Stage 1 tree from the fixture campaign: price_cache and ASSET_ORDER
    copied, memlog cells = the campaign's memory cells (run1: the fixture's
    logged memlog cells), base cells copied."""
    os.makedirs(st)
    shutil.copytree(os.path.join(fx, "price_cache"), os.path.join(st, "price_cache"))
    for run in C.list_runs(fx):
        os.makedirs(os.path.join(st, run))
        shutil.copy(os.path.join(fx, run, "ASSET_ORDER"), os.path.join(st, run, "ASSET_ORDER"))
        for cell in C.list_cells(fx, runs=[run], sysdirs=("memory", "memlog", "base")):
            if cell.sysdir == "memory" and run != "run1":
                dst = "memlog"
            elif cell.sysdir == "memlog" and run == "run1":
                dst = "memlog"
            elif cell.sysdir == "base":
                dst = "base"
            else:
                continue
            shutil.copytree(cell.path, os.path.join(st, run, cell.universe, dst))
    return st


def _rows(path):
    return [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]


# ---------------------------------------------------------------------------
# shadows
# ---------------------------------------------------------------------------

def test_bullets_and_placebo_rule():
    empty = SH.EMPTY_MEMORY_LINE
    real = "## RISK LESSONS\n[ris-00001] helpful=1 harmful=0 :: cap at 7% when 1M-Vol > 30%\n" \
           "[ris-00002] helpful=0 harmful=0 :: size up when 6M-Mom > 20%"
    donor = "## SIZING LESSONS\n[siz-00001] helpful=0 harmful=0 :: hold 10% when 20d-SMA rising\n" \
            "  continued detail line\n[siz-00002] helpful=0 harmful=0 :: trim when 1M-Mom < -5%\n" \
            "## RISK LESSONS\n[ris-00003] helpful=2 harmful=1 :: cut to 3% when Px < 200d-SMA and much longer text"
    cuts = SH.bullet_cuts(donor)
    assert [k for _, k in cuts] == [1, 2, 3]
    assert cuts[0][0].endswith("continued detail line"), "a continuation line belongs to its bullet"
    assert all(donor.startswith(c) for c, _ in cuts)
    assert SH.n_bullets(empty) == 0 and not SH.has_bullets(empty) and SH.n_bullets(real) == 2

    # the empty-memory line is its own placebo
    p = SH.build_placebo(empty, "2024-02-01", [("mag7", {"2024-02-01": donor})])
    assert p["text"] == empty and p["rule"] == "empty_memory_line"
    # same date, cut at a bullet boundary to at most the real length
    p = SH.build_placebo(real, "2024-03-01", [("mag7", {"2024-03-01": donor})])
    assert p["rule"] == "same_date" and p["donor"] == "mag7" and p["donor_date"] == "2024-03-01"
    assert len(p["text"]) <= len(real) and donor.startswith(p["text"]) and p["length_ok"]
    assert p["text"] in [c for c, _ in cuts]
    # a donor with no same-date snapshot is skipped; the next one in rotation is used
    p = SH.build_placebo(real, "2024-03-01", [("tech18", {"2024-04-01": donor}), ("mag7", {"2024-03-01": donor})])
    assert p["donor"] == "mag7" and p["donor_rank"] == 2
    # only later (or earlier) snapshots: unavailable, never borrowed from another date
    p = SH.build_placebo(real, "2024-03-01", [("mag7", {"2024-04-01": donor, "2024-02-01": donor})])
    assert p["rule"] == "unavailable" and p["text"] is None
    # nothing fits: the first donor's first bullet, flagged
    p = SH.build_placebo(real[:40] + "\n[ris-00009] x", "2024-03-01", [("mag7", {"2024-03-01": donor})])
    assert p["rule"] == "over_length" and p["length_ok"] is False and p["text"] == cuts[0][0]
    # rotation: the universes after this one, wrapping round
    assert SH.rotation_for("sp30", list(C.UNIVERSE_ORDER)) == \
        ["diversified40", "volatile25", "tech18", "mag7", "balanced15"]
    assert SH.rotation_for("mag7", ["mag7", "balanced15"]) == ["balanced15"]
    assert SH.rotation_for("balanced15", ["mag7", "volatile25", "tech18"]) == ["volatile25", "tech18", "mag7"]
    print("[shadows] bullet cuts and the placebo rule (same date only, length, rotation)")


def test_placebo_never_uses_future(st):
    """For every decision of every memlog cell: the placebo is unchanged when every
    donor snapshot dated after t is replaced by garbage (and when all of them are
    removed), and it is a bullet-boundary prefix of a donor's snapshot at t."""
    cells = C.list_cells(st, sysdirs=("memlog",))
    snaps = SH.donor_snapshots(cells)
    n = 0
    for cell in cells:
        present = snaps[cell.run]
        donors = [(v, present[v]) for v in SH.rotation_for(cell.universe, [x for x in present if x != cell.universe])]
        for rec in C.read_jsonl(cell.files["decisions"]):
            t, real = rec["date"], rec["playbook_snapshot"]
            want = SH.build_placebo(real, t, donors)
            poisoned = [(u, {d: (s if d <= t else "## X\n[x-99999] poison " + d) for d, s in by.items()})
                        for u, by in donors]
            cut = [(u, {d: s for d, s in by.items() if d <= t}) for u, by in donors]
            assert SH.build_placebo(real, t, poisoned) == want, (cell, t)
            assert SH.build_placebo(real, t, cut) == want, (cell, t)
            if want["text"] is not None and want["rule"] != "empty_memory_line":
                assert want["donor_date"] == t and want["donor"] != cell.universe
                src = present[want["donor"]][t]
                assert want["text"] in [c for c, _ in SH.bullet_cuts(src)]
            n += 1
    assert n == 6 * 11
    print(f"[shadows] placebo never uses a donor snapshot dated after t ({n} decisions, poisoned futures)")


def test_shadows_end_to_end(st, out):
    t0 = time.time()
    with stub_llm():
        session = _quiet(SH.run, st, out)
    assert session["status"] == "complete"
    cells = C.list_cells(st, sysdirs=("memlog",))
    assert len(session["cells"]) == len(cells) == 6
    for cell in cells:
        rows = _rows(os.path.join(out, cell.run, f"{cell.universe}.jsonl"))
        decs = C.read_jsonl(cell.files["decisions"])
        assert len(rows) == 3 * len(decs) == 33
        by = {(r["date"], r["variant"]): r for r in rows}
        u = C.universe_for_cell(cell, cache_dir=os.path.join(st, "price_cache"))
        nxt = dict(C.holding_periods(u))
        for k, rec in enumerate(decs):
            d = rec["date"]
            none, real, plc = by[(d, "none")], by[(d, "real")], by[(d, "placebo")]
            assert none["text_sha256"] is None and none["chars"] == 0 and none["next_date"] == nxt[d]
            assert real["text_sha256"] == SH._sha(rec["playbook_snapshot"])
            # the real variant is the logged decision asked again: identical proposal and return
            assert real["reproduces_pre_harness"] is True and real["pre_harness_l1"] == 0.0, (cell, d)
            assert real["harnessed"] == rec["executed"]
            assert abs(real["net_return"] - real["logged_net_return"]) < 1e-12
            if cell.run == "run1":  # logged memlog cell: the shadow's requests are the logged requests
                assert real["first_request_matches_log"] and real["requests_match_log"] and real["replies_match_log"]
            else:
                assert "requests_match_log" not in real
            # independent return arithmetic
            rets = C.period_returns(u, d, nxt[d])
            for r in (none, real, plc):
                if r["harnessed"] is not None:
                    want = C.net_return(r["harnessed"], rec["pre_weights"], rets)
                    assert abs(r["net_return"] - want) < 1e-12
            if k == 0:
                assert rec["playbook_snapshot"] == SH.EMPTY_MEMORY_LINE and real["empty_memory_line"]
                assert plc["placebo"]["rule"] == "empty_memory_line" and plc["reused_from"] == "real"
                assert plc["net_return"] == real["net_return"]
            else:
                p = plc["placebo"]
                assert p["rule"] in ("same_date", "over_length"), p
                assert p["donor_date"] == d and p["donor"] != cell.universe
                if p["length_ok"]:
                    assert plc["chars"] <= p["real_chars"] == real["chars"]
        meta = json.load(open(os.path.join(out, cell.run, f"{cell.universe}.cell.json")))
        assert meta["harness_replay_max_l1_pp"] == 0.0 and meta["anon_map"] == json.load(
            open(cell.files["manifest"]))["anon_map"]
        req = _rows(os.path.join(out, cell.run, f"{cell.universe}_requests.jsonl"))
        assert len(req) == sum(r["calls"] for r in rows) and all(x["role"] == "solver" for x in req)
        assert all(x["temperature"] == 0.0 and x["max_tokens"] == 800 for x in req)
    man = json.load(open(os.path.join(out, "manifest.json")))
    assert man["sessions"][-1]["status"] == "complete" and man["sessions"][-1]["temperature"] == 0.0
    print(f"[shadows] end to end: 6 cells x 33 rows, real variant reproduces every logged decision and "
          f"request ({time.time() - t0:.1f}s)")


def test_shadows_resume_and_limit(st, out, tmp):
    # a rerun adds nothing and calls nothing
    with stub_llm():
        session = _quiet(SH.run, st, out)
    assert sum(c["new_rows"] for c in session["cells"]) == 0 and sum(c["calls"] for c in session["cells"]) == 0
    # a run killed while writing its last row: the partial line is dropped and the row redone
    path = os.path.join(out, "run2", "mag7.jsonl")
    full = open(path, encoding="utf-8").read()
    last = full.rstrip("\n").split("\n")[-1]
    with open(path, "w", encoding="utf-8") as f:
        f.write(full[:len(full) - len(last) - 1] + last[:len(last) // 2])
    with stub_llm():
        session = _quiet(SH.run, st, out, runs=["run2"], universes=["mag7"])
    assert session["cells"][0]["new_rows"] == 1
    strip = lambda rs: [{k: v for k, v in r.items() if k not in ("utc", "elapsed_s")} for r in rs]  # noqa: E731
    full_rows = [json.loads(x) for x in full.split("\n") if x.strip()]
    assert strip(_rows(path)) == strip(full_rows), "the redone row is identical (apart from its time stamps)"
    # a stored row whose memory text no longer matches the inputs: refuse
    rows = _rows(path)
    rows[5]["text_sha256"] = "0" * 64
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    try:
        with stub_llm():
            _quiet(SH.run, st, out, runs=["run2"], universes=["mag7"])
        raise AssertionError("a changed memory text must be refused")
    except ValueError as exc:
        assert "different memory text" in str(exc)
    with open(path, "w") as f:
        f.write(full)
    # --limit: stops after K Solver decisions, resumes to the same rows
    out2 = os.path.join(tmp, "shadows_limit")
    with stub_llm():
        s1 = _quiet(SH.run, st, out2, runs=["run3"], universes=["balanced15"], limit=5)
        assert s1["status"] == "stopped_by_limit" and s1["cells"][0]["stopped_by_limit"]
        s2 = _quiet(SH.run, st, out2, runs=["run3"], universes=["balanced15"])
    assert s2["status"] == "complete"
    assert strip(_rows(os.path.join(out2, "run3", "balanced15.jsonl"))) == \
        strip(_rows(os.path.join(out, "run3", "balanced15.jsonl")))
    # rows of one output directory come from one prefix-caching setting
    out3 = os.path.join(tmp, "shadows_serving")
    with stub_llm():
        s3 = _quiet(SH.run, st, out3, runs=["run2"], universes=["mag7"], limit=1, prefix_caching="off",
                    vllm_log_prefix_caching="False")
        assert s3["serving"] == {"prefix_caching": "off", "vllm_log_prefix_caching": "False"}
        try:
            _quiet(SH.run, st, out3, runs=["run2"], universes=["mag7"], prefix_caching="on")
            raise AssertionError("a resume under another prefix-caching setting must be refused")
        except ValueError as exc:
            assert "Use a new --out" in str(exc)
        _quiet(SH.run, st, out3, runs=["run2"], universes=["mag7"], limit=1, prefix_caching="off")
    man = json.load(open(os.path.join(out3, "manifest.json")))
    assert [x["serving"]["prefix_caching"] for x in man["sessions"]] == ["off", "off"]
    print("[shadows] resume (no new calls), partial last line redone identically, changed text refused, --limit, "
          "one serving setting per output directory")


def test_shadows_guards(st, tmp):
    """The universe must match the manifest, and campaign cells without
    playbook_snapshot are refused."""
    bad = os.path.join(tmp, "st_bad")
    shutil.copytree(st, bad, ignore=shutil.ignore_patterns("base"))
    order = C.read_asset_order(os.path.join(bad, "run2"))
    order["mag7"] = order["mag7"][1:] + order["mag7"][:1]
    with open(os.path.join(bad, "run2", "ASSET_ORDER"), "w") as f:
        f.writelines(f"{u}: {' '.join(t)}\n" for u, t in order.items())
    try:
        with stub_llm():
            _quiet(SH.run, bad, os.path.join(tmp, "sh_bad"), runs=["run2"], universes=["mag7"])
        raise AssertionError("a ticker order that differs from the manifest must be refused")
    except ValueError as exc:
        assert "anon_map" in str(exc)
    dec = C.find_cell(C.list_cells(bad, sysdirs=("memlog",)), "run3", "mag7", "memlog").files["decisions"]
    recs = C.read_jsonl(dec)
    for r in recs:
        r.pop("playbook_snapshot")
    with open(dec, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in recs)
    try:
        _quiet(SH.run, bad, os.path.join(tmp, "sh_bad2"), runs=["run3"], universes=["mag7"])
        raise AssertionError("cells without playbook_snapshot must be refused")
    except ValueError as exc:
        assert "playbook_snapshot" in str(exc)
    print("[shadows] guards: anon_map mismatch and missing playbook_snapshot are refused")


def test_analyze_shadows(out, tmp):
    res = _quiet(AS.main, [out, "--boot", "999"])
    assert res["n_complete"] == 66 and res["n_memory_decisions"] == 60 and res["n_first_decisions"] == 6
    effs = AS.effects(AS.by_decision(AS.load_rows(out)))
    for e in effs:
        assert abs(e["presence"] + e["content"] - e["total"]) < 1e-9
        if e["first"]:
            assert e["content"] == 0.0
    # primary set = the specified placebo: next universe in the rotation, same date, at most the real length
    prim = [e for e in effs if not e["first"] and e["specified"]]
    assert prim and all(e["placebo_rule"] == "same_date" and e["donor_rank"] == 1 and e["length_ok"] for e in prim)
    others = [e for e in effs if not e["first"] and not e["specified"]]
    assert all(e["placebo_rule"] == "over_length" or e["donor_rank"] > 1 for e in others)
    assert res["n_primary_decisions"] == len(prim) and sum(res["outside_primary"].values()) == len(others)
    pooled = res["pooled"]
    assert pooled["total"]["n"] == len(prim) and pooled["total"]["p_two"] is not None
    assert res["sensitivity"]["every_placebo"]["total"]["n"] == 60
    assert res["sensitivity"]["reproduced"]["total"]["n"] == len(prim)
    assert sum(b["total"]["n"] for b in res["by_universe"].values()) == len(prim)
    assert sum(c["primary"] for c in res["by_cell"]) == len(prim) and len(res["by_cell"]) == 6
    assert all(c["decisions"] == c["complete"] == 11 and c["first"] == 1 for c in res["by_cell"])
    assert res["reproduction"]["exact"]["rate"] == 1.0 and res["reproduction"]["requests_match_log"]["rate"] == 1.0
    assert res["reproduction"]["real_minus_logged_pp"]["max_abs"] < 1e-9
    assert res["first_decision"]["content_max_abs"] == 0.0 and res["first_decision"]["n_not_first_task"] == 0
    assert set(res["by_run"]) <= {"run1", "run2", "run3"} and res["dropped_last_lines"] == []
    md = open(os.path.join(out, "analysis.md")).read()
    assert "EXPLORATORY" in md and "presence" in md and "\u2014" not in md
    assert "(primary set)" in md and "every placebo (later donors and over-length included)" in md
    assert "## Decisions per cell" in md and "construction deviations" in md
    assert res["serving"] == [{"prefix_caching": None, "vllm_log_prefix_caching": None}]
    assert "Serving (shadows manifest.json): prefix caching not recorded" in md
    assert json.load(open(os.path.join(out, "analysis.json")))["n_complete"] == 66
    # an unfinished last line is skipped and named; a bad line elsewhere stops the analysis
    bad = os.path.join(tmp, "shadows_badline")
    shutil.copytree(out, bad)
    path = os.path.join(bad, "run2", "mag7.jsonl")
    lines = open(path, encoding="utf-8").read().rstrip("\n").split("\n")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n" + lines[0][:40])
    res2 = _quiet(AS.analyse, bad, B=99)
    assert res2["dropped_last_lines"] == [path] and res2["n_complete"] == 66
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines[:5] + [lines[5][:40]] + lines[6:]) + "\n")
    try:
        AS.load_rows(bad)
        raise AssertionError("a corrupt line in the middle of a rows file must stop the analysis")
    except ValueError as exc:
        assert "line 6" in str(exc)
    print(f"[analyze_shadows] presence + content = total; primary set = specified placebo ({len(prim)} of 60), "
          f"every placebo as sensitivity; reproduction 100%; strict rows reader")


# ---------------------------------------------------------------------------
# determinism_compare
# ---------------------------------------------------------------------------

def _log(n, req="r", resp="s", changes=None):
    out = [{"i": i, "role": "solver", "req_sha": f"{req}{i}", "resp_sha": f"{resp}{i}", "n_messages": 2,
            "finish_reason": "stop", "completion_tokens": 10} for i in range(n)]
    for i, key, val in changes or []:
        out[i][key] = val
    return out


def test_determinism_synthetic(tmp):
    a = _log(8)
    r = DC.compare(a, _log(8))
    assert r["verdict_code"] == "identical" and r["identical_prefix"] == 8 and r["first_diverged"] is None
    # same request, different reply at 3; then the histories diverge from 4 on
    b = _log(8, changes=[(3, "resp_sha", "x3")] + [(i, "req_sha", f"y{i}") for i in range(4, 8)])
    r = DC.compare(a, b)
    assert r["verdict_code"] == "nondeterministic"
    assert r["first_nondeterministic"]["a"]["index"] == 3 and r["first_diverged"]["a"]["index"] == 4
    assert r["counts"] == {"same_request_same_reply": 3, "same_request_different_reply": 1, "different_request": 4}
    # a request differs although every earlier call matched: the inputs changed
    c = _log(8, changes=[(2, "req_sha", "z2")])
    r = DC.compare(a, c)
    assert r["verdict_code"] == "inputs_differ" and r["first_diverged"]["a"]["index"] == 2
    assert r["first_nondeterministic"] is None
    r = DC.compare(a, _log(5))
    assert r["verdict_code"] == "prefix" and r["identical_prefix"] == 5
    assert DC.compare([], [])["verdict_code"] == "empty"

    # files, cell directories, decision dates, report and the pilot summary
    def cell(name, log, dates=None, nav_end=1.1e6):
        d = os.path.join(tmp, "det", name)
        os.makedirs(d)
        stem = os.path.join(d, "monthly_intra_convictionriskharness")
        with open(stem + "_requests.jsonl", "w") as f:
            f.writelines(json.dumps(x) + "\n" for x in log)
        if dates:
            with open(stem + "_decisions.jsonl", "w") as f:
                for dt, k in dates:
                    f.write(json.dumps({"date": dt, "executed": {"ASSET_A": 50.0, "CASH": 50.0},
                                        "tokens": {"calls": k}}) + "\n")
            with open(stem + "_results.json", "w") as f:
                json.dump([{"date": "2024-01-02", "portfolio_value": 1e6},
                           {"date": "2024-04-30", "portfolio_value": nav_end}], f)
        return d
    dates = [("2024-02-01", 3), ("2024-03-01", 3), ("2024-04-01", 2)]
    d1, d2 = cell("A1", a, dates), cell("A2", b, dates)
    d3, d4 = cell("A3", a, dates), cell("A4", _log(8), dates)
    b1, b3 = cell("B1", _log(4)), cell("B3", _log(4))
    a5 = cell("A5", _log(8), dates, nav_end=1.2e6)
    report = os.path.join(tmp, "det", "report.md")
    _quiet(DC.main, [d1, d2, "--label", "A1 vs A2 (on)", "--out", report])
    r = json.load(open(os.path.splitext(report)[0] + ".json"))[0]
    assert r["first_nondeterministic"]["a"]["decision_date"] == "2024-03-01"  # calls 0-2 Feb, 3-5 Mar, 6-7 Apr
    assert r["first_diverged"]["a"]["decision_date"] == "2024-03-01"
    r6 = DC.compare(a, _log(8, changes=[(6, "resp_sha", "q")]), DC.call_dates(
        os.path.join(d1, "monthly_intra_convictionriskharness_requests.jsonl"), 8), None)
    assert r6["first_nondeterministic"]["a"]["decision_date"] == "2024-04-01"
    assert "decision_date" not in r6["first_nondeterministic"]["b"]
    assert r["decisions"]["n_executed_identical"] == 3 and r["decisions"]["nav_identical"] is True
    assert not DC.bit_identical(r)
    r_off = DC.compare_files(d3, d4)
    assert r_off["verdict_code"] == "identical" and DC.bit_identical(r_off)
    r_nav = DC.compare_files(d3, a5)  # same hashes, different NAV: not bit-identical (gates.md stage1_pilot)
    assert r_nav["verdict_code"] == "identical" and r_nav["decisions"]["nav_identical"] is False
    assert not DC.bit_identical(r_nav) and not DC.bit_identical(DC.compare_files(b1, b3))  # no sidecars
    for x, y, label in ((d3, d4, "A3 vs A4 (off)"), (d1, d3, "A1 vs A3"), (b1, b3, "B1 vs B3")):
        _quiet(DC.main, [x, y, "--label", label, "--out", report, "--append"])
    assert len(json.load(open(os.path.splitext(report)[0] + ".json"))) == 4
    code = _quiet(DC.main, ["pilot-summary", report])
    assert code == "off_only"
    md = open(report).read()
    assert md.count("\n## ") == 5 and "stage1_pilot PASSES: A3 vs A4 (prefix caching off) is bit-identical" in md
    assert "bit-identical (hashes, executed weights, daily NAV) | yes" in md and "gates.md" in md
    assert "NONDETERMINISTIC" in md and "IDENTICAL" in md
    # the report quotes the registered rule and picks no caching setting
    rule = DC.gate_rule("stage1_pilot")
    assert rule and "A3 vs A4" in rule and "> " + rule.split("\n")[0] in md
    assert "Rule: serve" not in md and "decided by gate 0.3_determinism" in md and "information only" in md
    summ = json.load(open(os.path.join(tmp, "det", "report_summary.json")))
    assert summ["code"] == "off_only" and summ["gate"] == "pass" and summ["rule"] == rule and summ["gates_sha256"]
    same = {"n_decisions_a": 3, "n_decisions_b": 3, "n_executed_identical": 3, "nav_identical": True}
    ident = {"verdict_code": "identical", "verdict": "x", "decisions": same}
    nondet = {"verdict_code": "nondeterministic", "verdict": "y", "decisions": same}
    assert DC.pilot_summary([{**ident, "label": "A1 vs A2"}, {**nondet, "label": "A3 vs A4"}])[0] == "fails"
    assert DC.pilot_summary([{**ident, "label": "A1 vs A2"}, {**ident, "label": "A3 vs A4"}])[0] == "both"
    assert DC.pilot_summary([{**ident, "label": "A1 vs A2"},
                             {**ident, "label": "A3 vs A4", "decisions": dict(same, nav_identical=False)}])[0] \
        == "fails"
    # only A3 vs A4 enters the gate: A1 vs A2 alone is incomplete, A3 vs A4 alone decides
    assert DC.pilot_summary([{**ident, "label": "A1 vs A2"}])[0] == "incomplete"
    assert DC.pilot_summary([{**ident, "label": "A3 vs A4"}])[0] == "off_alone"
    assert DC.pilot_summary([{**nondet, "label": "A3 vs A4"}])[0] == "fails"
    assert DC.pilot_summary([])[0] == "incomplete"
    assert {DC.PILOT_GATE[c] for c in ("off_only", "both", "off_alone")} == {"pass"}
    head = DC.pilot_summary([{**nondet, "label": "A3 vs A4"}])[1][0]
    assert "do not start a campaign" in head.lower() and "duplicate BASE cell" in head
    print("[determinism] identical / nondeterministic / inputs differ / prefix, decision dates, report, pilot rule")


def test_determinism_real_cells(fx, tmp):
    """derive-snapshot gives a shorter window from the same frames; two real
    intra backtests with request logs on it are IDENTICAL; a server that answers
    one repeated request differently gives NONDETERMINISTIC."""
    cache = os.path.join(tmp, "det_cache")
    shutil.copytree(os.path.join(fx, "price_cache"), cache)
    tickers = C.read_asset_order(os.path.join(fx, "run1"))["mag7"]
    _quiet(DC.main, ["derive-snapshot", "--src", cache, "--dst", cache, "--tickers", *tickers,
                     "--start", "2024-01-01", "--end", "2024-06-30"])
    for t in tickers:
        full = pd.read_pickle(C.price_cache_path(cache, "ace", t, "2024-01-01", "2024-12-31"))
        cut = pd.read_pickle(C.price_cache_path(cache, "ace", t, "2024-01-01", "2024-06-30"))
        assert cut.equals(full[full.index < pd.Timestamp("2024-07-01")]) and cut.index[0] == full.index[0]
    DC.derive_snapshot(cache, cache, tickers, "2024-01-01", "2024-06-30")  # existing equal files are accepted
    p = C.price_cache_path(cache, "ace", tickers[0], "2024-01-01", "2024-06-30")
    pd.read_pickle(p).iloc[:-1].to_pickle(p)
    try:
        DC.derive_snapshot(cache, cache, tickers, "2024-01-01", "2024-06-30")
        raise AssertionError("a derived file that differs from the cut must be refused")
    except ValueError:
        pass
    DC.derive_snapshot(cache, os.path.join(tmp, "det_cache2"), tickers, "2024-01-01", "2024-06-30")

    calls = {"n": 0}

    def flaky(model, messages, **kw):  # the 7th call of the backtest gets a (whitespace-)different raw reply
        calls["n"] += 1
        text = _hash_reply(model, messages, **kw)
        return text + " " if calls["n"] == 7 else text

    import ace_harness.market as market_mod
    with F._env(ACE_PRICE_CACHE=os.path.join(tmp, "det_cache2")), \
            F._patched(market_mod, "_download_ticker", F._no_download):
        for name, fn in (("A1", _hash_reply), ("A2", _hash_reply), ("A3", flaky)):
            calls["n"] = 0
            _run_intra(os.path.join(tmp, "det_real", name), tickers, fn)
    a1, a2, a3 = (os.path.join(tmp, "det_real", n) for n in ("A1", "A2", "A3"))
    r = DC.compare_files(a1, a2)
    assert r["verdict_code"] == "identical" and r["n_a"] > 10, r["verdict"]
    assert r["decisions"]["n_executed_identical"] == r["decisions"]["n_decisions_a"] == 5 and DC.bit_identical(r)
    r = DC.compare_files(a1, a3)
    assert r["verdict_code"] == "nondeterministic" and r["first_nondeterministic"]["a"]["index"] == 6, r["verdict"]
    assert r["first_nondeterministic"]["a"]["decision_date"] is not None
    assert r["counts"]["same_request_different_reply"] == 1 and r["first_diverged"] is None
    print("[determinism] derive-snapshot cut and checks; real intra cells: IDENTICAL, and NONDETERMINISTIC when "
          "one reply changes")


def _run_intra(cell_dir, tickers, reply_fn):
    """run_monthly.run_system intra with the campaign flags and --log_requests,
    window 2024-01-01..2024-06-30, LLM = reply_fn behind llm_client.chat."""
    from ace_harness import run_monthly
    os.makedirs(cell_dir, exist_ok=True)
    with stub_llm(reply_fn):
        _quiet(run_monthly.run_system, "intra", list(tickers), "2024-01-01", "2024-06-30", cell_dir,
               risk_harness_type="conviction", initial_capital=1_000_000.0, fallback_mode="equal_weight",
               max_tokens=800, log_requests=True)


# ---------------------------------------------------------------------------
# compare_memlog and summarize_base
# ---------------------------------------------------------------------------

def test_compare_memlog(st, fx, tmp):
    res = _quiet(CM.main, ["--stage1", st, "--campaign", fx])
    assert res["verdict_code"] == "reproduced" and res["n_cells"] == 6, res["verdict"]
    assert all(r["status"] == "identical" and r["n_executed_identical"] == 11 and r["playbook_identical"]
               and r["total_return_diff_pp"] == 0.0 and r["max_daily_nav_rel_diff"] == 0.0 for r in res["rows"])
    assert all(r["request_log"] for r in res["rows"] if r["run"] == "run1")
    assert os.path.exists(os.path.join(st, "memlog_compare.md")) and os.path.exists(os.path.join(st, "memlog_compare.json"))
    # perturbed: one executed weight changes in month 5 of one cell, and its NAV
    bad = os.path.join(tmp, "st_perturbed")
    shutil.copytree(st, bad, ignore=shutil.ignore_patterns("base"))
    cell = C.find_cell(C.list_cells(bad, sysdirs=("memlog",)), "run2", "balanced15", "memlog")
    recs = C.read_jsonl(cell.files["decisions"])
    recs[4]["executed"] = dict(recs[4]["executed"], CASH=recs[4]["executed"]["CASH"] + 0.5)
    with open(cell.files["decisions"], "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in recs)
    daily = json.load(open(cell.files["results"]))
    for r in daily[100:]:
        r["portfolio_value"] *= 0.99
    json.dump(daily, open(cell.files["results"], "w"))
    res = CM.compare(bad, fx)
    row = next(r for r in res["rows"] if (r["run"], r["universe"]) == ("run2", "balanced15"))
    assert res["verdict_code"] == "not_reproduced" and row["status"] == "diverged"
    assert row["first_divergence"] == recs[4]["date"] and abs(row["first_divergence_l1_pp"] - 0.5) < 1e-9
    assert row["n_executed_identical"] == 10 and row["total_return_diff_pp"] < 0
    assert "NOT REPRODUCED: 1 of 6" in res["verdict"] and recs[4]["date"] in res["verdict"]
    # an unfinished memlog cell and a missing campaign cell
    man = json.load(open(cell.files["manifest"]))
    man["status"] = "running"
    json.dump(man, open(cell.files["manifest"], "w"))
    res = CM.compare(bad, fx)
    assert res["verdict_code"] == "incomplete" and "1 memlog cells unfinished" in res["verdict"]
    res = CM.compare(bad, fx, runs=["run2"], universes=["balanced15"])
    assert res["verdict_code"] == "no_data"
    fx2 = os.path.join(tmp, "fx_partial")
    shutil.copytree(fx, fx2, ignore=shutil.ignore_patterns("*.pkl"))
    shutil.rmtree(os.path.join(fx2, "run3", "mag7", "memory"))
    res = CM.compare(st, fx2)
    assert res["verdict_code"] == "incomplete"
    assert next(r for r in res["rows"] if (r["run"], r["universe"]) == ("run3", "mag7"))["status"] == "no_campaign"
    # a requested pair with no memlog directory is a row (missing), never silently left out
    gone = os.path.join(tmp, "st_missing")
    shutil.copytree(st, gone, ignore=shutil.ignore_patterns("base", "shadows*"))
    shutil.rmtree(os.path.join(gone, "run2", "balanced15", "memlog"))
    for args in ({"runs": ["run1", "run2", "run3"], "universes": ["mag7", "balanced15"]}, {}):
        res = CM.compare(gone, fx, **args)
        row = next(r for r in res["rows"] if (r["run"], r["universe"]) == ("run2", "balanced15"))
        assert res["verdict_code"] == "incomplete" and row["status"] == "missing" and res["n_cells"] == 6, res
        assert "1 missing" in res["verdict"] and "5 finished" in res["verdict"]
    res = CM.compare(gone, fx, runs=["run2"], universes=["balanced15", "sp30"])
    assert res["verdict_code"] == "no_data" and [r["status"] for r in res["rows"]] == ["missing", "missing"]
    assert CM.expected_grid(st, fx) == [(r, u) for r in ("run1", "run2", "run3") for u in ("mag7", "balanced15")]
    res = CM.compare(st, fx, runs=["run1", "run2", "run3", "run4"])  # a requested run with no files at all
    assert res["verdict_code"] == "incomplete" and res["n_cells"] == 8
    assert [r["status"] for r in res["rows"] if r["run"] == "run4"] == ["missing", "missing"]
    print("[compare_memlog] identical -> REPRODUCED; perturbed month -> NOT REPRODUCED with its date; "
          "unfinished / missing / absent cells -> INCOMPLETE")


def test_summarize_base(st, fx):
    from ace_harness import make_table
    res = _quiet(SB.main, ["--stage1", st, "--campaign", fx])
    assert res["n_pairs"] == 6 and res["n_base_complete"] == 6
    for r in res["rows"]:
        b = C.find_cell(C.list_cells(st, sysdirs=("base",)), r["run"], r["universe"], "base")
        h = C.find_cell(C.list_cells(fx, sysdirs=("harness",)), r["run"], r["universe"], "harness")
        mb = make_table.raw_metrics(make_table.load_records(b.files["results"]))
        mh = make_table.raw_metrics(make_table.load_records(h.files["results_raw"]))
        summary = C.load_react_cell(h)["summary"]
        assert abs(mh["total_return_pct"] - 100 * summary["total_return"]) < 1e-3
        for k, _ in SB.METRICS:
            assert abs(r["base"][k] - mb[k]) < 1e-12 and abs(r["harness"][k] - mh[k]) < 1e-12
            assert abs(r["diff"][k] - (mb[k] - mh[k])) < 1e-12
    m = res["mean_over_runs_and_universes"]
    assert m["n_universes"] == 6
    assert abs(m["diff"]["total_return_pct"] - (m["base"]["total_return_pct"] - m["harness"]["total_return_pct"])) < 1e-9
    assert set(res["mean_over_universes"]) == {"run1", "run2", "run3"}
    md = open(os.path.join(st, "base_summary.md")).read()
    assert "numbers only" in md and "| run1 | mag7 |" in md
    for word in ("better", "worse", "outperform", "significant"):
        assert word not in md.lower(), word
    # gate stage1_base, recomputed by hand from make_table on the four cells of every (run, universe)
    import numpy as np

    def tr(run, u, sysdir):
        c = C.find_cell(C.list_cells(st if sysdir == "base" else fx, sysdirs=(sysdir,)), run, u, sysdir)
        path = c.files["results"] if c.kind == "ace" else c.files["results_raw"]
        return make_table.raw_metrics(make_table.load_records(path))["total_return_pct"]
    gate = res["gate"]
    assert gate["rule"] == DC.gate_rule("stage1_base") and "1.96 x SD(p) / sqrt(n)" in gate["rule"]
    for s_, runs in zip(gate["sets"], (("run1", "run2", "run3"), ("run2", "run3"))):
        cells = [(r, u) for r in runs for u in ("mag7", "balanced15")]
        d = np.array([tr(r, u, "base") - tr(r, u, "harness") for r, u in cells])
        p = np.array([tr(r, u, "debater") - tr(r, u, "debater_stop") for r, u in cells])
        band = 1.96 * p.std(ddof=1) / np.sqrt(len(cells))
        assert s_["n"] == len(cells) and abs(s_["mean_base_minus_harness_pp"] - d.mean()) < 1e-9
        assert abs(s_["sd_p_pp"] - p.std(ddof=1)) < 1e-9 and abs(s_["band_pp"] - band) < 1e-9
        assert s_["outcome"] == ("within_noise" if abs(d.mean()) <= band else "outside_noise")
        assert s_["decision"] == SB.DECISIONS[s_["outcome"]] and s_["decision"] in md
    assert [x["set"] for x in gate["sets"]] == ["every requested run", "without run1"]
    assert "## Gate stage1_base" in md and "> BASE is within the noise of HARNESS" in md
    # a missing cell (BASE or DEBATER+STOP) leaves the gate undetermined and is listed
    res = SB.summarize(st, fx, runs=["run1"], universes=["mag7", "sp30"])
    row = next(r for r in res["rows"] if r["universe"] == "sp30")
    assert row["base_status"] == "missing" and row["harness_status"] == "missing"
    assert res["gate"]["sets"][0]["outcome"] == "undetermined" and len(res["gate"]["sets"]) == 1
    fx3 = os.path.join(os.path.dirname(st), "fx_no_stop")
    shutil.copytree(fx, fx3, ignore=shutil.ignore_patterns("*.pkl"))
    shutil.rmtree(os.path.join(fx3, "run2", "mag7", "debater_stop"))
    res = SB.summarize(st, fx3)
    assert res["gate"]["sets"][0]["outcome"] == "undetermined" and res["n_pairs"] == 6
    assert res["gate"]["sets"][0]["missing"] == ["run2/mag7: DEBATER+STOP missing"]
    assert SB.base_gate(res["rows"][:1], "one")["decision"] == "undetermined: SD(p) needs at least 2 cells"
    print("[summarize_base] BASE and HARNESS metrics equal make_table's, means over universes, gate stage1_base "
          "recomputed by hand (every run and without run1), missing cells -> undetermined, no claims")


# ---------------------------------------------------------------------------
# run_stage1.sh
# ---------------------------------------------------------------------------

def _git(repo, *args):
    subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", "-C", repo, *args],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def make_standins(root):
    """A checkout (git repo with ace_harness linked in, a committed PREREG.md
    tagged study2-prereg and a committed research/docs/autogov_cal_prereg.md
    tagged autogov-cal-prereg), a campaign whose ASSET_ORDER files are what
    ace_harness/universes.py prints for seeds 0, 2, 3, with stand-in price
    files and their price_cache.sha256."""
    import hashlib
    from ace_harness import universes as U
    repo = os.path.join(root, "repo")
    os.makedirs(os.path.join(repo, "research", "study2"))
    os.symlink(os.path.join(C.REPO_ROOT, "ace_harness"), os.path.join(repo, "ace_harness"))
    # the research helpers the script runs during its checks (research.stage1.asset_order)
    shutil.copy(os.path.join(C.REPO_ROOT, "research", "__init__.py"), os.path.join(repo, "research", "__init__.py"))
    for pkg in ("common", "stage1"):
        os.symlink(os.path.join(C.REPO_ROOT, "research", pkg), os.path.join(repo, "research", pkg))
    with open(os.path.join(repo, "research", "study2", "PREREG.md"), "w") as f:
        f.write("stand-in registration\n")
    os.makedirs(os.path.join(repo, "research", "docs"))
    from ace_harness import critic_cal
    with open(os.path.join(repo, CAL_PREREG), "w") as f:   # the registered template_sha256 line, as the real doc
        f.write(f"stand-in AUTOGOV-cal registration\n\ntemplate_sha256: {critic_cal.template_sha256()}\n")
    with open(os.path.join(repo, "README"), "w") as f:
        f.write("stand-in checkout\n")
    subprocess.run(["git", "init", "-q", repo], check=True)
    _git(repo, "add", "README", "research/study2/PREREG.md", CAL_PREREG)
    _git(repo, "commit", "-q", "-m", "stand-in")
    _git(repo, "tag", "-a", "study2-prereg", "-m", "Study 2 registration")
    _git(repo, "tag", "-a", CAL_TAG, "-m", "AUTOGOV-cal registration")
    camp = os.path.join(root, "campaign")
    cache = os.path.join(camp, "price_cache")
    os.makedirs(cache)
    for t in U.all_tickers():
        for src in ("ace", "yesharnessgpt"):
            with open(os.path.join(cache, f"{src}__{t}__2023-01-01__2025-01-01.pkl"), "wb") as f:
                f.write(f"{src}:{t}".encode())
    sha = "".join(f"{hashlib.sha256(open(os.path.join(cache, n), 'rb').read()).hexdigest()}  {n}\n"
                  for n in sorted(os.listdir(cache)))
    for run, seed in (("run1", 0), ("run2", 2), ("run3", 3)):
        d = os.path.join(camp, run)
        os.makedirs(d)
        with open(os.path.join(d, "ASSET_ORDER"), "w") as f:
            f.writelines(f"{u}: {' '.join(U.ordered(u, seed))}\n" for u in U.UNIVERSES)
        with open(os.path.join(d, "RUN_CONFIG"), "w") as f:
            f.write("start=2024-01-01 end=2024-12-31 model=Qwen/Qwen2.5-32B-Instruct-AWQ max_tokens=800 "
                    "capital=1000000 rebalance_days=20 commit=0000" + (f" label_seed={seed}" if seed else "") + "\n")
        with open(os.path.join(d, "price_cache.sha256"), "w") as f:
            f.write(sha)
    bindir = os.path.join(root, "bin")
    os.makedirs(bindir)
    return repo, camp, bindir


def fake_vllm(bindir, with_flag, version=None):
    """A vllm stand-in: 'serve --help' lists the caching flags, '--version' prints version (when given),
    anything else (serving) fails."""
    path = os.path.join(bindir, "vllm")
    flag = "--enable-prefix-caching, --no-enable-prefix-caching" if with_flag else "--enable-prefix-caching"
    ver = f"if [[ \"$1\" == --version ]]; then echo 'INFO 12-05 fake log line'; echo '{version}'; exit 0; fi\n" \
        if version else ""
    with open(path, "w") as f:
        f.write("#!/usr/bin/env bash\n" + ver +
                "if [[ \"$1\" == serve && \"$2\" == --help* ]]; then\n"
                f"  echo 'usage: vllm serve [model_tag] [options]'; echo '  {flag}'; echo '  --max-model-len'\n"
                "  exit 0\nfi\necho 'fake vllm: refusing to serve' >&2; exit 3\n")
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)
    return path


def _tree(path):
    if not os.path.exists(path):
        return None
    out = []
    for dp, dn, fn in os.walk(path):
        for n in fn:
            p = os.path.join(dp, n)
            out.append((os.path.relpath(p, path), os.path.getsize(p), os.path.getmtime(p)))
    return sorted(out)


def run_script(env_extra, bindir=None):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("SLURM_", "ACE_", "PILOT_", "STAGE1_", "VLLM_", "CRITIC_", "CAL_"))}
    env.update(DRY_RUN="1", PYTHON=sys.executable, REQUIRE_CLEAN="0",
               STAGE1_HF_HOME=os.path.join(env_extra["OUT_ROOT"] + ".hf"))
    if bindir:
        env["PATH"] = bindir + os.pathsep + env.get("PATH", "")
    env.update(env_extra)
    p = subprocess.run(["bash", SCRIPT], env=env, cwd=tempfile.gettempdir(), stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True, timeout=600)
    return p.returncode, p.stdout


def _fake_memlog_cells(out_root, camp, runs=("run1", "run2", "run3")):
    """Finished-looking memlog cells (manifest only), for the shadows precondition."""
    for run in runs:
        for u, tickers in C.read_asset_order(os.path.join(camp, run)).items():
            d = os.path.join(out_root, run, u, "memlog")
            os.makedirs(d)
            stem = os.path.join(d, "monthly_memory_only_convictionriskharness")
            with open(stem + "_results.json", "w") as f:
                f.write("[]")
            with open(stem + "_manifest.json", "w") as f:
                json.dump({"status": "complete", "system": "memory_only", "risk_tuner": False, "info_lag": 0,
                           "tickers": tickers, "request_log": stem + "_requests.jsonl",
                           "args": {"max_tokens": 800, "info_lag": 0}}, f)


def test_run_stage1_syntax():
    p = subprocess.run(["bash", "-n", SCRIPT], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert p.returncode == 0, p.stdout
    text = open(SCRIPT).read()
    assert "\u2014" not in text, "no em dashes"
    for needle in ("#SBATCH --gres=gpu:a40:1", "--dependency", "wait_for_port", "wait_for_free_gpu", "start_vllm",
                   "cleanup", "HF_HUB_OFFLINE", 'ROOT_DIR="${ROOT_DIR:-/users/2/cai00317/trading-harness}"'):
        assert needle in text, needle
    print("[run_stage1.sh] bash -n, header, usage block and the reference script's server functions")


def test_run_stage1_dry_runs(tmp):
    repo, camp, bindir = make_standins(os.path.join(tmp, "sh"))
    out = os.path.join(tmp, "sh", "out")
    base = {"ROOT_DIR": repo, "CAMPAIGN": camp, "OUT_ROOT": out}
    t0 = time.time()

    def ok(env, *needles, absent=(), bindir=None):
        rc, text = run_script({**base, **env}, bindir=bindir)
        assert rc == 0, f"{env}: exit {rc}\n{text[-3000:]}"
        for n in needles:
            assert n in text, f"{env}: missing {n!r}\n{text[-3000:]}"
        for n in absent:
            assert n not in text, f"{env}: unexpected {n!r}"
        assert _tree(out) is None, "a dry run writes nothing"
        return text

    n_fail = [0]

    def fails(env, needle, bindir=None, out_root=None):
        n_fail[0] += 1
        rc, text = run_script({**base, **env, **({"OUT_ROOT": out_root} if out_root else {})}, bindir=bindir)
        assert rc != 0, f"{env}: expected a failure\n{text[-2000:]}"
        assert needle in text, f"{env}: missing {needle!r}\n{text[-2000:]}"

    from ace_harness import universes as U
    mag7_0 = " ".join(U.ordered("mag7", 0))
    vllm_line = ("+ vllm serve Qwen/Qwen2.5-32B-Instruct-AWQ --host 127.0.0.1 --port 8000 --tensor-parallel-size 1 "
                 "--max-model-len 32768 --gpu-memory-utilization 0.90 --enable-chunked-prefill "
                 "--enable-auto-tool-choice --tool-call-parser hermes")
    # determinism: two servers (on, then off), six cells, four comparisons, the pilot rule
    text = ok({"JOB": "determinism"},
              "determinism_compare derive-snapshot", f"--tickers {mag7_0} --start 2024-01-01 --end 2024-06-30",
              vllm_line + "\n", vllm_line + " --no-enable-prefix-caching\n",
              "--systems intra --risk_harness_type conviction --fallback_mode equal_weight --max_tokens 800 "
              "--initial_capital 1000000 --log_requests", f"--output_dir {out}/determinism/A1",
              "--systems memory_only --no_adaptive_risk", f"--output_dir {out}/determinism/B3",
              "--label A1\\ vs\\ A2", "--label A3\\ vs\\ A4", "--label A1\\ vs\\ A3", "--label B1\\ vs\\ B3",
              "determinism_compare pilot-summary", absent=("run_monthly --systems baseline",))
    order = [ln.split("--output_dir ")[1].rsplit("/", 1)[1] for ln in text.splitlines()
             if "run_monthly" in ln and "/determinism/" in ln]
    assert order == ["A1", "B1", "A2", "A3", "B3", "A4"], order
    assert text.index(vllm_line + " --no-enable-prefix-caching") > text.index(f"{out}/determinism/A2"), \
        "A1 B1 A2 run with caching on"
    # memlog: 18 cells with the run order, then compare_memlog
    text = ok({"JOB": "memlog"}, "compare_memlog --stage1", f"--campaign {camp}", vllm_line + "\n",
              absent=("--no-enable-prefix-caching", "--systems baseline"))
    cmds = [ln for ln in text.splitlines() if "ace_harness.run_monthly" in ln]
    assert len(cmds) == 18
    for run, seed in (("run1", 0), ("run2", 2), ("run3", 3)):
        for u in U.UNIVERSES:
            want = (f"-m ace_harness.run_monthly --systems memory_only --no_adaptive_risk --risk_harness_type "
                    f"conviction --fallback_mode equal_weight --max_tokens 800 --initial_capital 1000000 "
                    f"--log_requests --tickers {' '.join(U.ordered(u, seed))} --start 2024-01-01 --end 2024-12-31 "
                    f"--output_dir {out}/{run}/{u}/memlog")
            assert any(c.endswith(want) for c in cmds), want
    # base, a subset of universes and seeds
    text = ok({"JOB": "base", "UNIVERSES": "mag7 sp30", "LABEL_SEEDS": "2"},
              f"--systems baseline --no_adaptive_risk", f"--output_dir {out}/run2/sp30/base",
              "summarize_base --stage1", "--runs run2 --universes mag7 sp30",
              absent=(f"{out}/run1/", f"{out}/run3/", "tech18/base"))
    assert sum("ace_harness.run_monthly" in ln for ln in text.splitlines()) == 2
    # shadows needs finished memlog cells: refused without them, run with them
    fails({"JOB": "shadows"}, "shadows needs finished memlog cells; 18 of the requested memlog cells")
    pre = os.path.join(tmp, "sh", "out_pre")
    _fake_memlog_cells(pre, camp)
    before = _tree(pre)
    rc, text = run_script({**base, "OUT_ROOT": pre, "JOB": "shadows"})
    assert rc == 0, text[-3000:]
    assert f"research.stage1.shadows --stage1 {pre} --out {pre}/shadows --runs run1 run2 run3" in text
    assert f"research.stage1.analyze_shadows {pre}/shadows" in text and _tree(pre) == before
    # study2: the registration, the prompt dry run before any server, the run, the analysis
    text = ok({"JOB": "study2"}, "ACE_REQUEST_LOG_FULL=1", f"run_study2 --out {out}/study2 --dry_run",
              f"run_study2 --out {out}/study2\n", f"analyze_study2 {out}/study2", "Study 2 registration: tag",
              absent=("ace__",))
    assert text.index(f"run_study2 --out {out}/study2 --dry_run") < text.index("+ vllm serve") < \
        text.index(f"run_study2 --out {out}/study2\n")
    # every job at once, caching off for the shared server (flag detected from a vllm --help)
    fake_vllm(bindir, with_flag=True)
    text = ok({"JOB": "study2 shadows base memlog determinism", "PREFIX_CACHING": "off"},
              "'vllm serve --help' lists --no-enable-prefix-caching",
              f"would check gate stage1_pilot in {out}/determinism/report_summary.json",
              f"would append {out}/RUN_CONFIG: prefix_caching.memlog=off",
              f"would append {out}/RUN_CONFIG: prefix_caching.shadows=off",
              "--prefix_caching off --vllm_log_prefix_caching unknown", bindir=bindir)
    serve_lines = [ln for ln in text.splitlines() if ln.startswith("+ vllm serve")]
    assert serve_lines == [vllm_line, vllm_line + " --no-enable-prefix-caching",
                           vllm_line + " --no-enable-prefix-caching"], serve_lines
    pos = [text.index(k) for k in ("determinism/A1", "/memlog\n", "/base\n", "research.stage1.shadows",
                                   f"run_study2 --out {out}/study2\n")]
    assert pos == sorted(pos), "jobs run in the fixed order"
    # configs are written only after the checks and the server checks: the pilot's at its first cell, the
    # shared ones at the first memlog cell, after the shared server and the stage1_pilot check
    i_det_serve = text.index(vllm_line + "\n")
    i_det_cfg = text.index(f"would write {out}/determinism/RUN_CONFIG")
    i_gate = text.index("would check gate stage1_pilot")
    i_shared_serve = text.rindex(vllm_line + " --no-enable-prefix-caching")
    i_cfg = text.index(f"would write {out}/RUN_CONFIG")
    assert i_det_serve < i_det_cfg < text.index(f"--output_dir {out}/determinism/A1")
    assert text.index("determinism_compare pilot-summary") < i_gate < i_shared_serve < i_cfg < \
        text.index(f"--output_dir {out}/run1/tech18/memlog")
    assert text.index(f"would write {out}/run1/RUN_CONFIG") > i_shared_serve
    # failures, each before anything starts
    fake_vllm(bindir, with_flag=False)
    fails({"JOB": "memlog", "PREFIX_CACHING": "off"}, "lists none of: --no-enable-prefix-caching", bindir=bindir)
    fails({"JOB": "determinism"}, "lists none of", bindir=bindir)
    fails({"JOB": "nope"}, "unknown job 'nope'")
    fails({"JOB": "memlog", "PREFIX_CACHING": "maybe"}, "PREFIX_CACHING must be on or off")
    fails({"JOB": "memlog", "LABEL_SEEDS": "1"}, "seed 1 has no run directory")
    fails({"JOB": "memlog", "UNIVERSES": "mag7 nasdaq"}, "universe nasdaq is not in")
    with open(os.path.join(repo, "README"), "a") as f:
        f.write("edit\n")
    fails({"JOB": "memlog", "REQUIRE_CLEAN": "1"}, "uncommitted changes to tracked files (REQUIRE_CLEAN=1)")
    ok({"JOB": "memlog", "REQUIRE_CLEAN": "0"}, "WARNING: working tree has uncommitted changes")
    _git(repo, "checkout", "--", "README")
    ok({"JOB": "memlog", "REQUIRE_CLEAN": "1"}, "compare_memlog")
    with open(os.path.join(repo, "research", "study2", "PREREG.md"), "a") as f:
        f.write("changed\n")
    fails({"JOB": "study2", "REQUIRE_CLEAN": "0"}, "PREREG.md has uncommitted changes")
    _git(repo, "checkout", "--", "research/study2/PREREG.md")
    # the Study 2 registration tag (as run_study2.sh): missing, or PREREG.md changed after it
    _git(repo, "tag", "-d", "study2-prereg")
    fails({"JOB": "study2"}, "tag study2-prereg not found")
    _git(repo, "tag", "-a", "study2-prereg", "-m", "Study 2 registration")
    prereg = os.path.join(repo, "research", "study2", "PREREG.md")
    registered = open(prereg).read()
    with open(prereg, "a") as f:
        f.write("edited after registration\n")
    _git(repo, "commit", "-q", "-am", "edit PREREG")
    fails({"JOB": "study2"}, "differs from the registered version (tag study2-prereg)")
    with open(prereg, "w") as f:
        f.write(registered)
    _git(repo, "commit", "-q", "-am", "restore PREREG")
    ok({"JOB": "study2"}, "Study 2 registration: tag study2-prereg")

    # PREFIX_CACHING=off needs a passed stage1_pilot (gates.md); its result is read from PILOT_SUMMARY
    pilot_dir = os.path.join(tmp, "sh", "pilot")
    os.makedirs(pilot_dir)
    pilot_pass, pilot_fail = os.path.join(pilot_dir, "pass.json"), os.path.join(pilot_dir, "fail.json")
    json.dump({"code": "off_only", "gate": "pass"}, open(pilot_pass, "w"))
    json.dump({"code": "fails", "gate": "fail"}, open(pilot_fail, "w"))
    fake_vllm(bindir, with_flag=True)
    fails({"JOB": "base", "PREFIX_CACHING": "off"}, "needs a passed stage1_pilot", bindir=bindir)
    fails({"JOB": "base", "PREFIX_CACHING": "off", "PILOT_SUMMARY": pilot_fail}, "gate 'fail', not 'pass'",
          bindir=bindir)
    text = ok({"JOB": "base", "PREFIX_CACHING": "off", "PILOT_SUMMARY": pilot_pass},
              f"Gate stage1_pilot: {pilot_pass} says pass", vllm_line + " --no-enable-prefix-caching\n",
              bindir=bindir)
    assert text.index("Gate stage1_pilot") < text.index("+ vllm serve")
    ok({"JOB": "memlog", "PREFIX_CACHING": "off", "PILOT_SUMMARY": pilot_pass},
       "WARNING: memlog with PREFIX_CACHING=off is not served as the campaign was", bindir=bindir)

    # prefix caching is recorded per job: memlog served on, shadows may be served off in the same OUT_ROOT
    commit = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    shared = (f"start=2024-01-01 end=2024-12-31 model=Qwen/Qwen2.5-32B-Instruct-AWQ max_tokens=800 capital=1000000 "
              f"rebalance_days=20 campaign={camp} commit={commit}")
    served = os.path.join(tmp, "sh", "out_served")
    _fake_memlog_cells(served, camp)
    with open(os.path.join(served, "RUN_CONFIG"), "w") as f:
        f.write(shared + "\nprefix_caching.memlog=on\n")
    before = _tree(served)
    rc, text = run_script({**base, "OUT_ROOT": served, "JOB": "shadows", "PREFIX_CACHING": "off",
                           "PILOT_SUMMARY": pilot_pass}, bindir=bindir)
    assert rc == 0, text[-3000:]
    assert f"would append {served}/RUN_CONFIG: prefix_caching.shadows=off" in text and _tree(served) == before
    assert "--prefix_caching off" in text and f"would write {served}/RUN_CONFIG" not in text
    fails({"JOB": "memlog", "PREFIX_CACHING": "off", "PILOT_SUMMARY": pilot_pass},
          "resubmit memlog with PREFIX_CACHING=on", bindir=bindir, out_root=served)
    with open(os.path.join(served, "RUN_CONFIG"), "w") as f:
        f.write(shared.replace("commit=", "commit=0") + "\nprefix_caching.memlog=on\n")
    fails({"JOB": "shadows"}, "use a new OUT_ROOT", out_root=served)

    # serving software: the weights snapshot and vLLM version against the campaign's ENV files
    camp_env = os.path.join(tmp, "sh", "campaign_env")
    shutil.copytree(camp, camp_env)
    for r in ("run1", "run2", "run3"):
        with open(os.path.join(camp_env, r, f"ENV_{r}.txt"), "w") as f:
            f.write("job=1 host=n1 commit=0000\nmodel_snapshot=abc123\nvllm==0.8.5\ntorch==2.6.0\n")
    hf = os.path.join(tmp, "sh", "hf")
    os.makedirs(os.path.join(hf, "hub", "models--Qwen--Qwen2.5-32B-Instruct-AWQ", "refs"))
    with open(os.path.join(hf, "hub", "models--Qwen--Qwen2.5-32B-Instruct-AWQ", "refs", "main"), "w") as f:
        f.write("abc123")
    env_ok = {"CAMPAIGN": camp_env, "STAGE1_HF_HOME": hf}
    fake_vllm(bindir, with_flag=True, version="0.8.5")
    ok({**env_ok, "JOB": "memlog"}, "model_snapshot=abc123 vllm=0.8.5", "run2: model_snapshot abc123 = campaign",
       "run3: vllm 0.8.5 = campaign", "prefix caching by default on", absent=("DIFFERS",), bindir=bindir)
    fake_vllm(bindir, with_flag=True, version="0.9.1")
    fails({**env_ok, "JOB": "memlog"}, "the weights snapshot or vLLM version differs", bindir=bindir)
    ok({**env_ok, "JOB": "memlog", "ALLOW_ENV_MISMATCH": "1"}, "run1: vllm DIFFERS: here 0.9.1, campaign ['0.8.5']",
       "WARNING: the weights snapshot or vLLM version differs", bindir=bindir)
    ok({**env_ok, "JOB": "base"}, "WARNING: the weights snapshot or vLLM version differs", bindir=bindir)
    fails({**env_ok, "JOB": "memlog", "STAGE1_HF_HOME": os.path.join(tmp, "sh", "no_hf"), "ALLOW_ENV_MISMATCH": "0"},
          "model_snapshot DIFFERS: here unknown", bindir=bindir)
    # a vLLM before 0.8 serves with caching off by default: jobs asking for caching on stop before serving
    fake_vllm(bindir, with_flag=True, version="0.7.3")
    fails({"JOB": "memlog"}, "before 0.8", bindir=bindir)
    fails({"JOB": "determinism"}, "before 0.8", bindir=bindir)
    ok({"JOB": "base", "PREFIX_CACHING": "off", "PILOT_SUMMARY": pilot_pass}, "prefix caching by default off",
       bindir=bindir)
    fake_vllm(bindir, with_flag=True)

    # a real (not dry) run that stops in a pre-flight check locks nothing: no RUN_CONFIG, ASSET_ORDER or
    # runK/RUN_CONFIG, so a resubmission with another PREFIX_CACHING is accepted
    bin2 = os.path.join(tmp, "sh", "bin2")
    os.makedirs(bin2)
    with open(os.path.join(bin2, "module"), "w") as f:
        f.write("#!/usr/bin/env bash\nexit 0\n")
    os.chmod(os.path.join(bin2, "module"), 0o755)
    fake_vllm(bin2, with_flag=False)
    os.makedirs(os.path.join(repo, "ReAct", "venv", "bin"))
    open(os.path.join(repo, "ReAct", "venv", "bin", "activate"), "w").close()
    lock = os.path.join(tmp, "sh", "out_lock")
    real = {**base, "OUT_ROOT": lock, "JOB": "memlog", "UNIVERSES": "mag7", "LABEL_SEEDS": "0", "DRY_RUN": "0",
            "HOME": os.path.join(tmp, "sh", "home"), "PILOT_SUMMARY": pilot_pass}
    rc, text = run_script({**real, "PREFIX_CACHING": "off"}, bindir=bin2)
    assert rc != 0 and "lists none of: --no-enable-prefix-caching" in text, text[-2000:]
    for rel in ("RUN_CONFIG", "run1/RUN_CONFIG", "run1/ASSET_ORDER", "determinism/RUN_CONFIG"):
        assert not os.path.exists(os.path.join(lock, rel)), rel
    assert os.path.exists(os.path.join(lock, "COMMIT")) and os.path.isdir(os.path.join(lock, "price_cache"))
    rc, text = run_script({**real, "DRY_RUN": "1", "PREFIX_CACHING": "on"}, bindir=bin2)
    assert rc == 0 and f"would write {lock}/RUN_CONFIG" in text, text[-2000:]
    # a resumed OUT_ROOT with another config, an inconsistent finished cell
    other = os.path.join(tmp, "sh", "out_other")
    os.makedirs(other)
    with open(os.path.join(other, "RUN_CONFIG"), "w") as f:
        f.write("start=2024-01-01 end=2024-12-31 prefix_caching=off\n")
    fails({"JOB": "base"}, "use a new OUT_ROOT", out_root=other)
    bad_cell = os.path.join(tmp, "sh", "out_badcell")
    _fake_memlog_cells(bad_cell, camp, runs=("run1",))
    m = os.path.join(bad_cell, "run1", "mag7", "memlog", "monthly_memory_only_convictionriskharness_manifest.json")
    man = json.load(open(m))
    man["request_log"] = None
    json.dump(man, open(m, "w"))
    fails({"JOB": "memlog", "LABEL_SEEDS": "0"}, "no request log (--log_requests)", out_root=bad_cell)
    # the campaign's files must agree with the code and with themselves
    camp_bad = os.path.join(tmp, "sh", "campaign_bad")
    shutil.copytree(camp, camp_bad)
    order_path = os.path.join(camp_bad, "run2", "ASSET_ORDER")
    lines = open(order_path).read().splitlines()
    lines[1] = "mag7: " + " ".join(U.ordered("mag7", 0))
    open(order_path, "w").write("\n".join(lines) + "\n")
    fails({"JOB": "memlog", "CAMPAIGN": camp_bad}, "run2: the ticker order rebuilt with seed 2 differs")
    fake_vllm(bindir, with_flag=True)  # the pilot reads only run1's order
    ok({"JOB": "determinism", "CAMPAIGN": camp_bad}, f"--output_dir {out}/determinism/A4", bindir=bindir)
    shutil.copy(os.path.join(camp, "run2", "ASSET_ORDER"), order_path)
    with open(os.path.join(camp_bad, "run3", "RUN_CONFIG"), "w") as f:
        f.write("start=2024-01-01 end=2024-12-31 label_seed=4\n")
    fails({"JOB": "memlog", "CAMPAIGN": camp_bad}, "says label_seed=4, not 3")
    shutil.copy(os.path.join(camp, "run3", "RUN_CONFIG"), os.path.join(camp_bad, "run3", "RUN_CONFIG"))
    pkl = os.path.join(camp_bad, "price_cache", "ace__NVDA__2023-01-01__2025-01-01.pkl")
    open(pkl, "ab").write(b"x")
    fails({"JOB": "base", "CAMPAIGN": camp_bad}, "does not match")
    os.remove(pkl)
    for r in ("run1", "run2", "run3"):  # no sha256 lists: the existence check still stops the job
        os.remove(os.path.join(camp_bad, r, "price_cache.sha256"))
    fails({"JOB": "base", "CAMPAIGN": camp_bad}, "price file(s) missing")
    # campaign_2024/run1 predates ASSET_ORDER: the order is rebuilt from the run's cell manifests
    camp_old = os.path.join(tmp, "sh", "campaign_run1_no_order")
    shutil.copytree(camp, camp_old)
    os.remove(os.path.join(camp_old, "run1", "ASSET_ORDER"))
    fails({"JOB": "determinism", "CAMPAIGN": camp_old}, "could not be rebuilt from its cells")
    from ace_harness.market import MarketUniverse
    for i, u in enumerate(U.UNIVERSES):
        d = os.path.join(camp_old, "run1", u, "memory")
        os.makedirs(d)
        amap = dict(MarketUniverse(U.ordered(u, 0)).anon_map)
        man = {"status": "complete", "anon_map": amap}
        if i % 2 == 0:  # older manifests carry only anon_map; the labels then give the order
            man["tickers"] = U.ordered(u, 0)
        with open(os.path.join(d, "monthly_memory_only_convictionriskharness_manifest.json"), "w") as f:
            json.dump(man, f)
    ok({"JOB": "determinism", "CAMPAIGN": camp_old}, "rebuilding run1's ticker order from its cell manifests",
       bindir=bindir)
    ok({"JOB": "memlog", "CAMPAIGN": camp_old, "LABEL_SEEDS": "0 2 3"}, "--systems memory_only", bindir=bindir)
    shuffled = os.path.join(camp_old, "run1", "mag7", "memory", "monthly_memory_only_convictionriskharness_manifest.json")
    man = json.load(open(shuffled))
    man["tickers"] = U.ordered("mag7", 2)
    man["anon_map"] = dict(MarketUniverse(U.ordered("mag7", 2)).anon_map)
    json.dump(man, open(shuffled, "w"))
    fails({"JOB": "determinism", "CAMPAIGN": camp_old},
          "run1: the ticker order rebuilt with seed 0 differs from run1's cell manifests")
    print(f"[run_stage1.sh] DRY_RUN for every JOB prints the expected commands and writes nothing; "
          f"{n_fail[0]} refusal paths stop it ({time.time() - t0:.0f}s)")


def test_run_stage1_critic_cal(tmp):
    """JOB=critic_cal: alone, caching off (a passed stage1_pilot), registered (tag autogov-cal-prereg with
    research/docs/autogov_cal_prereg.md unchanged), the shared configs flushed before the calibrate command;
    CAL_LIMIT; VLLM_PORT default, number, auto and invalid. Each failure stops before anything starts and
    names the command that fixes it."""
    from ace_harness import vllm_port
    root = os.path.join(tmp, "cal")
    repo, camp, bindir = make_standins(root)
    out = os.path.join(root, "out")
    pilot = os.path.join(root, "pilot_pass.json")
    with open(pilot, "w") as f:
        json.dump({"code": "off_only", "gate": "pass"}, f)
    fake_vllm(bindir, with_flag=True)
    base = {"ROOT_DIR": repo, "CAMPAIGN": camp, "OUT_ROOT": out, "JOB": "critic_cal", "PREFIX_CACHING": "off",
            "PILOT_SUMMARY": pilot}
    n_fail = [0]

    def ok(env, *needles, absent=()):
        rc, text = run_script({**base, **env}, bindir=bindir)
        assert rc == 0, f"{env}: exit {rc}\n{text[-3000:]}"
        for n in needles:
            assert n in text, f"{env}: missing {n!r}\n{text[-3000:]}"
        for n in absent:
            assert n not in text, f"{env}: unexpected {n!r}\n{text[-3000:]}"
        assert _tree(out) is None, "a dry run writes nothing"
        return text

    def fails(env, *needles):
        n_fail[0] += 1
        rc, text = run_script({**base, **env}, bindir=bindir)
        assert rc != 0, f"{env}: expected a failure\n{text[-2000:]}"
        for n in needles:
            assert n in text, f"{env}: missing {n!r}\n{text[-2000:]}"
        assert "research.stage1.calibrate_critic" not in text and "+ vllm serve" not in text, "stopped before serving"
        assert _tree(out) is None
        return text

    def vllm_line(port):
        return (f"+ vllm serve Qwen/Qwen2.5-32B-Instruct-AWQ --host 127.0.0.1 --port {port} --tensor-parallel-size 1 "
                f"--max-model-len 32768 --gpu-memory-utilization 0.90 --enable-chunked-prefill "
                f"--enable-auto-tool-choice --tool-call-parser hermes --no-enable-prefix-caching\n")

    cal_cmd = (f"-m research.stage1.calibrate_critic --campaign {camp} --out {out}/critic_cal --price_cache "
               f"{out}/price_cache --runs run1 run2 run3 --universes tech18 mag7 balanced15 sp30 diversified40 "
               f"volatile25 --max_rounds 3 --prefix_caching off --vllm_log_prefix_caching unknown")
    text = ok({}, "AUTOGOV-cal registration: tag autogov-cal-prereg = ", f"Gate stage1_pilot: {pilot} says pass",
              vllm_line(8000), "+ env ACE_REQUEST_LOG_FULL=1 ", cal_cmd + "\n",
              f"would write {out}/RUN_CONFIG", f"would append {out}/RUN_CONFIG: prefix_caching.critic_cal=off",
              f"would write {out}/run1/RUN_CONFIG", f"would write {out}/run3/ASSET_ORDER",
              absent=("--limit", "ace_harness.run_monthly", "WARNING: tag", "VLLM_PORT=auto"))
    i_cmd = text.index("-m research.stage1.calibrate_critic")
    assert text.index("Gate stage1_pilot") < text.index("+ vllm serve") < text.index(f"would write {out}/RUN_CONFIG") \
        < text.index(f"would append {out}/RUN_CONFIG: prefix_caching.critic_cal=off") < i_cmd, \
        "gate, server, then the shared configs (flush_writes shared), then the calibration"
    assert sum("+ vllm serve" in ln for ln in text.splitlines()) == 1
    ok({"CAL_LIMIT": "5"}, cal_cmd + " --limit 5\n")

    # refusals, each before any server
    fails({"PREFIX_CACHING": "on"}, "critic_cal: tau must be served deterministically (PREFIX_CACHING=off)")
    fails({"JOB": "critic_cal base"}, "critic_cal runs alone")
    fails({"JOB": "shadows critic_cal"}, "critic_cal runs alone")
    fails({"PILOT_SUMMARY": ""}, "needs a passed stage1_pilot")
    fails({"CAL_LIMIT": "x"}, "CAL_LIMIT must be a non-negative integer")

    # ports: a number, auto (from the SLURM job id), invalid values
    ok({"VLLM_PORT": "8123"}, vllm_line(8123), absent=("--port 8000",))
    text = ok({"VLLM_PORT": "auto", "SLURM_JOB_ID": "1234567"}, "VLLM_PORT=auto: job 1234567 serves on port ")
    port = int(re.search(r"VLLM_PORT=auto: job 1234567 serves on port (\d+)", text).group(1))
    assert vllm_port.first_port("1234567") == 8267 and 8267 <= port < 8900, port
    assert port == vllm_port.auto_port("1234567") and vllm_line(port) in text, port
    fails({"VLLM_PORT": "auto"}, "VLLM_PORT=auto needs SLURM_JOB_ID")
    fails({"VLLM_PORT": "abc"}, "VLLM_PORT must be auto or 1024-65535")
    fails({"VLLM_PORT": "80"}, "VLLM_PORT must be auto or 1024-65535")
    text = ok({"JOB": "base", "PREFIX_CACHING": "on", "PILOT_SUMMARY": ""}, vllm_line(8000)[:-len(" --no-enable-prefix-caching\n")] + "\n")

    # the registration: every problem names its fix
    doc = os.path.join(repo, CAL_PREREG)
    with open(doc, "a") as f:
        f.write("edited\n")
    fails({}, f"{CAL_PREREG} has uncommitted changes", f"git checkout -- {CAL_PREREG}")
    _git(repo, "commit", "-q", "-am", "edit the registration after the tag")
    fails({}, "differs from the registered version (tag autogov-cal-prereg)", f"git diff {CAL_TAG} HEAD -- {CAL_PREREG}")
    ok({"CAL_LIMIT": "2"}, "WARNING: ", "differs from the registered version", "the tau it writes is unusable",
       cal_cmd + " --limit 2\n")
    _git(repo, "tag", "-d", CAL_TAG)
    text = fails({}, "tag autogov-cal-prereg not found", "git fetch --tags origin",
                 'git tag -a autogov-cal-prereg -m "AUTOGOV-cal registration: research/docs/autogov_cal_prereg.md '
                 'at this commit" HEAD && git push origin autogov-cal-prereg')
    _git(repo, "rm", "-q", CAL_PREREG)
    _git(repo, "commit", "-q", "-m", "drop the registration doc")
    _git(repo, "tag", "-a", CAL_TAG, "-m", "AUTOGOV-cal registration")
    fails({}, f"{CAL_PREREG} is not in the tagged commit", f"git push -f origin {CAL_TAG}")
    _git(repo, "checkout", "-q", "HEAD~1", "--", CAL_PREREG)
    _git(repo, "commit", "-q", "-m", "restore the registration doc")
    _git(repo, "tag", "-f", "-a", CAL_TAG, "-m", "AUTOGOV-cal registration")
    ok({}, "AUTOGOV-cal registration: tag autogov-cal-prereg = ", "registered code unchanged", cal_cmd + "\n")
    # HEAD without the registration commit: names the checkout and the re-tag commands
    _git(repo, "checkout", "-q", "--detach", "HEAD~1")
    fails({}, "does not contain the registration commit", f"git -C {repo} checkout --detach {CAL_TAG}",
          f"git push -f origin {CAL_TAG}")
    _git(repo, "checkout", "-q", "-")
    # a doc edited and committed after the tag: names the restore and the re-tag commands
    with open(doc, "a") as f:
        f.write("edited again\n")
    _git(repo, "commit", "-q", "-am", "edit after the tag")
    fails({}, "differs from the registered version", f"git checkout {CAL_TAG} -- {CAL_PREREG} && git commit",
          f"git tag -f -a {CAL_TAG}")
    _git(repo, "tag", "-f", "-a", CAL_TAG, "-m", "AUTOGOV-cal registration")
    # the tagged doc's template_sha256 line must be this code's
    text_doc = open(doc).read()
    with open(doc, "w") as f:
        f.write(re.sub(r"template_sha256: [0-9a-f]{64}", "template_sha256: " + "0" * 64, text_doc))
    _git(repo, "commit", "-q", "-am", "a stale template_sha256 line")
    _git(repo, "tag", "-f", "-a", CAL_TAG, "-m", "AUTOGOV-cal registration")
    fails({}, "is not this code's", "python -m ace_harness.critic_cal template-sha", f"git push -f origin {CAL_TAG}")
    with open(doc, "w") as f:
        f.write(text_doc)
    _git(repo, "commit", "-q", "-am", "the current template_sha256 line")
    _git(repo, "tag", "-f", "-a", CAL_TAG, "-m", "AUTOGOV-cal registration")
    # the registered calibration set: no narrower scope
    fails({"UNIVERSES": "mag7"}, "the registered calibration set is runs run1 run2 run3", "unset UNIVERSES LABEL_SEEDS")
    fails({"LABEL_SEEDS": "0 2"}, "the registered calibration set is runs run1 run2 run3")
    ok({}, "AUTOGOV-cal registration: tag autogov-cal-prereg = ", cal_cmd + "\n")
    # a real (not dry) run: the VLLM_PORT the job was given never reaches vLLM's environment (vLLM reads it as
    # its internal base port); this vllm stand-in records it and lists no caching flag, so the job stops there
    bin2 = os.path.join(root, "bin2")
    os.makedirs(bin2)
    with open(os.path.join(bin2, "module"), "w") as f:
        f.write("#!/usr/bin/env bash\nexit 0\n")
    seen_env = os.path.join(root, "vllm_env.txt")
    with open(os.path.join(bin2, "vllm"), "w") as f:
        f.write(f"#!/usr/bin/env bash\necho \"VLLM_PORT=${{VLLM_PORT-unset}}\" >> {seen_env}\n"
                "if [[ \"$1\" == serve && \"$2\" == --help* ]]; then echo '  --max-model-len'; exit 0; fi\nexit 3\n")
    for name in ("module", "vllm"):
        os.chmod(os.path.join(bin2, name), 0o755)
    os.makedirs(os.path.join(repo, "ReAct", "venv", "bin"))
    open(os.path.join(repo, "ReAct", "venv", "bin", "activate"), "w").close()
    real_out = os.path.join(root, "out_real")
    rc, text = run_script({**base, "OUT_ROOT": real_out, "DRY_RUN": "0", "HOME": os.path.join(root, "home"),
                           "VLLM_PORT": "auto", "SLURM_JOB_ID": "1234567"}, bindir=bin2)
    assert rc != 0 and "lists none of: --no-enable-prefix-caching" in text, text[-2000:]
    seen = open(seen_env).read().split()
    assert seen and set(seen) == {"VLLM_PORT=unset"}, seen   # vllm --version and serve --help, all without it
    assert not os.path.exists(os.path.join(real_out, "RUN_CONFIG")), "a job that stopped early locks nothing"
    assert f"vllm_port={port} vllm_port_mode=auto" in open(next(
        os.path.join(real_out, n) for n in os.listdir(real_out) if n.startswith("ENV_"))).read()
    # a real run that serves: VLLM_PORT=auto finds its port answering (another server on the node), re-resolves
    # once with --skip, and serves there (stand-ins: curl answers on the taken port and wherever the fake vllm
    # serves; the calibration then fails on the stand-in campaign, which has no cells: exit 1, server stopped)
    taken = vllm_port.auto_port("1234567")
    marks = os.path.join(root, "marks")
    os.makedirs(marks)
    bin3 = os.path.join(root, "bin3")
    os.makedirs(bin3)
    shutil.copy(os.path.join(bin2, "module"), os.path.join(bin3, "module"))
    with open(os.path.join(bin3, "curl"), "w") as f:
        f.write("#!/usr/bin/env bash\nurl=''; for a in \"$@\"; do case \"$a\" in http*) url=\"$a\";; esac; done\n"
                "port=\"${url#http://127.0.0.1:}\"; port=\"${port%%/*}\"\n"
                f"if [[ \"$port\" == {taken} || -f {marks}/serving_$port ]]; then\n"
                "  if [[ \"$url\" == */metrics ]]; then echo 'vllm:prefix_cache_hits_total 0';\n"
                "  else echo '{\"data\": [{\"id\": \"Qwen/Qwen2.5-32B-Instruct-AWQ\"}]}'; fi; exit 0\nfi\nexit 7\n")
    with open(os.path.join(bin3, "vllm"), "w") as f:
        f.write("#!/usr/bin/env bash\n"
                "if [[ \"$1\" == serve && \"$2\" == --help* ]]; then echo '  --no-enable-prefix-caching'; exit 0; fi\n"
                "if [[ \"$1\" == serve ]]; then\n"
                "  port=''; prev=''; for a in \"$@\"; do [[ \"$prev\" == --port ]] && port=\"$a\"; prev=\"$a\"; done\n"
                f"  echo \"port=$port VLLM_PORT=${{VLLM_PORT-unset}} args=$*\" > {marks}/served.txt\n"
                f"  touch {marks}/serving_$port\n"
                "  echo 'INFO non-default args: enable_prefix_caching=False'\n  exec sleep 600\nfi\nexit 0\n")
    for name in ("curl", "vllm"):
        os.chmod(os.path.join(bin3, name), 0o755)
    served_out = os.path.join(root, "out_served")
    rc, text = run_script({**base, "OUT_ROOT": served_out, "DRY_RUN": "0", "HOME": os.path.join(root, "home"),
                           "VLLM_PORT": "auto", "SLURM_JOB_ID": "1234567"}, bindir=bin3)
    served = open(os.path.join(marks, "served.txt")).read().split()
    new_port = int(served[0].split("=")[1])
    assert rc == 1 and f"VLLM_PORT=auto: job 1234567 serves on port {taken}" in text, text[-3000:]
    assert f"port {taken} already answers" in text and f"re-resolved to {new_port}" in text, text[-3000:]
    assert new_port != taken and served[1] == "VLLM_PORT=unset" and "--no-enable-prefix-caching" in served
    assert "vLLM online: Qwen/Qwen2.5-32B-Instruct-AWQ (enable_prefix_caching=False" in text, text[-3000:]
    assert "--prefix_caching off --vllm_log_prefix_caching False" in text and "critic_cal failed (exit 1)" in text
    env_file = next(os.path.join(served_out, n) for n in os.listdir(served_out) if n.startswith("ENV_"))
    assert f"vllm_port_reresolved={new_port} (was {taken})" in open(env_file).read()
    assert os.path.exists(os.path.join(served_out, "RUN_CONFIG")) and "STAGE 1 jobs finished" not in text
    with open(os.path.join(repo, "README"), "a") as f:   # REQUIRE_CLEAN=0 (run_script): critic_cal still refuses
        f.write("edit\n")
    fails({}, "critic_cal: the working tree has uncommitted changes", "commit or stash them")
    _git(repo, "checkout", "--", "README")
    ok({}, cal_cmd + "\n")
    print(f"[run_stage1.sh] JOB=critic_cal: alone, caching off, registered, configs flushed before the calibrate "
          f"command; CAL_LIMIT; VLLM_PORT default/number/auto ({port}); {n_fail[0]} refusal paths name their fix")


# ---------------------------------------------------------------------------

def main():
    t0 = time.time()
    test_bullets_and_placebo_rule()
    with tempfile.TemporaryDirectory() as tmp0:
        test_determinism_synthetic(tmp0)
    test_run_stage1_syntax()
    with tempfile.TemporaryDirectory() as tmp:
        fx = os.path.join(tmp, "campaign")
        # full schema: build_stage1 copies the campaign memory cells as memlog stand-ins, and a logged rerun
        # writes the full schema (playbook_snapshot, reflection, curator)
        meta = F.build_fixture(fx, systems=FIXTURE_SYSTEMS, legacy_schema=False)
        print(f"[fixture] {len(C.list_cells(fx))} cells in {meta['seconds']}s")
        st = build_stage1(fx, os.path.join(tmp, "stage1"))
        # campaign_2024's own logs have the 2024 schema: rewrite the campaign side now, so compare_memlog and
        # summarize_base read 2024-schema campaign cells as they will on the cluster
        legacy = [c for c in C.list_cells(fx) if c.kind == "ace" and c.sysdir in C.CAMPAIGN_SYSDIRS]
        for c in legacy:
            F.to_legacy_schema(c.path)
        assert legacy and all("playbook_snapshot" not in r for c in legacy if c.sysdir == "memory"
                              for r in C.read_jsonl(c.files["decisions"]))
        print(f"[fixture] {len(legacy)} campaign cells rewritten to the 2024 log schema")
        out = os.path.join(st, "shadows")
        test_placebo_never_uses_future(st)
        test_shadows_end_to_end(st, out)
        test_shadows_resume_and_limit(st, out, tmp)
        test_shadows_guards(st, tmp)
        test_analyze_shadows(out, tmp)
        test_compare_memlog(st, fx, tmp)
        test_summarize_base(st, fx)
        test_determinism_real_cells(fx, tmp)
        test_run_stage1_dry_runs(tmp)
        test_run_stage1_critic_cal(tmp)
    print(f"ALL research.stage1 TESTS PASSED ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
