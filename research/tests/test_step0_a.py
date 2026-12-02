"""Tests for the Step 0 modules of component step0-a (gates, integrity,
fallback audit, determinism, same-state noise, protocol and cost, report, driver).

    python3 -m research.tests.test_step0_a [--fixture DIR]

Builds the fixture campaign (research.common.fixture) in a temporary directory
(about 30 s) unless --fixture points at one, plus a small Stage 1 fixture with
request logs. Runs every module end to end through its CLI, then
run_step0.sh from another working directory. No GPU, no network.
"""
import argparse
import contextlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

from ace_harness.engine_monthly import run_backtest
from ace_harness.market import anon_label
from research.common import campaign as C
from research.common import fixture as F
from research.common.harness_replay import ace_apply
from research.step0 import divergence as D
from research.step0 import fallback_audit as FA
from research.step0 import integrity as I
from research.step0 import protocol_cost as PC
from research.step0 import report as R
from research.step0 import same_state_noise as SS

REPO = C.REPO_ROOT
DRIVER = os.path.join(REPO, "research", "step0", "run_step0.sh")
MY_MODULES = {"integrity": "0.1_integrity", "fallback_audit": "0.2_fallbacks", "divergence": "0.3_determinism",
              "same_state_noise": "0.7_same_state_noise", "protocol_cost": "0.8_protocol_cost"}


def run_mod(module, campaign, out, *extra):
    proc = subprocess.run([sys.executable, "-m", f"research.step0.{module}", "--campaign", campaign, "--out", out,
                           *extra], cwd=REPO, capture_output=True, text=True)
    assert proc.returncode == 0, f"{module} failed:\n{proc.stdout}\n{proc.stderr}"
    with open(os.path.join(out, MY_MODULES[module] + ".json")) as f:
        return json.load(f)


def _no_nan(token):
    raise AssertionError(f"{token} in JSON output")


def check_schema(out, check_id, campaign):
    path = os.path.join(out, check_id + ".json")
    with open(path) as f:
        data = json.load(f)
    assert set(data) >= {"check", "title", "gate", "results"}, sorted(data)
    assert data["check"] == check_id and isinstance(data["title"], str) and data["title"]
    gate = data["gate"]
    assert set(gate) >= {"rule", "outcome", "decision"}, sorted(gate)
    assert gate["rule"] == R.gate_rule(check_id) and gate["rule"] != R.MISSING_RULE, "rule not quoted from gates.md"
    assert isinstance(gate["decision"], str) and gate["decision"]
    assert data["results"]["campaign"] == os.path.abspath(campaign)
    with open(path) as f:
        json.loads(f.read(), parse_constant=_no_nan)
    md = os.path.join(out, check_id + ".md")
    with open(md) as f:
        lines = f.read().splitlines()
    assert lines[0].startswith(f"## {check_id}:"), lines[0]
    assert len(lines) <= 75, f"{md}: {len(lines)} lines"
    return data


def _write_jsonl(path, records):
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def _decisions_path(campaign, run, uni, sysdir):
    cell = C.find_cell(C.list_cells(campaign, runs=[run], universes=[uni], sysdirs=[sysdir]), run, uni, sysdir)
    return cell.files["decisions"]


# ---------------------------------------------------------------------------
# gates.md and report helpers
# ---------------------------------------------------------------------------

def test_gates_and_report_helpers(tmp):
    rules = R.load_gates()
    for cid in R.CHECK_ORDER + ("stage1_base", "stage1_pilot"):
        assert rules.get(cid), f"gates.md has no rule for {cid}"
    with open(R.GATES_PATH) as f:
        text = f.read()
    assert "committed before any Step 0 output" in text and "## Amendments" in text
    assert "\u2014" not in text and "\u2013" not in text, "no dashes in gates.md"
    assert "1.4 pp/month" in rules["0.7_same_state_noise"] and "0.5 pp L1" in text
    assert "at least 90%" in rules["0.2_fallbacks"] and "above 20%" in rules["0.2_fallbacks"]
    assert "0.30 pp/month" in rules["power"] and "1.96 x SD(p) / sqrt(n)" in rules["stage1_base"]
    assert R.gate_rule("0.6_regimes_lag1") == R.gate_rule("0.6_regimes")
    assert R.gate_rule("0.6_regimes_excl_run1") == R.gate_rule("0.6_regimes")
    assert R.gate_rule("no_such_check") == R.MISSING_RULE
    info = R.gates_info()
    assert len(info["sha256"]) == 64 and info["path"] == "research/step0/gates.md"
    assert R.rule_quoted(R.gate_rule("0.7_same_state_noise"), "0.7_same_state_noise")
    assert R.rule_quoted({"a": rules["0.5_memory"].split("\n")[0]}, "0.5_memory")
    assert not R.rule_quoted("If sigma is large, add streams.", "0.7_same_state_noise")
    assert R._demote("# a\n## b\ntext") == "## a\n### b\ntext" and R._demote("## a\nx") == "## a\nx"
    j = R.jsonable({"x": np.float64("nan"), "y": np.int64(3), "z": (1, 2), "w": {2, 1}, "b": np.bool_(True),
                    "inf": float("inf"), "arr": np.array([1.5, 2.5])})
    assert j == {"x": None, "y": 3, "z": [1, 2], "w": [1, 2], "b": True, "inf": None, "arr": [1.5, 2.5]}
    assert R.fnum(None) == "-" and R.fnum(1.234, 1) == "1.2" and R.fnum(0.5, 2, True) == "+0.50"
    fake = [("0.1_integrity", {"gate": {"outcome": {"run1": {"verdict": "exclude"}}, "decision": "x"}}, None),
            ("0.6_regimes", {"gate": {"decision": "Placebo: rate 29% > 10%: switch to permutation. PERSIST3: the "
                                                  "sign stays (+)."}}, None),
            ("0.6_regimes_lag1", {"gate": {"decision": "Placebo: rate 14% > 10%: switch to permutation. PERSIST3: "
                                                       "the sign flips to (-)."}}, None)]
    assert R.primary_regime_variant(fake) == "0.6_regimes_excl_run1"
    assert R.variant_differences(fake) == [("0.6_regimes", "0.6_regimes_lag1", "PERSIST3", "the sign stays (+)",
                                            "the sign flips to (-)")]
    fake[0][1]["gate"]["outcome"]["run1"]["verdict"] = "keep_flagged"
    assert R.primary_regime_variant(fake) == "0.6_regimes"
    assert R.decision_parts({"a": "n=3: do y."}) == {"a": "do y"} and R.decision_parts("keep it.") == {"": "keep it"}
    # a report over one check and one failed module
    out = os.path.join(tmp, "report_unit")
    R.write_check(out, "0.7_same_state_noise", "t", {"x": 1.0}, "keep", {"campaign": "/c"}, ["body"])
    os.makedirs(os.path.join(out, "errors"))
    with open(os.path.join(out, "errors", "power.log"), "w") as f:
        f.write("Traceback\nValueError: boom\n")
    path = R.build_report(out)
    with open(path) as f:
        rep = f.read()
    assert "Campaign: `/c`" in rep and "| 0.7_same_state_noise |" in rep and "## 0.7_same_state_noise: t" in rep
    assert "`power` (power)" in rep and "ValueError: boom" in rep
    print("[report] gates.md rules, helpers, report layout")


# ---------------------------------------------------------------------------
# 0.1 integrity
# ---------------------------------------------------------------------------

def test_integrity(fx, meta, tmp):
    out = os.path.join(tmp, "out_integrity")
    data = run_mod("integrity", fx, out)
    check_schema(out, "0.1_integrity", fx)
    oc = data["gate"]["outcome"]
    assert oc["run1"] == {"verdict": "keep_flagged", "run_code_touched": [], "files_touched": ["run_run1_refresh.sh"]}
    assert oc["run2"]["verdict"] == "clean" and oc["run3"]["verdict"] == "clean"
    assert data["gate"]["decision"].startswith("Keep run1, flagged"), data["gate"]["decision"]
    pr = data["results"]["per_run"]
    assert pr["run1"]["order_kind"] == "canonical" and pr["run2"]["order_kind"] == "shuffled"
    assert pr["run1"]["manifests"]["git_dirty"] == {"True": 14} and pr["run2"]["manifests"]["git_dirty"] == {"False": 14}
    assert all(all(v["consistency"].values()) for v in pr.values())
    assert all(not v["price_sha256"]["mismatch"] and v["price_sha256"]["n_checked"] == 36 for v in pr.values())
    for uni, order in meta["asset_order"]["run2"].items():
        for i, t in enumerate(order):
            assert data["results"]["label_positions"][uni][t]["run2"] == f"ASSET_{anon_label(i)}"
    patch = pr["run1"]["patches"]["1700001"]["files"]["run_run1_refresh.sh"]
    assert patch["lines"] == ["-#SBATCH --time=72:00:00", "+#SBATCH --time=24:00:00"]

    # planted: a run-code patch (exclude) and a dirty run with no patch (unverifiable)
    camp = os.path.join(tmp, "integ_campaign")
    unis = set(meta["universes"])
    shutil.copytree(os.path.join(fx, "run1"), os.path.join(camp, "run1"), ignore=lambda d, names: unis & set(names))
    shutil.copytree(os.path.join(fx, "run2"), os.path.join(camp, "run2"),
                    ignore=lambda d, names: (unis - {"mag7"}) & set(names))
    with open(os.path.join(camp, "run1", "git_diff_999.patch"), "w") as f:
        f.write("diff --git a/ace_harness/agents.py b/ace_harness/agents.py\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n"
                "diff --git a/ReAct/noharness.py b/ReAct/noharness.py\n--- a/y\n+++ b/y\n@@ -1 +1 @@\n-c\n+d\n"
                "diff --git a/ace_harness/llm_client.py b/ace_harness/llm_client.py\n--- a/z\n+++ b/z\n@@ -1 +1 @@\n"
                "-e\n+f\n")
    for sysdir in os.listdir(os.path.join(camp, "run2", "mag7")):
        cell = C.Cell(camp, "run2", "mag7", sysdir)
        if cell.kind == "ace":
            with open(cell.files["manifest"]) as f:
                m = json.load(f)
            m["git_dirty"] = True
            with open(cell.files["manifest"], "w") as f:
                json.dump(m, f)
    # an unreadable cell (two results files, no default one) is named, not fatal
    deb = os.path.join(camp, "run2", "mag7", "debater")
    default = [p for p in os.listdir(deb) if p.endswith("_results.json")][0]
    shutil.copy(os.path.join(deb, default), os.path.join(deb, "monthly_intra_a_results.json"))
    os.rename(os.path.join(deb, default), os.path.join(deb, "monthly_intra_b_results.json"))
    problems = []
    cells = R.list_cells_safe(camp, problems)
    assert len(cells) == 9 and len(problems) == 1 and problems[0].startswith("run2/mag7/debater: skipped"), problems
    out2 = os.path.join(tmp, "out_integrity2")
    data = run_mod("integrity", camp, out2)
    assert any("run2/mag7/debater: skipped" in p for p in data["results"]["per_run"]["run2"]["manifests"]["problems"])
    oc = data["gate"]["outcome"]
    assert oc["run1"]["verdict"] == "exclude", oc
    assert oc["run1"]["run_code_touched"] == ["ReAct/noharness.py", "ace_harness/agents.py"], oc
    p = data["results"]["per_run"]["run1"]["patches"]["999"]
    assert p["other_code_touched"] == ["ace_harness/llm_client.py"]
    assert oc["run2"]["verdict"] == "unverifiable"
    dec = data["gate"]["decision"]
    assert dec.startswith("Exclude run1 from all 2024 inference") and "cannot be applied to run2" in dec, dec
    for path, kind in (("ace_harness/agents.py", "run_code"), ("ace_harness/engine_monthly.py", "run_code"),
                       ("ReAct/plot.py", "run_code"), ("ace/agents.py", "other_code"),
                       ("ace_harness/tests/test_core.py", "other_code"), ("ace_harness/llm_client.py", "other_code"),
                       ("run_run1_refresh.sh", "other"), ("ReAct/data/x.json", "other")):
        assert I.classify_file(path) == kind, (path, I.classify_file(path))
    print("[0.1] run1 patch touches no run code (keep, flagged); planted run-code patch excluded; dirty run "
          "without a patch unverifiable")


# ---------------------------------------------------------------------------
# 0.2 fallbacks
# ---------------------------------------------------------------------------

def test_fallbacks(fx, meta, tmp, planted):
    out = os.path.join(tmp, "out_fallbacks")
    data = run_mod("fallback_audit", fx, out)
    check_schema(out, "0.2_fallbacks", fx)
    fb = meta["fallback_dates"]
    rows = {f"{r['run']}/{r['universe']}/{r['sysdir']}": r for r in data["results"]["react_cells"]}
    assert set(rows) == set(fb)
    for key, dates in fb.items():
        got = rows[key]["hew_dates"] if key.endswith("/harness") else rows[key]["ew_dates"]
        assert sorted(got) == sorted(dates), (key, got, dates)
        assert rows[key].get("price_source") in (None, "yesharnessgpt")
    assert all(r["n_ew"] == 0 for k, r in rows.items() if k.endswith("/harness"))  # H(EW) is not 100/N
    n = {s: sum(len(v) for k, v in fb.items() if k.endswith("/" + s)) for s in ("react", "harness")}
    months = sum(r["n_months"] for k, r in rows.items() if k.endswith("/react"))
    oc = data["gate"]["outcome"]
    assert oc["react_ew_months"] == n["react"] and oc["react_months"] == months
    assert oc["harness_hew_months"] == n["harness"] and math.isclose(oc["harness_hew_share"], n["harness"] / months)
    assert oc["react_ew_share"] < 0.9 and "keep the REACT label" in data["gate"]["decision"]
    assert "HARNESS stays the comparison row" in data["gate"]["decision"]
    ace = data["results"]["ace_by_system"]
    assert set(ace) == {"memory", "debater", "dual", "adap", "remo", "autogov", "debater_stop"}
    assert all(v["parse_fail"] == 0 and v["ew_proposals"] == 0 for v in ace.values())
    assert ace["debater"]["roles"]["debater"]["calls"] == ace["debater"]["reviews"]

    def pooled(share_r, share_h):
        return {"react": {"ew": {"count": 1, "months": 10, "share": share_r}},
                "harness": {"hew": {"count": 1, "months": 10, "share": share_h}}}
    assert "relabel" in FA.decide(pooled(0.90, 0.2))[1] and "keep the REACT label" in FA.decide(pooled(0.899, 0.2))[1]
    assert "HARNESS stays" in FA.decide(pooled(0.5, 0.20))[1]
    assert "partly H(EW)" in FA.decide(pooled(0.5, 0.2001))[1]
    assert FA.equity_ew({"A": 20.0, "B": 20.005, "CASH": 0.0}, ["A", "B"])[0]
    assert not FA.equity_ew({"A": 20.0, "B": 20.02, "CASH": 0.0}, ["A", "B"])[0]
    assert not FA.equity_ew({"A": 20.0, "B": 20.0, "CASH": 0.02}, ["A", "B"])[0]

    # planted in the copy: a 100/N Solver proposal and a critic parse failure in run3/balanced15/dual
    out2 = os.path.join(tmp, "out_fallbacks_planted")
    data = run_mod("fallback_audit", planted, out2)
    rows = [r for r in data["results"]["ace_cells"] if (r["run"], r["universe"], r["sysdir"]) ==
            ("run3", "balanced15", "dual")]
    assert rows[0]["n_ew_proposals"] == 1 and rows[0]["n_parse_fail"] == 1, rows[0]
    assert rows[0]["solver_ew_decisions"] == [PLANT["ew_date"]] and rows[0]["parse_fail_dates"] == [PLANT["pf_date"]]
    print(f"[0.2] REACT EW months, HARNESS H(EW) months and QWEN EW months equal the fixture's ground truth "
          f"({n['react']}/{months}, {n['harness']}/{months}); planted Solver 100/N and parse failure found")


# ---------------------------------------------------------------------------
# 0.3 determinism
# ---------------------------------------------------------------------------

def _rec(date, rounds, pv=1e6, pre=None, executed=None, by_role=None, **extra):
    pre = pre or {"ASSET_A": 50.0, "ASSET_B": 50.0, "CASH": 0.0}
    rds = []
    for i, (alloc, reviewed) in enumerate(rounds):
        rd = {"round": i + 1, "allocations": alloc, "reviewed": reviewed}
        if reviewed:
            rd.update(verdict="revise", direction="decrease_risk", should_refine=True, should_store=True,
                      parse_ok=True, n_lessons=1, feedback=f"fb{i}")
        rds.append(rd)
    rec = {"date": date, "portfolio_value": pv, "pre_weights": pre, "rounds": rds,
           "executed": executed or (rounds[-1][0] if rounds else None),
           "tokens": {"by_role": by_role or {"solver": {"calls": 2, "prompt": 10, "completion": 5},
                                             "debater": {"calls": 1, "prompt": 8, "completion": 3}}}}
    rec.update(extra)
    return rec


def test_divergence_units():
    p1, p2, p3 = ({"ASSET_A": 60.0, "ASSET_B": 40.0, "CASH": 0.0}, {"ASSET_A": 55.0, "ASSET_B": 45.0, "CASH": 0.0},
                  {"ASSET_A": 52.0, "ASSET_B": 48.0, "CASH": 0.0})
    spec = D.PAIR_SPECS[0]  # debater vs debater_stop
    a = [_rec("2024-02-01", [(p1, True), (p2, True), (p3, True)]), _rec("2024-03-01", [(p1, True), (p2, True)])]
    same = D.compare_pair(spec, {"decisions": a}, {"decisions": json.loads(json.dumps(a))})
    assert all(v is None for v in same["levels"].values()) and same["history_differs_from"] is None

    # identical history: month 1, round 1 differs from identical inputs
    b = json.loads(json.dumps(a))
    b[0]["rounds"][0]["allocations"] = {"ASSET_A": 61.0, "ASSET_B": 39.0, "CASH": 0.0}
    res = D.compare_pair(spec, {"decisions": a}, {"decisions": b})
    lv = res["levels"]["round1"]
    assert lv["class"] == "identical_history" and lv["date"] == "2024-02-01" and lv["history_same"], lv
    assert res["levels"]["any"]["class"] == "identical_history" and res["levels"]["rounds"]["element"] == "proposal r1"

    # history-dependent: month 1 differs only by design (no terminal review), month 2 round 1 differs
    b = json.loads(json.dumps(a))
    b[0]["rounds"][2] = {"round": 3, "allocations": p3, "reviewed": False}
    b[1]["rounds"][0]["allocations"] = {"ASSET_A": 59.0, "ASSET_B": 41.0, "CASH": 0.0}
    res = D.compare_pair(spec, {"decisions": a}, {"decisions": b})
    assert res["by_design"][0]["date"] == "2024-02-01" and res["levels"]["executed"] is None
    lv = res["levels"]["round1"]
    assert lv["class"] == "history_dependent" and lv["date"] == "2024-03-01" and not lv["history_same"], lv

    # explained: the state shown differs (portfolio value off by more than a cent)
    b = json.loads(json.dumps(a))
    b[0]["executed"] = p2
    b[1]["portfolio_value"] = 1e6 + 5.0
    b[1]["rounds"][0]["allocations"] = p2
    res = D.compare_pair(spec, {"decisions": a}, {"decisions": b})
    assert res["levels"]["executed"]["class"] == "identical_history"  # month 1: executed differs from identical inputs
    assert res["levels"]["round1"]["class"] == "explained" and not res["levels"]["round1"]["inputs"]["state_shown"]
    # a value that rounds to the same cent is the same input
    b = json.loads(json.dumps(a))
    b[1]["portfolio_value"] = 1e6 + 0.001
    b[1]["rounds"][0]["allocations"] = p2
    lv = D.compare_pair(spec, {"decisions": a}, {"decisions": b})["levels"]["round1"]
    assert lv["inputs"]["state_shown"] and not lv["state_exactly_equal"] and lv["class"] == "identical_history"

    # executed differing only through a stop rule is by design
    b = json.loads(json.dumps(a))
    b[0]["rounds"] = b[0]["rounds"][:2]
    b[0]["executed"] = p2
    res = D.compare_pair(spec, {"decisions": a}, {"decisions": b})
    assert res["levels"]["executed"]["class"] == "by_design" and res["levels"]["any"] is None

    # remo vs autogov: memory not logged after histories differ -> undetermined; logged and equal -> history_dependent
    spec_m = D.PAIR_SPECS[1]
    mem_roles = {"solver": {"calls": 2, "prompt": 10, "completion": 5}, "debater": {"calls": 1, "prompt": 8,
                                                                                   "completion": 3},
                 "reflector": {"calls": 1, "prompt": 20, "completion": 9}}
    a = [_rec("2024-02-01", [(p1, True), (p2, True)], by_role=mem_roles, memory_size=2, governance={"mode": "open"}),
         _rec("2024-03-01", [(p1, True), (p2, True)], by_role=mem_roles, memory_size=3, governance={"mode": "open"})]
    b = json.loads(json.dumps(a))
    b[0]["rounds"] = b[0]["rounds"][:1]  # g_ref stop: fewer rounds, same executed
    b[0]["executed"] = a[0]["executed"]
    b[1]["rounds"][0]["allocations"] = p3
    res = D.compare_pair(spec_m, {"decisions": a}, {"decisions": b})
    assert res["levels"]["round1"]["class"] == "undetermined", res["levels"]["round1"]
    for recs in (a, b):
        for r in recs:
            r["playbook_snapshot"] = "## S\n[s-00001] helpful=0 harmful=0 :: rule"
    res = D.compare_pair(spec_m, {"decisions": a}, {"decisions": b})
    assert res["levels"]["round1"]["class"] == "history_dependent", res["levels"]["round1"]
    b[1]["playbook_snapshot"] = "other"
    assert D.compare_pair(spec_m, {"decisions": a}, {"decisions": b})["levels"]["round1"]["class"] == "explained"

    # adap vs debater_stop: only months before the first n_visible > 0; adap's Reflector calls are history
    spec_a = D.PAIR_SPECS[2]
    a = [_rec("2024-02-01", [(p1, True)], governance={"n_visible": 0}, playbook_snapshot=None),
         _rec("2024-03-01", [(p1, True)], by_role=mem_roles, governance={"n_visible": 0}, playbook_snapshot=None),
         _rec("2024-04-01", [(p2, True)], by_role=mem_roles, governance={"n_visible": 2}, playbook_snapshot="x")]
    b = [_rec("2024-02-01", [(p1, True)]), _rec("2024-03-01", [(p3, True)]), _rec("2024-04-01", [(p3, True)])]
    res = D.compare_pair(spec_a, {"decisions": a}, {"decisions": b})
    assert res["n_months"] == 2 and res["first_visible"] == "2024-04-01"
    assert res["levels"]["round1"]["class"] == "history_dependent" and res["levels"]["round1"]["date"] == "2024-03-01"

    # request logs
    def reqs(pairs):
        return [{"i": i, "role": "solver", "req_sha": q, "resp_sha": s} for i, (q, s) in enumerate(pairs)]
    base = [("q1", "s1"), ("q2", "s2"), ("q3", "s3")]
    assert D.compare_requests(reqs(base), reqs(base))["class"] == "identical"
    r = D.compare_requests(reqs(base), reqs([("q1", "s1"), ("q2", "sX"), ("q3", "s3")]))
    assert r["class"] == "identical_history" and r["first_reply_diff_same_history"] == 1
    r = D.compare_requests(reqs(base), reqs([("q1", "s1"), ("qZ", "s2"), ("q3", "s3")]))
    assert r["class"] == "explained" and r["first_request_diff"] == 1 and r["matched_after"] == 1
    r = D.compare_requests(reqs(base), reqs([("q1", "s1"), ("qZ", "s2"), ("q3", "sY")]))
    assert r["class"] == "history_dependent" and r["mismatched_after"] == 1
    assert D.compare_requests(reqs(base), reqs(base[:2]))["class"] == "explained"
    print("[0.3] classification units: identical history, history-dependent, explained, by design, undetermined, "
          "the ADAP window, request logs")


def test_divergence(fx, tmp, planted, s1_campaign, s1_dir):
    out = os.path.join(tmp, "out_divergence")
    data = run_mod("divergence", fx, out)
    check_schema(out, "0.3_determinism", fx)
    comps = data["results"]["comparisons"]
    pairs = {c["pair"] for c in comps}
    assert pairs == {"debater-debater_stop", "remo-autogov", "adap-debater_stop"}, pairs
    assert len(comps) == 18 and all(c["n_months"] > 0 for c in comps)
    classes = {c["gate_class"] for c in comps}
    assert not classes & {"identical_history", "history_dependent"}, classes  # the stub LLM is deterministic
    assert data["gate"]["decision"].startswith("No pair shows an identical-history divergence")
    for c in comps:
        assert set(c["levels"]) == set(D.LEVELS) and c["cells"]["a"]["job"] and c["cells"]["b"]["host"]
        if c["pair"] == "adap-debater_stop":
            assert c["levels"]["any"] is None  # identical prompts before memory is shown

    # planted: run2/mag7 debater_stop's first round-1 proposal changed, inputs and history identical
    out2 = os.path.join(tmp, "out_divergence_planted")
    data = run_mod("divergence", planted, out2)
    hit = [c for c in data["results"]["comparisons"] if (c["run"], c["universe"], c["pair"]) ==
           ("run2", "mag7", "debater-debater_stop")][0]
    lv = hit["levels"]["round1"]
    assert hit["gate_class"] == "identical_history" and lv["date"] == PLANT["div_date"] and lv["history_same"], hit
    assert all(lv["inputs"].values()) and lv["detail"]["l1_pp"] > 0
    assert "run2/mag7/debater-debater_stop" in data["gate"]["outcome"]["identical_history"]
    assert "duplicate BASE cell" in data["gate"]["decision"], data["gate"]["decision"]

    # Stage 1: request-log pair (memlog vs memory) and pilots
    out3 = os.path.join(tmp, "out_divergence_s1")
    data = run_mod("divergence", s1_campaign, out3, "--stage1", s1_dir)
    rr = [c for c in data["results"]["comparisons"] if c["pair"] == "memlog-memory"]
    assert len(rr) == 2 and all(c["gate_class"] == "none" for c in rr), [c["gate_class"] for c in rr]
    assert all(c["cells"]["a"]["request_log"] and not c["cells"]["b"]["request_log"] for c in rr)
    pil = {p["pilot"]: p for p in data["results"]["stage1"]["pilots"]}
    assert pil["pilot_ok"]["bit_identical"] is True and pil["pilot_bad"]["bit_identical"] is False
    bad = pil["pilot_bad"]["comparisons"][0]
    assert bad["requests"]["class"] == "identical_history" and bad["requests"]["first_reply_diff_same_history"] == 2
    assert bad["executed_identical"] and bad["nav_identical"]
    assert "not bit-identical" in data["gate"]["outcome"]["stage1_pilot"]
    print("[0.3] fixture pairs explained or identical; planted round-1 change detected as identical-history "
          "(duplicate BASE branch); Stage 1 pilots pass and fail as planted")


# ---------------------------------------------------------------------------
# 0.7 same-state noise
# ---------------------------------------------------------------------------

def test_same_state(fx, tmp, planted):
    out = os.path.join(tmp, "out_same_state")
    data = run_mod("same_state_noise", fx, out)
    check_schema(out, "0.7_same_state_noise", fx)
    res = data["results"]
    n_expected = 0
    for cell in C.list_cells(fx, sysdirs=SS.SYSDIRS):
        for d in C.read_jsonl(cell.files["decisions"]):
            n_expected += sum(1 for r in d["rounds"] if r.get("allocations")) >= 2
    assert res["n_states"] == n_expected and res["n_d12"] == n_expected
    d12 = [s["r"]["1"] - s["r"]["2"] for s in res["states"]]
    assert math.isclose(res["sigma_shadow"], float(np.std(d12, ddof=1)), rel_tol=1e-12)
    assert data["gate"]["outcome"]["sigma_shadow_pp"] == res["sigma_shadow"]
    assert res["harness_replay_max_l1_pp"] < 1e-6 and res["harnessed_logged_share"] == 1.0
    # HARNESS+DEBATER executes its last round: that round's return must equal the cell's realised NAV change
    checked = 0
    for cell in C.list_cells(fx, sysdirs=("debater",)):
        decs = C.read_jsonl(cell.files["decisions"])
        with open(cell.files["results"]) as f:
            nav_end = json.load(f)[-1]["portfolio_value"]
        by_date = {s["date"]: s for s in res["states"] if (s["run"], s["universe"], s["sysdir"]) == cell.key}
        for i, d in enumerate(decs):
            if d["date"] not in by_date or d["executed"] != d["rounds"][-1]["harnessed"]:
                continue
            v1 = decs[i + 1]["portfolio_value"] if i + 1 < len(decs) else nav_end
            realised = 100.0 * (v1 / d["portfolio_value"] - 1.0)
            last = by_date[d["date"]]["r"][str(len(d["rounds"]))]
            assert abs(last - realised) < (2e-6 if i + 1 < len(decs) else 2e-5), (cell, d["date"], last, realised)
            checked += 1
    assert checked >= 50, checked
    # replay path: the planted copy has no 'harnessed' in run1/balanced15/remo; returns must not change
    notes = []
    rows_a, _ = SS.cell_states(C.Cell(fx, "run1", "balanced15", "remo", tickers=meta_order(fx, "run1", "balanced15")),
                               notes)
    rows_b, err = SS.cell_states(C.Cell(planted, "run1", "balanced15", "remo",
                                        tickers=meta_order(planted, "run1", "balanced15")), notes)
    assert err == 0.0 and rows_a and all(not r["harnessed_logged"] for r in rows_b)
    for x, y in zip(rows_a, rows_b):
        assert x["date"] == y["date"] and all(abs(x["r"][k] - y["r"][k]) < 1e-9 for k in x["r"])
    assert "keep the 3 planned" in SS.decide({"sigma_shadow": 1.4, "n_d12": 10})[1]
    assert "add 2 staggered streams" in SS.decide({"sigma_shadow": 1.4001, "n_d12": 10})[1]
    assert SS.decide({"sigma_shadow": None, "n_d12": 1})[1].startswith("not applicable")
    print(f"[0.7] {res['n_states']} states, sigma_shadow {res['sigma_shadow']:.3f} pp/month; last-round returns "
          f"equal the realised NAV change in {checked} states; replay without logged harnessed is identical")


def meta_order(campaign, run, uni):
    return C.read_asset_order(os.path.join(campaign, run))[uni]


# ---------------------------------------------------------------------------
# 0.8 protocol and cost
# ---------------------------------------------------------------------------

def test_protocol_cost(fx, meta, tmp, planted):
    out = os.path.join(tmp, "out_protocol")
    data = run_mod("protocol_cost", fx, out)
    check_schema(out, "0.8_protocol_cost", fx)
    lag = data["results"]["lag"]["universes"]
    assert set(lag) == set(meta["universes"])
    cache = os.path.join(fx, "price_cache")
    for uni, row in lag.items():
        assert abs(row["EW_lag_effect_pp"]) < 1e-9
        tickers = meta["asset_order"]["run1"][uni]
        frames = C.load_frames(cache, tickers, "ace", meta["start"], meta["end"])
        for lagv in (0, 1):
            u = C.make_universe(tickers, frames, info_lag=lagv)
            ew = C.equal_weight(u.anon_universe)
            for name, fn in (("HEW", lambda d, s, log, rb: (ace_apply(u, ew, d), {})),
                             ("EW", lambda d, s, log, rb: (dict(ew), {}))):
                with contextlib.redirect_stdout(io.StringIO()):
                    res = run_backtest(u, fn, meta["start"], meta["end"], 1_000_000.0,
                                       os.path.join(tmp, f"engine_{uni}_{lagv}_{name}.json"))
                engine_tr = 100.0 * (res[-1]["portfolio_value"] / 1_000_000.0 - 1.0)
                assert abs(engine_tr - row[f"{name}_lag{lagv}"]["total_return_pct"]) < 1e-5, (uni, lagv, name)
        assert row["HEW_lag0"]["total_return_pct"] != row["HEW_lag1"]["total_return_pct"]
    assert data["gate"]["decision"].startswith("Lag effect") and "job plan not set" in data["gate"]["decision"]

    # throughput: give the planted copy's run1 ace manifests known durations, and an sacct file
    cells = [c for c in C.list_cells(planted, runs=["run1"]) if c.kind == "ace"]
    for i, cell in enumerate(cells):
        with open(cell.files["manifest"]) as f:
            m = json.load(f)
        m["started_utc"], m["finished_utc"] = "2026-10-01T00:00:00Z", f"2026-10-01T{1 + i % 5:02d}:30:00Z"
        with open(cell.files["manifest"], "w") as f:
            json.dump(m, f)
    sacct = os.path.join(tmp, "sacct.txt")
    with open(sacct, "w") as f:
        f.write("JobID           Elapsed               Start                 End \n"
                "------------ ---------- ------------------- ------------------- \n"
                "1700001        10:00:00 2026-10-01T00:00:00 2026-10-01T10:00:00 \n"
                "1700001.bat+   10:00:00 2026-10-01T00:00:00 2026-10-01T10:00:00 \n"
                "1700002      1-02:30:00 2026-10-02T00:00:00 2026-10-03T02:30:00 \n")
    assert PC.parse_sacct(sacct) == {"1700001": {"elapsed_hours": 10.0, "start": "2026-10-01T00:00:00",
                                                 "end": "2026-10-01T10:00:00"},
                                     "1700002": {"elapsed_hours": 26.5, "start": "2026-10-02T00:00:00",
                                                 "end": "2026-10-03T02:30:00"}}
    p2 = os.path.join(tmp, "sacct2.txt")
    with open(p2, "w") as f:
        f.write("JobID|Elapsed|Start|End\n1700003|05:15:00|a|b\n1700003.extern|05:15:00|a|b\n")
    assert PC.parse_sacct(p2) == {"1700003": {"elapsed_hours": 5.25, "start": "a", "end": "b"}}
    thr = PC.throughput(planted, sacct)
    rows = [r for r in thr["cells"] if r["run"] == "run1"]
    assert all(r["hours"] for r in rows) and not any(r["hours"] for r in thr["cells"] if r["run"] != "run1")
    for s, v in thr["by_system"].items():
        rs = [r for r in rows if r["sysdir"] == s]
        assert math.isclose(v["tokens_per_hour"], sum(r["total"] for r in rs) / sum(r["hours"] for r in rs))
    job = thr["by_job"]["1700001"]
    assert job["gpus"] == 1 and math.isclose(job["tokens_per_gpu_hour"], job["total"] / 10.0)
    j2 = thr["by_job"]["1700002"]
    assert math.isclose(j2["gpu_hours"], 26.5) and not j2["cell_hours"]
    # sacct GPU-hours take precedence over manifest times
    assert math.isclose(thr["plan_rate"], (job["total"] + j2["total"]) / (10.0 + 26.5))
    for block, tokens in PC.BUDGET_TOKENS.items():
        assert thr["plan"][block]["jobs_24h"] == math.ceil(tokens / thr["plan_rate"] / 24.0)
    out2 = os.path.join(tmp, "out_protocol_planted")
    data = run_mod("protocol_cost", planted, out2, "--sacct", sacct)
    assert "job plan at" in data["gate"]["decision"] and data["gate"]["outcome"]["jobs_24h"]
    print("[0.8] EW and H(EW) equal engine_monthly at lag 0 and 1; EW lag effect 0; throughput, sacct (plain and "
          "parsable2) and job plan arithmetic")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def test_driver(fx, tmp, s1_dir):
    assert subprocess.run(["bash", "-n", DRIVER]).returncode == 0
    out = os.path.join(tmp, "step0_out")
    cwd = os.path.join(tmp, "elsewhere")
    os.makedirs(cwd)
    env = dict(os.environ, PYTHON=sys.executable)
    env.pop("SACCT", None)
    t0 = time.time()
    proc = subprocess.run(["bash", DRIVER, fx, out, s1_dir], cwd=cwd, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    last = proc.stdout.strip().splitlines()[-1]
    assert last == os.path.join(out, "REPORT.md"), last
    with open(last) as f:
        rep = f.read()
    produced = [os.path.splitext(n)[0] for n in os.listdir(out) if n.endswith(".json")]
    for cid in MY_MODULES.values():
        assert cid in produced, (cid, produced)
        assert not os.path.exists(os.path.join(out, "errors", [m for m, c in MY_MODULES.items() if c == cid][0]
                                               + ".log"))
    for cid in produced:
        assert f"| {cid} |" in rep and f"## {cid}" in rep, cid
    for log in os.listdir(os.path.join(out, "errors")):
        assert f"`{log[:-4]}`" in rep, log  # another engineer's failing module is listed, not hidden
    assert "Stage 1 pilots" in rep and "## Checks that failed to run" in rep
    order = [rep.index(f"| {cid} |") for cid in sorted(produced, key=R._order_key)]
    assert order == sorted(order)
    print(f"[driver] run_step0.sh from another directory: {len(produced)} checks in REPORT.md "
          f"({time.time() - t0:.0f}s)")

    # a failing module does not stop the others and is listed in the report
    wrap = os.path.join(tmp, "pywrap.sh")
    with open(wrap, "w") as f:
        f.write(f"""#!/usr/bin/env bash
for a in "$@"; do [[ "$a" == --help ]] && exec "{sys.executable}" "$@"; done
for a in "$@"; do
  case "$a" in
    research.step0.same_state_noise) echo "planted failure" >&2; exit 3 ;;
    research.step0.ladder|research.step0.memory_mechanism|research.step0.lesson_backtest|\\
research.step0.regime_evidence|research.step0.power) exit 0 ;;
  esac
done
exec "{sys.executable}" "$@"
""")
    os.chmod(wrap, 0o755)
    out2 = os.path.join(tmp, "step0_fail")
    proc = subprocess.run(["bash", DRIVER, fx, out2], cwd=cwd, env=dict(env, PYTHON=wrap), capture_output=True,
                          text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "[FAIL] same_state_noise" in proc.stdout
    with open(os.path.join(out2, "errors", "same_state_noise.log")) as f:
        assert "planted failure" in f.read()
    assert os.path.exists(os.path.join(out2, "0.8_protocol_cost.json"))  # ran after the failure
    with open(os.path.join(out2, "REPORT.md")) as f:
        rep = f.read()
    assert "`same_state_noise` (0.7_same_state_noise)" in rep and "planted failure" in rep
    if not R.gates_info()["matches_commit"]:
        proc = subprocess.run(["bash", DRIVER, fx, os.path.join(tmp, "strict")], cwd=cwd,
                              env=dict(env, STRICT_GATES="1"), capture_output=True, text=True)
        assert proc.returncode != 0 and "STRICT_GATES=1: stopping" in proc.stderr
    print("[driver] a failing module is logged and listed while the others run; STRICT_GATES refuses an "
          "uncommitted gates.md")


# ---------------------------------------------------------------------------
# Fixtures for the planted tests
# ---------------------------------------------------------------------------

PLANT = {}


def make_planted(fx, tmp):
    """A copy of the fixture with planted features (see each test)."""
    planted = os.path.join(tmp, "planted")
    shutil.copytree(fx, planted)
    # 0.2: run3/balanced15/dual: a 100/N round-1 proposal in month 1, a critic parse failure in month 2
    path = _decisions_path(planted, "run3", "balanced15", "dual")
    recs = C.read_jsonl(path)
    assets = [k for k in recs[0]["executed"] if k != "CASH"]
    recs[0]["rounds"][0]["allocations"] = {a: round(100.0 / len(assets), 6) for a in assets} | {"CASH": 0.0}
    reviewed = [r for r in recs[1]["rounds"] if r.get("reviewed")]
    reviewed[-1]["parse_ok"] = False
    PLANT.update(ew_date=recs[0]["date"], pf_date=recs[1]["date"])
    _write_jsonl(path, recs)
    # 0.3: run2/mag7/debater_stop: month 1 round-1 proposal changed (identical inputs and history)
    path = _decisions_path(planted, "run2", "mag7", "debater_stop")
    recs = C.read_jsonl(path)
    alloc = dict(recs[0]["rounds"][0]["allocations"])
    k = [x for x in alloc if x != "CASH"][0]
    alloc[k] += 1.0
    recs[0]["rounds"][0]["allocations"] = alloc
    PLANT["div_date"] = recs[0]["date"]
    _write_jsonl(path, recs)
    # 0.7: run1/balanced15/remo: no logged 'harnessed' (older logs), so the module replays the harness
    path = _decisions_path(planted, "run1", "balanced15", "remo")
    recs = C.read_jsonl(path)
    for r in recs:
        for rd in r["rounds"]:
            rd.pop("harnessed", None)
    _write_jsonl(path, recs)
    return planted


def make_stage1(tmp):
    """A one-run campaign with memory and memlog cells (memlog has a request
    log), and Stage 1 pilot dirs: pilot_ok (two identical copies of a memlog
    cell) and pilot_bad (one reply hash changed)."""
    camp = os.path.join(tmp, "s1_campaign")
    with contextlib.redirect_stdout(io.StringIO()):
        F.build_fixture(camp, runs=("run1",), systems=("memory", "memlog"))
    cell = os.path.join(camp, "run1", "mag7", "memlog")
    s1 = os.path.join(tmp, "stage1")
    for pilot in ("pilot_ok", "pilot_bad"):
        for side in ("a", "b"):
            shutil.copytree(cell, os.path.join(s1, "determinism", pilot, side))
    req = [p for p in os.listdir(os.path.join(s1, "determinism", "pilot_bad", "b")) if p.endswith("_requests.jsonl")]
    assert req, "memlog cell has no request log"
    path = os.path.join(s1, "determinism", "pilot_bad", "b", req[0])
    recs = C.read_jsonl(path)
    recs[2]["resp_sha"] = "0" * 64
    _write_jsonl(path, recs)
    return camp, s1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", help="use an existing fixture campaign instead of building one")
    args = parser.parse_args()
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        test_gates_and_report_helpers(tmp)
        test_divergence_units()
        fx = os.path.abspath(args.fixture) if args.fixture else os.path.join(tmp, "campaign")
        if not args.fixture:
            with contextlib.redirect_stdout(io.StringIO()):
                meta = F.build_fixture(fx)
            print(f"[fixture] built {len(C.list_cells(fx))} cells in {meta['seconds']}s")
        with open(os.path.join(fx, "FIXTURE.json")) as f:
            meta = json.load(f)
        planted = make_planted(fx, tmp)
        s1_campaign, s1_dir = make_stage1(tmp)
        test_integrity(fx, meta, tmp)
        test_fallbacks(fx, meta, tmp, planted)
        test_divergence(fx, tmp, planted, s1_campaign, s1_dir)
        test_same_state(fx, tmp, planted)
        test_protocol_cost(fx, meta, tmp, planted)
        test_driver(fx, tmp, s1_dir)
    print(f"ALL research.step0 (step0-a) TESTS PASSED ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
