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
    assert "A3 vs A4" in rules["stage1_pilot"] and "BASE cell twice" not in rules["stage1_pilot"]
    assert R.gate_rule("0.6_regimes_lag1") == R.gate_rule("0.6_regimes")
    assert R.gate_rule("0.6_regimes_excl_run1") == R.gate_rule("0.6_regimes")
    assert R.gate_rule("no_such_check") == R.MISSING_RULE
    info = R.gates_info()
    assert len(info["sha256"]) == 64 and info["path"] == "research/step0/gates.md"
    assert R.rule_quoted(R.gate_rule("0.7_same_state_noise"), "0.7_same_state_noise")
    assert R.rule_quoted({"a": rules["0.5_memory"].split("\n")[0]}, "0.5_memory")
    assert not R.rule_quoted("If sigma is large, add streams.", "0.7_same_state_noise")
    assert R._demote("# a\n## b\ntext") == "## a\n### b\ntext" and R._demote("## a\nx") == "## a\nx"
    assert R._demote("## 0.4_ladder: t\nx\n## sub\n### deeper") == "## 0.4_ladder: t\nx\n### sub\n### deeper"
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
    fake[0][1]["gate"]["outcome"]["run1"]["verdict"] = "unverifiable"
    assert R.primary_regime_variant(fake) == R.UNDETERMINED_PRIMARY
    assert R.decision_parts({"a": "n=3: do y."}) == {"a": "do y"} and R.decision_parts("keep it.") == {"": "keep it"}
    # a report over two checks and two failed modules, one of which left a JSON behind
    out = os.path.join(tmp, "report_unit")
    R.write_check(out, "0.7_same_state_noise", "t", {"x": 1.0}, "keep", {"campaign": "/c"}, ["body"])
    R.write_check(out, "0.1_integrity", "i", {"run1": {"verdict": "unverifiable"}}, "read by hand", {"campaign": "/c"},
                  ["body"])
    R.write_check(out, "0.6_regimes", "r", {}, "Placebo: x: y.", {"campaign": "/c"}, ["body"])
    os.makedirs(os.path.join(out, "errors"))
    for name in ("power", "same_state_noise"):
        with open(os.path.join(out, "errors", name + ".log"), "w") as f:
            f.write("Traceback\nValueError: boom\n")
    path = R.build_report(out)
    with open(path) as f:
        rep = f.read()
    assert "Campaign: `/c`" in rep and "| 0.7_same_state_noise |" in rep and "## 0.7_same_state_noise: t" in rep
    assert "`power` (power)" in rep and "ValueError: boom" in rep
    row = [ln for ln in rep.splitlines() if ln.startswith("| 0.7_same_state_noise |")][0]
    assert "FAILED in this run (see errors/same_state_noise.log)" in row, row
    assert "FAILED" not in [ln for ln in rep.splitlines() if ln.startswith("| 0.1_integrity |")][0]
    assert "Primary 0.6 variant (gates.md 0.6, from 0.1's verdict on run1): undetermined: 0.1 could not" in rep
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
    assert "run1's patches also touch, to read by hand: run_run1_refresh.sh" in data["gate"]["decision"]
    assert pr_jobs(data, "run1") == {"1700001": {"cells": 14, "dirty": 14}}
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

    # planted: a run-code patch (exclude), a dirty run with no patch (unverifiable), a dirty job without a
    # patch next to another job's harmless patch (unverifiable), and a rename of a run-code file (exclude)
    camp = os.path.join(tmp, "integ_campaign")
    unis = set(meta["universes"])
    shutil.copytree(os.path.join(fx, "run1"), os.path.join(camp, "run1"), ignore=lambda d, names: unis & set(names))
    shutil.copytree(os.path.join(fx, "run2"), os.path.join(camp, "run2"),
                    ignore=lambda d, names: (unis - {"mag7"}) & set(names))
    shutil.copytree(os.path.join(fx, "run1"), os.path.join(camp, "run3"),
                    ignore=lambda d, names: (unis - {"mag7"}) & set(names))
    shutil.copytree(os.path.join(fx, "run3"), os.path.join(camp, "run4"), ignore=lambda d, names: unis & set(names))
    man = C.Cell(camp, "run3", "mag7", "debater").files["manifest"]
    with open(man) as f:
        m = json.load(f)
    m["env"]["SLURM_JOB_ID"] = "1600000"  # an earlier job of the refresh run; git_dirty stays true
    with open(man, "w") as f:
        json.dump(m, f)
    with open(os.path.join(camp, "run4", "git_diff_1700004.patch"), "w") as f:
        f.write("diff --git a/ace_harness/memory.py b/ace_harness/memory_v1.py\nsimilarity index 95%\n"
                "rename from ace_harness/memory.py\nrename to ace_harness/memory_v1.py\n"
                "--- a/ace_harness/memory.py\n+++ b/ace_harness/memory_v1.py\n@@ -1,2 +1,2 @@\n--- old dashes\n"
                "+++ new dashes\n"
                'diff --git "a/ReAct/my file.py" "b/ReAct/my file.py"\nnew file mode 100644\n--- /dev/null\n'
                '+++ "b/ReAct/my file.py"\n@@ -0,0 +1 @@\n+x = 1\n'
                "diff --git a/ReAct/data/helper.py b/ReAct/data/helper.py\n--- a/ReAct/data/helper.py\n"
                "+++ b/ReAct/data/helper.py\n@@ -1 +1 @@\n-a\n+b\n")
    parsed = I.parse_patch(os.path.join(camp, "run4", "git_diff_1700004.patch"))
    assert parsed["ace_harness/memory_v1.py"] == {"paths": ["ace_harness/memory.py", "ace_harness/memory_v1.py"],
                                                  "lines": ["--- old dashes", "+++ new dashes"]}, parsed
    assert parsed["ReAct/my file.py"]["lines"] == ["+x = 1"] and "ReAct/data/helper.py" in parsed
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
    assert len(cells) == 19 and len(problems) == 1 and problems[0].startswith("run2/mag7/debater: skipped"), problems
    out2 = os.path.join(tmp, "out_integrity2")
    data = run_mod("integrity", camp, out2)
    assert any("run2/mag7/debater: skipped" in p for p in data["results"]["per_run"]["run2"]["manifests"]["problems"])
    oc = data["gate"]["outcome"]
    assert oc["run1"]["verdict"] == "exclude", oc
    assert oc["run1"]["run_code_touched"] == ["ReAct/noharness.py", "ace_harness/agents.py"], oc
    p = data["results"]["per_run"]["run1"]["patches"]["999"]
    assert p["other_code_touched"] == ["ace_harness/llm_client.py"]
    assert oc["run2"]["verdict"] == "unverifiable" and oc["run2"]["dirty_jobs_without_patch"] == {"1700002": 6}
    assert oc["run3"]["verdict"] == "unverifiable", oc["run3"]
    assert oc["run3"]["dirty_jobs_without_patch"] == {"1600000": 1}, oc["run3"]
    assert pr_jobs(data, "run3") == {"1700001": {"cells": 6, "dirty": 6}, "1600000": {"cells": 1, "dirty": 1}}
    assert oc["run4"]["verdict"] == "exclude" and oc["run4"]["run_code_touched"] == [
        "ReAct/my file.py", "ace_harness/memory.py"], oc["run4"]
    files4 = data["results"]["per_run"]["run4"]["patches"]["1700004"]["files"]
    assert files4["ace_harness/memory_v1.py"]["also_named"] == ["ace_harness/memory.py"]
    assert files4["ReAct/data/helper.py"]["class"] == "other_code"
    dec = data["gate"]["decision"]
    assert dec.startswith("Exclude run1, run4 from all 2024 inference") and "cannot be applied to run2" in dec, dec
    assert "run3 (job 1600000 (1 dirty manifest(s): mag7/debater), no patch saved)" in dec, dec
    assert "run3's patches also touch, to read by hand: run_run1_refresh.sh" in dec, dec
    for path, kind in (("ace_harness/agents.py", "run_code"), ("ace_harness/engine_monthly.py", "run_code"),
                       ("ReAct/plot.py", "run_code"), ("./ReAct/noharness.py", "run_code"),
                       ("ReAct/sub/x.py", "other_code"), ("ace/agents.py", "other_code"),
                       ("ace_harness/tests/test_core.py", "other_code"), ("ace_harness/llm_client.py", "other_code"),
                       ("run_run1_refresh.sh", "other"), ("ReAct/data/x.json", "other")):
        assert I.classify_file(path) == kind, (path, I.classify_file(path))
    # a kept run whose patch also touches other code names it in the decision
    res = {"runs": ["run1"], "verdicts": {"run1": ("keep_flagged", "")},
           "per_run": {"run1": {"patches": {"1": {"files": {"ace_harness/llm_client.py": {}}, "run_code_touched": [],
                                                  "other_code_touched": ["ace_harness/llm_client.py"],
                                                  "other_touched": []}},
                                "manifests": {"by_job": {}}}}}
    assert "to read by hand: ace_harness/llm_client.py (code)" in I.decide(res)[1]
    print("[0.1] run1 patch touches no run code (keep, flagged); planted run-code patch and run-code rename "
          "excluded; dirty run without a patch, and a dirty job without its own patch, unverifiable")


def pr_jobs(data, run):
    return {j: {"cells": v["cells"], "dirty": v["dirty"]}
            for j, v in data["results"]["per_run"][run]["manifests"]["by_job"].items()}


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
    # ... but not when both cells submitted the same compared round (only the terminal review was skipped)
    b = json.loads(json.dumps(a))
    b[0]["rounds"][2] = {"round": 3, "allocations": p3, "reviewed": False}
    b[0]["executed"] = {"ASSET_A": 51.0, "ASSET_B": 49.0, "CASH": 0.0}
    res = D.compare_pair(spec, {"decisions": a}, {"decisions": b})
    lv = res["levels"]["executed"]
    assert lv["class"] == "identical_history" and lv["inputs"]["risk_params"] and res["levels"]["any"] == lv, lv
    assert res["by_design"][0]["date"] == "2024-02-01"
    # governance.submitted_round decides which round was executed (r1 fallback vs last round: by design)
    b = json.loads(json.dumps(a))
    b[0]["rounds"][2] = {"round": 3, "allocations": p3, "reviewed": False}
    b[0]["governance"] = {"submitted_round": 1}
    b[0]["executed"] = p1
    res = D.compare_pair(spec, {"decisions": a}, {"decisions": b})
    assert res["levels"]["executed"]["class"] == "by_design" and res["levels"]["any"] is None, res["levels"]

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
    # a slow-loop (Reflector) reply that differs after an identical history is identical-history: its input
    # memory is the previous month's, already compared equal
    a = [_rec("2024-02-01", [(p1, True), (p2, True)], by_role=mem_roles, memory_size=2, governance={"mode": "open"}),
         _rec("2024-03-01", [(p1, True), (p2, True)], by_role=mem_roles, memory_size=3, governance={"mode": "open"})]
    b = json.loads(json.dumps(a))
    b[1]["tokens"]["by_role"]["reflector"]["completion"] = 11
    lv = D.compare_pair(spec_m, {"decisions": a}, {"decisions": b})["levels"]["any"]
    assert lv["element"] == "slow_loop_calls" and lv["class"] == "identical_history", lv
    assert lv["inputs"]["memory_shown"] is True and lv["history_same"]
    # ... and undetermined once the histories differ (the memory going in is then unknown)
    b[0]["rounds"] = b[0]["rounds"][:1]
    b[0]["executed"] = a[0]["executed"]
    lv = D.compare_pair(spec_m, {"decisions": a}, {"decisions": b})["levels"]["any"]
    assert lv["element"] == "slow_loop_calls" and lv["class"] == "undetermined", lv

    # adap vs debater_stop: only months before the first n_visible > 0; adap's Reflector calls are history
    spec_a = D.PAIR_SPECS[2]
    a = [_rec("2024-02-01", [(p1, True)], governance={"n_visible": 0}, playbook_snapshot=None),
         _rec("2024-03-01", [(p1, True)], by_role=mem_roles, governance={"n_visible": 0}, playbook_snapshot=None),
         _rec("2024-04-01", [(p2, True)], by_role=mem_roles, governance={"n_visible": 2}, playbook_snapshot="x")]
    b = [_rec("2024-02-01", [(p1, True)]), _rec("2024-03-01", [(p3, True)]), _rec("2024-04-01", [(p3, True)])]
    res = D.compare_pair(spec_a, {"decisions": a}, {"decisions": b})
    assert res["n_months"] == 2 and res["first_visible"] == "2024-04-01" and res["window_problem"] is None
    assert res["levels"]["round1"]["class"] == "history_dependent" and res["levels"]["round1"]["date"] == "2024-03-01"
    # older ADAP logs without governance.n_visible: the window is unknown, the pair is undetermined
    for r in a:
        r["governance"] = {}
    res = D.compare_pair(spec_a, {"decisions": a}, {"decisions": b})
    assert "governance.n_visible" in res["window_problem"] and res["n_months"] == 3
    assert all(v is None for v in res["levels"].values())
    # the gate needs some determinable comparison: all undetermined -> not applicable, never the caching branch
    und = {"n_months": 3, "kind": "pair", "gate_class": "undetermined", "pair": "adap-debater_stop", "run": "run1",
           "universe": "mag7", "window_problem": "no governance.n_visible"}
    out, dec = D.decide({"comparisons": [und, dict(und, universe="balanced15")]})
    assert dec.startswith("not applicable: all 2 comparisons are undetermined") and out["determinable"] == 0, dec
    out, dec = D.decide({"comparisons": [und, dict(und, universe="balanced15", gate_class="explained")]})
    assert dec.startswith("No pair shows an identical-history divergence") and "1 comparison(s) are undetermined" in dec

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
    # vLLM log flags: the setting deep inside a long config line is kept; reading stops at the first request
    logs = tempfile.mkdtemp()
    try:
        with open(os.path.join(logs, "run1_refresh_1700001.out"), "w") as f:
            f.write("vllm serve Qwen --port 8000 --no-enable-prefix-caching\n"
                    "INFO vLLM API server version 0.6.6\n"
                    "INFO Initializing an LLM engine (v0.6.6) with config: " + "x=1, " * 300
                    + "enable_prefix_caching=False, use_async_output_proc=True\n"
                    "INFO Application startup complete.\n"
                    "INFO non-default args: {'enable_prefix_caching': True}\n")
        v = D.vllm_flags(logs, ["1700001", None])["1700001"]
        assert v["enable_prefix_caching"] == "False" and v["version"] == "0.6.6", v
        assert v["prefix_caching_flag"] == "--no-enable-prefix-caching" and v["files"] == ["run1_refresh_1700001.out"]
        assert any("enable_prefix_caching=False" in ln for ln in v["lines"]) and all(len(ln) < 300 for ln in v["lines"])
    finally:
        shutil.rmtree(logs)
    print("[0.3] classification units: identical history, history-dependent, explained, by design (and not when "
          "the same round was submitted), slow-loop replies, undetermined, the ADAP window, request logs, vLLM flags")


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

    # Stage 1: request-log pair (memlog vs memory) and the run_stage1.sh pilot layout
    s1_on_fails, s1_off_fails, s1_legacy = s1_dir
    out3 = os.path.join(tmp, "out_divergence_s1")
    data = run_mod("divergence", s1_campaign, out3, "--stage1", s1_on_fails)
    rr = [c for c in data["results"]["comparisons"] if c["pair"] == "memlog-memory"]
    assert len(rr) == 2 and all(c["gate_class"] == "none" for c in rr), [c["gate_class"] for c in rr]
    assert all(c["cells"]["a"]["request_log"] and not c["cells"]["b"]["request_log"] for c in rr)
    st = data["results"]["stage1"]
    assert st["code"] == "off_only" and st["decision"] == D.PILOT_DECISIONS["off_only"], st
    assert data["gate"]["outcome"]["stage1_pilot"] == D.PILOT_DECISIONS["off_only"]
    assert st["method"].startswith("research.stage1.determinism_compare.pilot_summary on research.stage1."
                                   "determinism_compare.compare_files"), st["method"]
    pil = {p["pilot"].split(" (")[0]: p for p in st["pilots"]}
    assert set(pil) == {"A1 vs A2", "A3 vs A4", "A1 vs A3", "B1 vs B3"}, sorted(pil)
    assert pil["A1 vs A2"]["bit_identical"] is False and pil["A3 vs A4"]["bit_identical"] is True
    assert not any(".stale." in str(p.get("a")) + str(p.get("b")) for p in st["pilots"])
    # run_stage1.sh wrote report.json and report_summary.json: pilot_summary is applied to report.json
    st = D.summarise_stage1(s1_off_fails)
    assert st["code"] == "fails" and "do not start the campaign" in st["decision"], st
    assert "determinism/report.json" in st["method"] and not st["problems"], st
    # older layout: one directory holding two cells
    st = D.summarise_stage1(s1_legacy)
    assert st["pilots"][0]["bit_identical"] is True and "a campaign may start" in st["decision"], st
    assert D.summarise_stage1(os.path.join(tmp, "no_such_stage1"))["decision"].startswith("not applicable")
    print("[0.3] fixture pairs explained or identical; planted round-1 change detected as identical-history "
          "(duplicate BASE branch); Stage 1 pilot read through determinism_compare.pilot_summary on the "
          "run_stage1.sh layout (caching off passes, off fails, older layout)")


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
    # gates.md 0.1 run selection: without a 0.1 output, run1 (it saved a git_diff patch) is flagged: it stays in
    # the pooled numbers and sigma_shadow without it is shown alongside
    alt = data["gate"]["outcome"]["alongside"]
    assert data["gate"]["outcome"]["runs"] == ["run1", "run2", "run3"]
    assert alt["without"] == ["run1"] and alt["runs"] == ["run2", "run3"], alt
    d12_23 = [s["r"]["1"] - s["r"]["2"] for s in res["states"] if s["run"] != "run1"]
    assert math.isclose(alt["sigma_shadow_pp"], float(np.std(d12_23, ddof=1)), rel_tol=1e-12)
    assert "Alongside, without run1" in data["gate"]["decision"]
    # a 0.1 'exclude' verdict on run1 leaves its states out of the pooled numbers
    out_x = os.path.join(tmp, "out_same_state_excl")
    os.makedirs(out_x)
    with open(os.path.join(out_x, "0.1_integrity.json"), "w") as f:
        json.dump({"check": "0.1_integrity", "gate": {"outcome": {"run1": {"verdict": "exclude"},
                                                                  "run2": {"verdict": "keep"},
                                                                  "run3": {"verdict": "keep"}}}}, f)
    data_x = run_mod("same_state_noise", fx, out_x)
    assert data_x["gate"]["outcome"]["runs"] == ["run2", "run3"] and "alongside" not in data_x["gate"]["outcome"]
    assert math.isclose(data_x["gate"]["outcome"]["sigma_shadow_pp"], alt["sigma_shadow_pp"], rel_tol=1e-12)
    assert data_x["gate"]["decision"].startswith("0.1 excludes run1")
    assert all(s["run"] != "run1" for s in data_x["results"]["states"])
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
    # a cell that stopped early (status 'running', 6 of 11 decisions): each state is still held one month
    part = os.path.join(tmp, "partial_campaign")
    os.makedirs(part)
    os.symlink(os.path.join(fx, "price_cache"), os.path.join(part, "price_cache"))
    shutil.copytree(os.path.join(fx, "run3"), os.path.join(part, "run3"),
                    ignore=lambda d, names: {"mag7"} & set(names))
    cell = C.Cell(part, "run3", "balanced15", "dual")
    recs = C.read_jsonl(cell.files["decisions"])
    _write_jsonl(cell.files["decisions"], recs[:6])
    with open(cell.files["manifest"]) as f:
        m = json.load(f)
    m["status"] = "running"
    with open(cell.files["manifest"], "w") as f:
        json.dump(m, f)
    out_p = os.path.join(tmp, "out_same_state_partial")
    data_p = run_mod("same_state_noise", part, out_p)
    rows = [r for r in data_p["results"]["states"] if r["sysdir"] == "dual"]
    full = {r["date"]: r for r in res["states"] if (r["run"], r["universe"], r["sysdir"]) == ("run3", "balanced15",
                                                                                              "dual")}
    assert rows and all(r["next"] == full[r["date"]]["next"] and r["r"] == full[r["date"]]["r"] for r in rows), rows
    assert rows[-1]["next"] == recs[6]["date"] and not rows[-1]["cell_complete"]
    assert data_p["gate"]["outcome"]["incomplete_cells"] == ["run3/balanced15/dual"]
    assert "whose manifest is not 'complete'" in data_p["gate"]["decision"]
    assert any("status 'running'" in n for n in data_p["results"]["notes"])
    assert "keep the 3 planned" in SS.decide({"sigma_shadow": 1.4, "n_d12": 10})[1]
    assert "add 2 staggered streams" in SS.decide({"sigma_shadow": 1.4001, "n_d12": 10})[1]
    assert SS.decide({"sigma_shadow": None, "n_d12": 1})[1].startswith("not applicable")
    print(f"[0.7] {res['n_states']} states, sigma_shadow {res['sigma_shadow']:.3f} pp/month; last-round returns "
          f"equal the realised NAV change in {checked} states; replay without logged harnessed is identical")


def test_legacy_schema(fx, tmp):
    """campaign_2024's logs have the 2024 schema (research.common.fixture.to_legacy_schema): no
    playbook_snapshot, reflection, curator, rounds[].lessons or feedback_full, feedback cut to 300 characters.
    Every step0-a module runs on such a copy of the fixture; 0.2 and 0.7, which read only rounds, weights and
    prices, give the same numbers as on the full schema, and 0.3 classifies the memoryless pair the same way."""
    legacy = os.path.join(tmp, "legacy_campaign")
    shutil.copytree(fx, legacy, ignore=shutil.ignore_patterns("price_cache"))
    os.symlink(os.path.join(fx, "price_cache"), os.path.join(legacy, "price_cache"))
    n = 0
    for cell in C.list_cells(legacy):
        if cell.kind == "ace" and cell.sysdir in C.CAMPAIGN_SYSDIRS:
            F.to_legacy_schema(cell.path)
            n += 1
    assert n >= 40, n
    for cell in C.list_cells(legacy, sysdirs=("memory", "adap")):
        recs = C.read_jsonl(cell.files["decisions"])
        assert recs and all("playbook_snapshot" not in r and "reflection" not in r and "curator" not in r
                            for r in recs), cell.key
        assert all("feedback_full" not in rd and "lessons" not in rd for r in recs for rd in r["rounds"])
    out_l, out_f = os.path.join(tmp, "out_legacy"), os.path.join(tmp, "out_legacy_full")
    got = {}
    for module, cid in MY_MODULES.items():
        got[module] = run_mod(module, legacy, out_l)
        check_schema(out_l, cid, legacy)
    full = {m: run_mod(m, fx, out_f) for m in ("integrity", "fallback_audit", "divergence", "same_state_noise")}
    assert got["same_state_noise"]["results"]["sigma_shadow"] == full["same_state_noise"]["results"]["sigma_shadow"]
    assert got["same_state_noise"]["gate"]["decision"] == full["same_state_noise"]["gate"]["decision"]
    assert got["fallback_audit"]["gate"]["outcome"] == full["fallback_audit"]["gate"]["outcome"]
    by_l = got["divergence"]["gate"]["outcome"]["by_pair"]
    by_f = full["divergence"]["gate"]["outcome"]["by_pair"]
    assert by_l["debater-debater_stop"] == by_f["debater-debater_stop"], (by_l, by_f)
    allowed = {"explained", "none", "history_dependent", "identical_history", "undetermined"}
    assert all(set(v) <= allowed for v in by_l.values()), by_l
    print(f"[legacy schema] all five step0-a modules run on 2024-schema cells ({n} rewritten); 0.2 and 0.7 "
          f"identical to the full schema; 0.3 by pair {by_l}")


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
    # the plan uses the rule's rate (tokens per hour of LLM time); sacct gives a conservative bound alongside
    assert math.isclose(thr["plan_rate"], thr["tokens_per_hour"])
    assert math.isclose(thr["plan_rate"], sum(r["total"] for r in rows) / sum(r["hours"] for r in rows))
    rate_gpu = (job["total"] + j2["total"]) / (10.0 + 26.5)
    assert math.isclose(thr["tokens_per_gpu_hour"], rate_gpu) and thr["gpus_per_job"] == 1
    for block, tokens in PC.BUDGET_TOKENS.items():
        assert thr["plan"][block]["jobs_24h"] == math.ceil(tokens / thr["plan_rate"] / 24.0)
        assert thr["plan_sacct"][block]["jobs_24h"] == math.ceil(tokens / rate_gpu / (1 * 24.0))
    out2 = os.path.join(tmp, "out_protocol_planted")
    data = run_mod("protocol_cost", planted, out2, "--sacct", sacct)
    dec = data["gate"]["decision"]
    assert "tokens per hour of LLM time" in dec and "conservative bound at the sacct rate" in dec, dec
    assert data["gate"]["outcome"]["jobs_24h"] and data["gate"]["outcome"]["jobs_24h_sacct_bound"]
    assert "prefix-caching setting" in dec
    print("[0.8] EW and H(EW) equal engine_monthly at lag 0 and 1; EW lag effect 0; throughput, sacct (plain and "
          "parsable2) and job plan arithmetic")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def _wrapper(path, mode):
    """A PYTHON stand-in for the driver: same_state_noise fails ('fail': without
    output; 'partial': after writing its outputs); the other engineer's modules
    are skipped to keep the test short."""
    fail = ('echo "planted failure" >&2; exit 3' if mode == "fail"
            else f'"{sys.executable}" "$@"; echo "planted failure after output" >&2; exit 3')
    with open(path, "w") as f:
        f.write(f"""#!/usr/bin/env bash
for a in "$@"; do [[ "$a" == --help ]] && exec "{sys.executable}" "$@"; done
for a in "$@"; do
  case "$a" in
    research.step0.same_state_noise) {fail} ;;
    research.step0.ladder|research.step0.memory_mechanism|research.step0.lesson_backtest|\\
research.step0.regime_evidence|research.step0.power) exit 0 ;;
  esac
done
exec "{sys.executable}" "$@"
""")
    os.chmod(path, 0o755)
    return path


def test_driver(fx, tmp, s1_dir):
    assert subprocess.run(["bash", "-n", DRIVER]).returncode == 0
    out = os.path.join(tmp, "step0_out")
    cwd = os.path.join(tmp, "elsewhere")
    os.makedirs(cwd)
    env = dict(os.environ, PYTHON=sys.executable)
    for k in ("SACCT", "LOG_DIR", "REPO_DIR", "SLURM_SUBMIT_DIR"):
        env.pop(k, None)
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
    assert "Stage 1 pilot (" in rep and "## Checks that failed to run" in rep
    order = [rep.index(f"| {cid} |") for cid in sorted(produced, key=R._order_key)]
    assert order == sorted(order)
    print(f"[driver] run_step0.sh from another directory: {len(produced)} checks in REPORT.md "
          f"({time.time() - t0:.0f}s)")

    # a rerun into the same OUT where a module now fails: the earlier outputs are moved aside, so neither the
    # report nor power.py can read a stale decision
    with open(os.path.join(out, "0.7_same_state_noise.json")) as f:
        stale = json.load(f)
    stale["gate"]["decision"] = "STALE DECISION FROM AN EARLIER RUN"
    with open(os.path.join(out, "0.7_same_state_noise.json"), "w") as f:
        json.dump(stale, f)
    wrap = _wrapper(os.path.join(tmp, "pywrap.sh"), "fail")
    proc = subprocess.run(["bash", DRIVER, fx, out], cwd=cwd, env=dict(env, PYTHON=wrap), capture_output=True,
                          text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "[FAIL] same_state_noise" in proc.stdout and "earlier outputs in OUT_DIR moved to" in proc.stdout
    with open(os.path.join(out, "errors", "same_state_noise.log")) as f:
        assert "planted failure" in f.read()
    assert os.path.exists(os.path.join(out, "0.8_protocol_cost.json"))  # ran after the failure
    assert not os.path.exists(os.path.join(out, "0.7_same_state_noise.json"))
    prev = [d for d in os.listdir(out) if d.startswith("previous_")]
    assert len(prev) == 1 and os.path.exists(os.path.join(out, prev[0], "0.7_same_state_noise.json")), prev
    assert os.path.exists(os.path.join(out, prev[0], "REPORT.md"))
    with open(os.path.join(out, "REPORT.md")) as f:
        rep = f.read()
    assert "STALE DECISION" not in rep and "| 0.7_same_state_noise |" not in rep
    assert "`same_state_noise` (0.7_same_state_noise)" in rep and "planted failure" in rep

    # a module that wrote its outputs and then failed is marked FAILED in the gate table
    out2 = os.path.join(tmp, "step0_partial")
    proc = subprocess.run(["bash", DRIVER, fx, out2], cwd=cwd,
                          env=dict(env, PYTHON=_wrapper(os.path.join(tmp, "pywrap2.sh"), "partial")),
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "[FAIL] same_state_noise" in proc.stdout, proc.stdout + proc.stderr
    with open(os.path.join(out2, "REPORT.md")) as f:
        rep = f.read()
    row = [ln for ln in rep.splitlines() if ln.startswith("| 0.7_same_state_noise |")]
    assert row and "FAILED in this run (see errors/same_state_noise.log)" in row[0], row

    # run as sbatch runs it: a copy of the script outside the repo, started from the submit directory, with
    # relative PYTHON, SACCT and LOG_DIR
    spool = os.path.join(tmp, "spool", "job1")
    os.makedirs(spool)
    shutil.copy(DRIVER, os.path.join(spool, "slurm_script"))
    sub = os.path.join(tmp, "submit")
    os.makedirs(os.path.join(sub, "logs_rel"))
    shutil.copy(wrap, os.path.join(sub, "py.sh"))
    with open(os.path.join(sub, "sacct_rel.txt"), "w") as f:
        f.write("JobID|Elapsed|Start|End\n1700001|10:00:00|a|b\n")
    out3 = os.path.join(tmp, "step0_sbatch")
    proc = subprocess.run(["bash", os.path.join(spool, "slurm_script"), fx, out3], cwd=sub,
                          env=dict(env, PYTHON="./py.sh", SACCT="sacct_rel.txt", LOG_DIR="logs_rel",
                                   SLURM_SUBMIT_DIR=REPO), capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert f"repo:     {REPO}" in proc.stdout and "[skip]" not in proc.stdout, proc.stdout
    with open(os.path.join(out3, "0.8_protocol_cost.json")) as f:
        assert json.load(f)["results"]["throughput"]["sacct"] == os.path.join(sub, "sacct_rel.txt")
    with open(os.path.join(out3, "0.3_determinism.json")) as f:
        assert json.load(f)["results"]["log_dir"] == os.path.join(sub, "logs_rel")
    # ... and from inside the repo without SLURM_SUBMIT_DIR (found through git)
    proc = subprocess.run(["bash", os.path.join(spool, "slurm_script"), fx, os.path.join(tmp, "step0_sbatch2")],
                          cwd=os.path.join(REPO, "research"), env=dict(env, PYTHON=wrap), capture_output=True,
                          text=True)
    assert proc.returncode == 0 and f"repo:     {REPO}" in proc.stdout, proc.stdout + proc.stderr
    assert subprocess.run(["bash", DRIVER, fx, fx], cwd=cwd, env=env, capture_output=True).returncode != 0
    if not R.gates_info()["matches_commit"]:
        proc = subprocess.run(["bash", DRIVER, fx, os.path.join(tmp, "strict")], cwd=cwd,
                              env=dict(env, STRICT_GATES="1"), capture_output=True, text=True)
        assert proc.returncode != 0 and "STRICT_GATES=1: stopping" in proc.stderr
    print("[driver] a failing module is logged and listed while the others run; earlier outputs are moved "
          "aside; a partial output is marked FAILED; sbatch-style copy and relative paths work")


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
    log), and three Stage 1 output dirs in the layout run_stage1.sh
    JOB=determinism writes (determinism/{A1,B1,A2,A3,B3,A4}/, copies of a
    memlog cell, plus an A1.stale.* directory that must be ignored):
    on_fails (A2's reply hash changed: caching on fails, off passes),
    off_fails (A4 changed too, and report.json / report_summary.json written
    the way run_stage1.sh writes them), and legacy (one directory with two
    identical cells)."""
    from research.stage1 import determinism_compare as DC
    camp = os.path.join(tmp, "s1_campaign")
    with contextlib.redirect_stdout(io.StringIO()):
        F.build_fixture(camp, runs=("run1",), systems=("memory", "memlog"))
    cell = os.path.join(camp, "run1", "mag7", "memlog")
    assert [p for p in os.listdir(cell) if p.endswith("_requests.jsonl")], "memlog cell has no request log"

    def spoil(cell_dir):
        req = [p for p in os.listdir(cell_dir) if p.endswith("_requests.jsonl")][0]
        recs = C.read_jsonl(os.path.join(cell_dir, req))
        recs[2]["resp_sha"] = "0" * 64
        _write_jsonl(os.path.join(cell_dir, req), recs)

    dirs = {}
    for name in ("on_fails", "off_fails"):
        det = os.path.join(tmp, "stage1_" + name, "determinism")
        for c in ("A1", "B1", "A2", "A3", "B3", "A4", "A1.stale.20261201T000000Z"):
            shutil.copytree(cell, os.path.join(det, c))
        spoil(os.path.join(det, "A2"))
        spoil(os.path.join(det, "A1.stale.20261201T000000Z"))
        if name == "off_fails":
            spoil(os.path.join(det, "A4"))
            results = [DC.compare_files(os.path.join(det, a), os.path.join(det, b), label=label)
                       for a, b, label in D.STAGE1_PAIRS]
            DC.write_report(results, os.path.join(det, "report.md"))
            DC.write_pilot_summary(os.path.join(det, "report.md"))
        dirs[name] = os.path.dirname(det)
    legacy = os.path.join(tmp, "stage1_legacy")
    for side in ("a", "b"):
        shutil.copytree(cell, os.path.join(legacy, "determinism", "pilot_ok", side))
    return camp, (dirs["on_fails"], dirs["off_fails"], legacy)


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
        test_legacy_schema(fx, tmp)
        test_protocol_cost(fx, meta, tmp, planted)
        test_driver(fx, tmp, s1_dir[0])
    print(f"ALL research.step0 (step0-a) TESTS PASSED ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
