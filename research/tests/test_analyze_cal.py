"""research/stage1/analyze_cal.py on a mini campaign built with run_monthly.run_system
under stubs: remo_cal, autogov_cal, remo, autogov; 1 run x 2 universes. Every number
is recomputed here from the cells' own files.
Run: python -m research.tests.test_analyze_cal
"""
import contextlib
import io
import json
import os
import shutil
import tempfile

import numpy as np

from ace_harness.tests import cal_util
from ace_harness.tests import golden_util as gu

SYSTEMS = ("remo_cal", "autogov_cal", "remo", "autogov")
UNIVERSES = {"mag7": 7, "tech18": 11}   # universe -> synthetic price seed
RUN_CONFIG = ("start=2024-01-02 end=2024-12-31 model=Qwen/Qwen2.5-32B-Instruct-AWQ max_tokens=800 capital=1000000 "
              "rebalance_days=20 commit=0000000")
TAU = 7
TAU_GIT_SHA = "0" * 40   # cal_util.valid_tau_record's git_sha


def _set_manifest(path, **updates):
    with open(path) as f:
        man = json.load(f)
    man.update(updates)
    with open(path, "w") as f:
        json.dump(man, f, indent=2)


def build_campaign(root, tau_file, systems=SYSTEMS, prefix_off=True):
    """root/run1/<universe>/<system> via run_monthly.run_system (HashChat under with_real_chat);
    manifests then say git_dirty false, as a clean cluster checkout would."""
    from ace_harness import accounting, run_monthly
    from ace_harness.tests.test_cal_wiring import _hash_rubric
    from ace_harness.tests.test_core import with_real_chat
    os.makedirs(os.path.join(root, "run1"), exist_ok=True)
    with open(os.path.join(root, "run1", "RUN_CONFIG"), "w") as f:
        f.write(RUN_CONFIG + (" prefix_caching=off" if prefix_off else "") + "\n")
    saved = run_monthly.build_universe
    try:
        for uni, seed in UNIVERSES.items():
            run_monthly.build_universe = lambda tickers, start, end, seed=seed: gu.make_universe(seed=seed)
            for system in systems:
                out = os.path.join(root, "run1", uni, system)
                os.makedirs(out)
                u = gu.make_universe(seed=seed)
                chat = gu.HashChat(u.anon_universe, debater_override=_hash_rubric if system.endswith("_cal") else None)
                kw = {"critic_tau_file": tau_file} if system.endswith("_cal") else {}
                with with_real_chat(chat), contextlib.redirect_stdout(io.StringIO()):
                    path = run_monthly.run_system(system, ["A", "B", "C", "D", "E"], "2024-01-02", "2024-12-31", out,
                                                  adaptive_risk=False, **kw)
                # a clean cluster checkout: the calibration (cal_util's tau git_sha) and the arms on one commit
                _set_manifest(accounting.sidecar_paths(path)["manifest"], git_dirty=False, git_sha=TAU_GIT_SHA)
    finally:
        run_monthly.build_universe = saved


def _cell_files(root, uni, system):
    stem = os.path.join(root, "run1", uni, system, f"monthly_{system}_convictionriskharness")
    with open(stem + "_manifest.json") as f:
        man = json.load(f)
    with open(stem + "_tokens.json") as f:
        tok = json.load(f)
    with open(stem + "_decisions.jsonl") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    return {"manifest": man, "tokens": tok, "decisions": recs, "results": stem + "_results.json",
            "manifest_path": stem + "_manifest.json"}


def _accept(rd):
    return rd["rubric"]["accept"] if "rubric" in rd else (rd["verdict"] == "accept" and rd["parse_ok"])


def _recompute(root, system):
    from ace_harness import make_table
    cells = [_cell_files(root, uni, system) for uni in UNIVERSES]
    recs = [r for c in cells for r in c["decisions"]]
    n = len(recs)
    pairs = [(a, b) for r in recs for a, b in zip(r["rounds"], r["rounds"][1:])]
    ident = sum(all(abs(a["allocations"].get(k, 0) - b["allocations"].get(k, 0)) <= 1e-12
                    for k in set(a["allocations"]) | set(b["allocations"])) for a, b in pairs)
    metrics = [make_table.raw_metrics(make_table.load_records(c["results"])) for c in cells]
    return {
        "n_decisions": n,
        "r1_accept_all": sum(_accept(r["rounds"][0]) for r in recs) / n,
        "admitted_share": sum(bool(r["admitted"]) for r in recs) / n,
        "storage_share": sum(bool(r["consolidated"]) for r in recs) / n,
        "frozen_months": sum(r["governance"]["mode"] == "frozen" for r in recs),
        "freeze_events": sum(r["governance"]["transition"] == "froze" for r in recs),
        "slow_loop_skipped_months": sum(not r["governance"]["slow_loop"] for r in recs),
        "reviews_per_decision": sum(len(r["rounds"]) for r in recs) / n,
        "identical_resubmission_rate": ident / len(pairs) if pairs else None,
        "tokens_per_decision": sum(c["tokens"]["totals"]["total"] for c in cells) / n,
        "debater_tokens_per_decision": sum(c["tokens"]["by_role"]["debater"]["total"] for c in cells) / n,
        "mean_total_return": float(np.mean([m["total_return_pct"] for m in metrics])),
        "n_parse_failures": sum(not (rd["rubric"]["parse_ok"] if "rubric" in rd else rd["parse_ok"])
                                for r in recs for rd in r["rounds"]),
    }


def _close(a, b, tol=1e-9):
    return (a is None and b is None) or (a is not None and b is not None and abs(a - b) <= tol)


def test_numbers_match_the_logs():
    from ace_harness import make_table
    from research.common import stats
    from research.stage1 import analyze_cal as A
    with tempfile.TemporaryDirectory() as tmp:
        tau_file = os.path.join(tmp, "tau.json")
        cal_util.write_tau_file(tau_file, TAU)
        root = os.path.join(tmp, "cal")
        build_campaign(root, tau_file)
        res = A.analyze(root)
        assert res["header"] == A.HEADER and res["header"].startswith("Exploratory 2024 diagnostic")
        assert len(res["cells"]) == 8 and not res["incomplete"]
        assert all(c["source"] == "root" and c["serving"] == "prefix caching off" for c in res["cells"])
        for system in SYSTEMS:
            want, got = _recompute(root, system), res["systems"][system]
            for key in ("n_decisions", "r1_accept_all", "admitted_share", "storage_share", "frozen_months",
                        "freeze_events", "slow_loop_skipped_months", "reviews_per_decision",
                        "identical_resubmission_rate", "tokens_per_decision", "n_parse_failures"):
                assert _close(got[key], want[key]), (system, key, got[key], want[key])
            assert _close(got["by_role"]["debater"]["tokens_per_decision"], want["debater_tokens_per_decision"])
            assert _close(got["metrics_mean"]["total_return_pct"], want["mean_total_return"])
            assert got["slow_loop_skipped_months"] >= 2, "each cell's first month has no slow loop"
        assert res["systems"]["remo_cal"]["n_parse_failures"] > 0 and res["systems"]["remo"]["n_parse_failures"] == 0
        assert res["systems"]["remo_cal"]["frozen_months"] == 0, "REMO has no freeze"
        # MC1 / MC2 booleans follow the registered rules
        for s in A.CAL:
            rate = res["systems"][s]["r1_accept_all"]
            assert res["checks"]["MC1"][s]["pass"] == (0.25 <= rate <= 0.75)
        cal_recs = [r for s in A.CAL for uni in UNIVERSES for r in _cell_files(root, uni, s)["decisions"]]
        pooled = sum(_accept(r["rounds"][0]) for r in cal_recs) / len(cal_recs)
        assert _close(res["checks"]["MC1"]["pooled"]["rate"], pooled)
        assert res["checks"]["MC1"]["pooled"]["pass"] == (0.25 <= pooled <= 0.75)
        share = res["systems"]["autogov_cal"]["storage_share"]
        assert res["checks"]["MC2"]["pass"] == (share >= 0.20)
        assert A.mc1(0.25) and A.mc1(0.75) and not A.mc1(0.2499) and not A.mc1(0.7501) and not A.mc1(None)
        assert A.mc2(0.20) and not A.mc2(0.1999) and not A.mc2(None)
        # paired contrasts: values, signs and the sign-flip test, recomputed
        for c in res["contrasts"]:
            assert c["n_pairs"] == 2, c["name"]
            sav, ret = [], []
            for uni in UNIVERSES:
                fa, fb = _cell_files(root, uni, c["a"]), _cell_files(root, uni, c["b"])
                ta, tb = fa["tokens"]["totals"]["total"], fb["tokens"]["totals"]["total"]
                sav.append(1 - ta / tb)
                ma = make_table.raw_metrics(make_table.load_records(fa["results"]))
                mb = make_table.raw_metrics(make_table.load_records(fb["results"]))
                ret.append(ma["total_return_pct"] - mb["total_return_pct"])
                row = next(r for r in c["rows"] if r["universe"] == uni)
                roles = sum(v for v in row["role_saving"].values())
                assert _close(roles, row["token_saving"], 1e-9), "the role decomposition sums to the saving"
                div = next((ra["date"] for ra, rb in zip(fa["decisions"], fb["decisions"])
                            if sum(abs(ra["executed"].get(k, 0) - rb["executed"].get(k, 0))
                                   for k in set(ra["executed"]) | set(rb["executed"])) > 1e-6), None)
                assert (row["first_divergence"] or {}).get("date") == div, (c["name"], uni)
            for got, ys in ((c["token_saving"], sav), (c["return_diff_pp"], ret)):
                assert _close(got["mean"], float(np.mean(ys))) and np.sign(got["mean"]) == np.sign(np.mean(ys))
                want = stats.sign_flip_permutation(ys, list(UNIVERSES))
                assert got["sign_flip"] == want and got["sign_flip"]["exact"] and got["sign_flip"]["n_clusters"] == 2
                assert list(got["per_run"]) == ["run1"]
        # integrity on the clean mini campaign
        ig = res["integrity"]
        assert ig["ok"] and ig["data_hash_equal"] and ig["governance_hash_head"] and ig["one_tau_file"]
        assert ig["one_template"] and ig["template_matches_checkout"] and ig["prefix_caching_off"] and ig["git_clean"]
        assert ig["registered_code_matches_tau"]
        assert ig["data_hash_equal_reference"] is None and not ig["fail"], ig
        md, js = A.write(res, os.path.join(tmp, "out", "cal_analysis.md"))
        with open(md) as f:
            text = f.read()
        assert A.HEADER in text and "MC1" in text and "AUTOGOV-CAL - REMO-CAL" in text
        with open(js) as f:
            assert json.load(f)["checks"]["MC2"]["share"] == share
        # integrity flags catch each defect (on copies)
        tampers = [
            ("governance_hash_head", lambda r: _set_manifest(_cell_files(r, "mag7", "autogov_cal")["manifest_path"],
                                                              governance_hash="000000000000")),
            ("data_hash_equal", lambda r: _set_manifest(_cell_files(r, "tech18", "remo")["manifest_path"],
                                                         data_hash="x")),
            ("one_tau_file", lambda r: _set_manifest(
                _cell_files(r, "tech18", "remo_cal")["manifest_path"],
                critic=dict(_cell_files(r, "tech18", "remo_cal")["manifest"]["critic"], tau_file_sha256="0" * 64))),
            ("git_clean", lambda r: _set_manifest(_cell_files(r, "mag7", "remo")["manifest_path"], git_dirty=True)),
            ("prefix_caching_off", lambda r: open(os.path.join(r, "run1", "RUN_CONFIG"), "w").write(RUN_CONFIG + "\n")),
            # a cal cell on a commit unknown here, and one without the tau's git sha
            ("registered_code_matches_tau", lambda r: _set_manifest(
                _cell_files(r, "mag7", "autogov_cal")["manifest_path"], git_sha="1" * 40)),
            ("registered_code_matches_tau", lambda r: _set_manifest(
                _cell_files(r, "tech18", "remo_cal")["manifest_path"],
                critic={k: v for k, v in _cell_files(r, "tech18", "remo_cal")["manifest"]["critic"].items()
                        if k != "tau_git_sha"})),
        ]
        for i, (flag, tamper) in enumerate(tampers):
            copy = os.path.join(tmp, f"tampered{i}")
            shutil.copytree(root, copy)
            tamper(copy)
            ig = A.analyze(copy)["integrity"]
            assert ig[flag] is False and not ig["ok"] and ig["fail"], (flag, ig)
        # registered_code_diff on real commits of this checkout (skipped where they are not in its history):
        # 2f11b92 -> 8360f64 changed only the paper and the run script; 8360f64 -> 89c4438 added critic_cal.py
        from ace_harness import critic_cal
        if A.registered_code_diff("2f11b92", "8360f64", critic_cal.REGISTERED_CODE_PATHS) is not None:
            assert A.registered_code_diff("2f11b92", "8360f64", critic_cal.REGISTERED_CODE_PATHS) == 0
            if A.registered_code_diff("8360f64", "89c4438", critic_cal.REGISTERED_CODE_PATHS) is not None:
                assert A.registered_code_diff("8360f64", "89c4438", critic_cal.REGISTERED_CODE_PATHS) == 1
        assert A.registered_code_diff("1" * 40, "8360f64", critic_cal.REGISTERED_CODE_PATHS) is None
        # stayed-frozen probes are counted from governance.mode / transition / n_new_bullets
        stayed = [r["governance"] for uni in UNIVERSES for r in _cell_files(root, uni, "autogov_cal")["decisions"]
                  if r["governance"].get("mode") == "probe" and r["governance"].get("transition") == "stayed_frozen"]
        got = res["systems"]["autogov_cal"]
        assert got["stayed_frozen_probe_months"] == len(stayed)
        assert got["stayed_frozen_probe_new_bullets"] == sum(g["n_new_bullets"] for g in stayed)
        assert "the only pure critic contrast" in text and "not a pure critic effect" in text
    print("[analyze_cal] per-system rates, freeze / slow-loop counts, tokens by role, MC1/MC2, paired contrasts "
          "(saving, role split, return diff, sign-flip p, first divergence) and integrity flags match the logs")


def test_reference_cells_and_serving_label():
    from research.stage1 import analyze_cal as A
    with tempfile.TemporaryDirectory() as tmp:
        tau_file = os.path.join(tmp, "tau.json")
        cal_util.write_tau_file(tau_file, TAU)
        ref = os.path.join(tmp, "campaign_2024")
        build_campaign(ref, tau_file, systems=("remo", "autogov"), prefix_off=False)
        root = os.path.join(tmp, "cal")
        build_campaign(root, tau_file, systems=("remo_cal", "autogov_cal"))
        res = A.analyze(root, reference=ref)
        src = {(c["universe"], c["sysdir"]): (c["source"], c["serving"]) for c in res["cells"]}
        assert src[("mag7", "remo")] == ("reference", "prefix caching on")
        assert src[("mag7", "remo_cal")] == ("root", "prefix caching off")
        by = {(c["a"], c["b"]): c for c in res["contrasts"]}
        assert by[("autogov", "remo")]["n_pairs"] == 2 and not by[("autogov", "remo")]["mixed_serving"]
        assert by[("autogov_cal", "autogov")]["n_pairs"] == 2 and by[("autogov_cal", "autogov")]["mixed_serving"]
        ig = res["integrity"]
        assert ig["ok"] and ig["data_hash_equal_reference"] is True, ig
        # a reference manifest whose governance differs is a WARN with the field diff, not a FAIL
        man = _cell_files(ref, "mag7", "autogov")
        _set_manifest(man["manifest_path"], governance_hash="111111111111",
                      governance=dict(man["manifest"]["governance"], freeze_window=20))
        ig = A.analyze(root, reference=ref)["integrity"]
        assert ig["ok"] and ig["governance_hash_head"] and any("freeze_window" in w for w in ig["warn"]), ig
        # a reference cell on other data fails the data_hash check
        _set_manifest(_cell_files(ref, "tech18", "remo")["manifest_path"], data_hash="y")
        ig = A.analyze(root, reference=ref)["integrity"]
        assert ig["data_hash_equal_reference"] is False and not ig["ok"]
    print("[analyze_cal] --reference supplies REMO/AUTOGOV when not rerun, labels their serving, "
          "warns on a reference governance difference and fails on a data_hash difference")


def run_all():
    test_numbers_match_the_logs()
    test_reference_cells_and_serving_label()
    print("ANALYZE_CAL TESTS PASSED")


if __name__ == "__main__":
    run_all()
