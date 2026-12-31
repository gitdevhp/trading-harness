"""AUTOGOV-cal and REMO-cal on 2024: the registered analysis (numbers only).

    python3 -m research.stage1.analyze_cal --root OUT_ROOT [--runs run1 ...] [--universes mag7 ...]
        [--reference CAMPAIGN_2024] [--out OUT_ROOT/cal_analysis.md]       # also writes the .json

Exploratory 2024 diagnostic, pre-registered in research/docs/autogov_cal_prereg.md;
reported whatever it shows.

Cells: OUT_ROOT/<run>/<universe>/{remo_cal, autogov_cal, remo, autogov}
(run_run1_refresh.sh ONLY=... cells). Only finished cells are used; the others
are listed. When OUT_ROOT has no finished remo / autogov cell for a (run,
universe) (the legacy pair was not rerun), that cell comes from --reference
(campaign_2024), and the report labels each cell's serving (RUN_CONFIG
prefix_caching; campaign_2024 ran with caching on).

Registered definitions (S = one system's finished cells, D = their decisions):
  round-1 accept      cal arms: rounds[0].rubric.accept (a reply that did not parse is
                      never an accept). Legacy arms: rounds[0].verdict == "accept" and
                      rounds[0].parse_ok (what their loop admits). "all" divides by
                      every decision, "parsed" by decisions whose round-1 reply parsed.
  all-round rates     accept and parse rate over every reviewed round (cal arms:
                      rubric.accept / rubric.parse_ok; parse failures are counted from
                      rubric.parse_ok, since a cal loop never stops with "parse_fail").
  stop mix            governance.stop_reason counts.
  per decision        reviews (reviewed rounds), Solver proposals (rounds), Solver LLM
                      calls (record tokens.by_role.solver.calls).
  admitted share      share of D with admitted true.
  storage share       share of D with consolidated true ("stored critic lessons this
                      month").
  memory governance   freeze events (transition "froze"), frozen months (mode
                      "frozen"), probe months, reopen events, final n_freezes, and the
                      months whose slow loop (Reflector + Curator) did not run
                      (governance.slow_loop false), also without each cell's first month.
                      Probe months that stayed frozen (transition "stayed_frozen"): how many,
                      in how many the slow loop ran, and the bullets the Curator added in
                      them (governance.n_new_bullets): memory that grew while frozen, which
                      the peer's method does not do.
  identical resubmission  share of consecutive round pairs (r, r+1) of one decision whose
                      allocations are equal (L1 <= 1e-9 pp, CASH included).
  tokens              per decision, from the tokens sidecars: total, and per role
                      (solver, debater, reflector, consolidator) tokens and calls.
  returns             mean over S of total return, annualised volatility, Sharpe and max
                      drawdown (make_table.raw_metrics, via summarize_base.cell_metrics).
Manipulation checks:
  MC1  round-1 accept rate over all decisions in [0.25, 0.75], per cal arm and pooled
       over both cal arms' decisions.
  MC2  AUTOGOV-cal storage share >= 0.20.
Paired contrasts a - b, one pair per (run, universe) with both cells finished:
  token saving      1 - T(a) / T(b), T = total tokens of the cell; role decomposition
                    (T_role(b) - T_role(a)) / T(b), which sums to the saving.
  return difference TR(a) - TR(b) in pp (and Sharpe(a) - Sharpe(b)).
  first divergence  the first decision date at which the executed weights differ by
                    more than 1e-6 pp (L1), or none.
  For each: mean over pairs, per-run means and research.common.stats.sign_flip_permutation
  with universe clusters (exact over all 2^G sign patterns).
  Contrasts: AUTOGOV-cal - REMO-cal, AUTOGOV - REMO, AUTOGOV-cal - AUTOGOV, REMO-cal - REMO.
  Only REMO-cal - REMO isolates the critic. AUTOGOV-cal - AUTOGOV is the calibrated critic plus
  amendment A1 (demand_signal "admitted"), and AUTOGOV-cal - REMO-cal and AUTOGOV - REMO differ
  in both the critic and the freeze-demand rule.
Integrity:
  data_hash equal across the systems of each (run, universe) and to the reference's ace
  cells of the same (run, universe); each OUT_ROOT cell's governance_hash equal to this
  checkout's config_hash of its preset (remo_cal: remo = 06b5f27d7bbb, autogov_cal: its own
  preset, remo, autogov; K from the manifest, no sizing, no RiskTuner), a reference
  manifest that differs is a WARN with the field diff; one tau-file sha256 and one
  template sha256 across all cal cells (and the template equal to this checkout's);
  prefix_caching=off in the RUN_CONFIG of every OUT_ROOT run; git_dirty false in every
  OUT_ROOT cell; every cal cell ran the calibration's registered code: its manifest git_sha
  equals critic.tau_git_sha (tau.json's git_sha), or the two commits do not differ in
  critic_cal.REGISTERED_CODE_PATHS (git diff in this checkout).

Writes FILE.md and FILE.json (default OUT_ROOT/cal_analysis.md).
"""
import argparse
import collections
import json
import os
import subprocess

import numpy as np

from ace_harness import governance
from research.common import campaign as C
from research.common import stats
from research.stage1.summarize_base import cell_metrics

HEADER = ("Exploratory 2024 diagnostic, pre-registered in research/docs/autogov_cal_prereg.md; "
          "reported whatever it shows.")
CAL = ("remo_cal", "autogov_cal")
LEGACY = ("remo", "autogov")
SYSTEMS = CAL + LEGACY
PRESET = {"remo_cal": "remo", "autogov_cal": "autogov_cal", "remo": "remo", "autogov": "autogov"}
LABELS = {"remo_cal": "REMO-CAL", "autogov_cal": "AUTOGOV-CAL", "remo": "REMO", "autogov": "AUTOGOV"}
ROLES = ("solver", "debater", "reflector", "consolidator")
METRICS = ("total_return_pct", "ann_vol_pct", "sharpe", "max_drawdown_pct")
MC1_RANGE = (0.25, 0.75)
MC2_MIN = 0.20
IDENTICAL_TOL_PP = 1e-9
DIVERGENCE_TOL_PP = 1e-6
# Only REMO-CAL - REMO isolates the critic: AUTOGOV-CAL also has amendment A1 (demand_signal "admitted"), so
# AUTOGOV-CAL - AUTOGOV is the critic plus A1, and the two governed - ungoverned contrasts differ in both the
# critic and the freeze-demand rule (prereg doc section 7).
CONTRASTS = (("autogov_cal", "remo_cal", "governed - ungoverned, calibrated critic, A1 MemoryCheck/Probe"),
             ("autogov", "remo", "governed - ungoverned, legacy critic, legacy freeze demand"),
             ("autogov_cal", "autogov", "calibrated critic + A1 MemoryCheck/Probe under AutoGovern (not a pure "
                                        "critic effect)"),
             ("remo_cal", "remo", "calibrated critic effect under ReMo (the only pure critic contrast)"))


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------

def _serving(campaign_dir, run):
    run_dir = os.path.join(campaign_dir, run)
    if not os.path.exists(os.path.join(run_dir, "RUN_CONFIG")):
        return "unknown (no RUN_CONFIG)"
    cfg = C.read_run_config(run_dir)
    return f"prefix caching {cfg.get('prefix_caching', 'on')}"


def _load(cell, source, serving):
    loaded = C.load_ace_cell(cell)
    return {"run": cell.run, "universe": cell.universe, "sysdir": cell.sysdir, "source": source,
            "serving": serving, "path": cell.path, "manifest": loaded["manifest"] or {},
            "decisions": loaded["decisions"] or [], "tokens": loaded["tokens"] or {}, "metrics": cell_metrics(cell)}


def collect(root, runs=None, universes=None, reference=None):
    """({(run, universe, sysdir): loaded cell}, [incomplete cell descriptions], [(run, universe)])."""
    used, incomplete = {}, []
    for cell in C.list_cells(root, runs=runs, universes=universes, sysdirs=SYSTEMS):
        if cell.complete:
            used[cell.key] = _load(cell, "root", _serving(root, cell.run))
        else:
            incomplete.append(f"{cell.run}/{cell.universe}/{cell.sysdir}: {'; '.join(cell.missing())}")
    grid = sorted({(r, u) for r, u, _ in used} | {tuple(s.split("/")[:2]) for s in incomplete},
                  key=lambda k: (k[0], C.UNIVERSE_ORDER.index(k[1]) if k[1] in C.UNIVERSE_ORDER else 99, k[1]))
    if reference:
        ref_cells = C.list_cells(reference, runs=sorted({r for r, _ in grid}),
                                 universes=sorted({u for _, u in grid}), sysdirs=LEGACY)
        for run, uni in grid:
            for sysdir in LEGACY:
                if (run, uni, sysdir) in used:
                    continue
                cell = C.find_cell(ref_cells, run, uni, sysdir)
                if cell is not None and cell.complete:
                    used[(run, uni, sysdir)] = _load(cell, "reference", _serving(reference, run))
    return used, incomplete, grid


# ---------------------------------------------------------------------------
# per-record quantities
# ---------------------------------------------------------------------------

def round_parse_ok(rd):
    return bool(rd["rubric"]["parse_ok"]) if "rubric" in rd else bool(rd.get("parse_ok"))


def round_accept(rd):
    """cal: the code-computed accept; legacy: the literal verdict its loop admits."""
    if "rubric" in rd:
        return bool(rd["rubric"]["accept"])
    return rd.get("verdict") == "accept" and bool(rd.get("parse_ok"))


def l1_pp(a, b):
    a, b = a or {}, b or {}
    return float(sum(abs(float(a.get(k, 0.0)) - float(b.get(k, 0.0))) for k in set(a) | set(b)))


def _rate(num, den):
    return num / den if den else None


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def system_stats(cells):
    recs = [rec for c in cells for rec in c["decisions"]]
    n = len(recs)
    reviewed = [rd for rec in recs for rd in rec.get("rounds") or [] if rd.get("reviewed")]
    r1 = [rec["rounds"][0] for rec in recs if rec.get("rounds") and rec["rounds"][0].get("reviewed")]
    r1_parsed = [rd for rd in r1 if round_parse_ok(rd)]
    govs = [rec.get("governance") or {} for rec in recs]
    pairs = identical = 0
    for rec in recs:
        rounds = rec.get("rounds") or []
        for x, y in zip(rounds, rounds[1:]):
            pairs += 1
            identical += l1_pp(x.get("allocations"), y.get("allocations")) <= IDENTICAL_TOL_PP
    tok_total = sum(((c["tokens"].get("totals") or {}).get("total") or 0) for c in cells)
    by_role = {}
    for role in ROLES:
        t = sum(((c["tokens"].get("by_role") or {}).get(role) or {}).get("total") or 0 for c in cells)
        k = sum(((c["tokens"].get("by_role") or {}).get(role) or {}).get("calls") or 0 for c in cells)
        by_role[role] = {"tokens_per_decision": _rate(t, n), "calls_per_decision": _rate(k, n), "tokens": t,
                         "calls": k}
    stayed = [g for g in govs if g.get("mode") == "probe" and g.get("transition") == "stayed_frozen"]
    slow_skipped = [g.get("slow_loop") is False for g in govs]
    slow_skipped_later = [g.get("slow_loop") is False for rec, g in zip(recs, govs) if rec.get("task_idx", 0) > 0]
    n_freezes_final = 0
    for c in cells:
        last = (c["decisions"][-1].get("governance") or {}) if c["decisions"] else {}
        n_freezes_final += int(((last.get("freeze") or {}).get("n_freezes")) or 0)
    metrics = {k: _mean([(c["metrics"] or {}).get(k) for c in cells]) for k in METRICS}
    return {
        "n_cells": len(cells), "n_decisions": n,
        "r1_accept_all": _rate(sum(round_accept(rd) for rd in r1), n),
        "r1_accept_parsed": _rate(sum(round_accept(rd) for rd in r1_parsed), len(r1_parsed)),
        "r1_parse_rate": _rate(len(r1_parsed), n),
        "n_reviews": len(reviewed),
        "accept_rate_all_rounds": _rate(sum(round_accept(rd) for rd in reviewed), len(reviewed)),
        "parse_rate_all_rounds": _rate(sum(round_parse_ok(rd) for rd in reviewed), len(reviewed)),
        "n_parse_failures": sum(not round_parse_ok(rd) for rd in reviewed),
        "stop_mix": dict(sorted(collections.Counter(str(g.get("stop_reason")) for g in govs).items())),
        "reviews_per_decision": _rate(len(reviewed), n),
        "solver_rounds_per_decision": _rate(sum(len(rec.get("rounds") or []) for rec in recs), n),
        "solver_calls_per_decision": _rate(sum((((rec.get("tokens") or {}).get("by_role") or {}).get("solver") or {})
                                               .get("calls") or 0 for rec in recs), n),
        "admitted_share": _rate(sum(bool(rec.get("admitted")) for rec in recs), n),
        "storage_share": _rate(sum(bool(rec.get("consolidated")) for rec in recs), n),
        "freeze_events": sum(g.get("transition") == "froze" for g in govs),
        "reopen_events": sum(g.get("transition") == "reopened" for g in govs),
        "frozen_months": sum(g.get("mode") == "frozen" for g in govs),
        "probe_months": sum(g.get("mode") == "probe" for g in govs),
        "stayed_frozen_probe_months": len(stayed),
        "stayed_frozen_probe_slow_loops": sum(g.get("slow_loop") is True for g in stayed),
        "stayed_frozen_probe_new_bullets": sum(int(g.get("n_new_bullets") or 0) for g in stayed),
        "n_freezes_final": n_freezes_final,
        "slow_loop_skipped_months": sum(slow_skipped),
        "slow_loop_skipped_after_first": sum(slow_skipped_later),
        "identical_resubmission_pairs": identical, "round_pairs": pairs,
        "identical_resubmission_rate": _rate(identical, pairs),
        "tokens_total": tok_total, "tokens_per_decision": _rate(tok_total, n), "by_role": by_role,
        "metrics_mean": metrics,
    }


# ---------------------------------------------------------------------------
# paired contrasts
# ---------------------------------------------------------------------------

def first_divergence(a_decisions, b_decisions):
    """(date, task_idx) of the first decision whose executed weights differ by > 1e-6 pp, else None."""
    for ra, rb in zip(a_decisions, b_decisions):
        if ra["date"] != rb["date"] or l1_pp(ra.get("executed"), rb.get("executed")) > DIVERGENCE_TOL_PP:
            return {"date": ra["date"], "task_idx": ra.get("task_idx")}
    if len(a_decisions) != len(b_decisions):
        k = min(len(a_decisions), len(b_decisions))
        longer = a_decisions if len(a_decisions) > k else b_decisions
        return {"date": longer[k]["date"], "task_idx": longer[k].get("task_idx")}
    return None


def _total(cell):
    return float((cell["tokens"].get("totals") or {}).get("total") or 0)


def _role_total(cell, role):
    return float(((cell["tokens"].get("by_role") or {}).get(role) or {}).get("total") or 0)


def pair_row(a, b):
    ta, tb = _total(a), _total(b)
    ma, mb = a["metrics"] or {}, b["metrics"] or {}
    return {
        "run": a["run"], "universe": a["universe"], "tokens_a": ta, "tokens_b": tb,
        "token_saving": (1.0 - ta / tb) if tb else None,
        "role_saving": {role: ((_role_total(b, role) - _role_total(a, role)) / tb if tb else None) for role in ROLES},
        "return_diff_pp": ma["total_return_pct"] - mb["total_return_pct"],
        "sharpe_diff": ma["sharpe"] - mb["sharpe"],
        "first_divergence": first_divergence(a["decisions"], b["decisions"]),
        "sources": [a["source"], b["source"]], "serving": [a["serving"], b["serving"]],
    }


def summarize_values(rows, value):
    """mean, per-run means and the cluster sign-flip test of value(row) (universe clusters)."""
    pts = [(r["run"], r["universe"], value(r)) for r in rows if value(r) is not None]
    if not pts:
        return None
    y = [v for _, _, v in pts]
    runs = sorted({r for r, _, _ in pts})
    test = stats.sign_flip_permutation(y, [u for _, u, _ in pts])
    return {"n": len(y), "mean": float(np.mean(y)),
            "per_run": {run: float(np.mean([v for r, _, v in pts if r == run])) for run in runs},
            "sign_flip": test}


def contrast(used, grid, a, b, name):
    rows = [pair_row(used[(run, uni, a)], used[(run, uni, b)]) for run, uni in grid
            if (run, uni, a) in used and (run, uni, b) in used]
    out = {"a": a, "b": b, "name": name, "n_pairs": len(rows), "rows": rows,
           "token_saving": summarize_values(rows, lambda r: r["token_saving"]),
           "role_saving": {role: summarize_values(rows, lambda r, role=role: r["role_saving"][role])
                           for role in ROLES},
           "return_diff_pp": summarize_values(rows, lambda r: r["return_diff_pp"]),
           "sharpe_diff": summarize_values(rows, lambda r: r["sharpe_diff"]),
           "n_never_diverged": sum(r["first_divergence"] is None for r in rows),
           "mixed_serving": any(len(set(r["serving"])) > 1 for r in rows)}
    return out


# ---------------------------------------------------------------------------
# manipulation checks and integrity
# ---------------------------------------------------------------------------

def mc1(rate):
    return rate is not None and MC1_RANGE[0] <= rate <= MC1_RANGE[1]


def mc2(share):
    return share is not None and share >= MC2_MIN


def head_config(sysdir, manifest):
    k = int((manifest.get("args") or {}).get("max_rounds") or 3)
    return governance.make_config(PRESET[sysdir], max_rounds=k, debater_sizing_context=False, use_risk_tuner=False)


def registered_code_diff(sha_a, sha_b, paths, repo=None):
    """0 if commits sha_a and sha_b have the same content in paths, 1 if not, None if either is unknown here."""
    repo = repo or C.REPO_ROOT
    try:
        for sha in (sha_a, sha_b):
            if subprocess.run(["git", "-C", repo, "cat-file", "-e", f"{sha}^{{commit}}"], stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL).returncode != 0:
                return None
        rc = subprocess.run(["git", "-C", repo, "diff", "--quiet", sha_a, sha_b, "--", *paths],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
    except OSError:
        return None
    return {0: 0, 1: 1}.get(rc)


def integrity(used, grid, root, reference=None):
    from ace_harness import critic_cal
    out = {"fail": [], "warn": []}
    # data_hash: one per (run, universe) across systems, and equal to the reference's ace cells
    eq, ref_eq = True, (None if not reference else True)
    for run, uni in grid:
        hashes = {k[2]: c["manifest"].get("data_hash") for k, c in used.items() if k[:2] == (run, uni)}
        if len(set(hashes.values())) > 1:
            eq = False
            out["fail"].append(f"{run}/{uni}: data_hash differs across systems: {hashes}")
        if reference:
            ref = [c for c in C.list_cells(reference, runs=[run], universes=[uni])
                   if c.kind == "ace" and c.files["manifest"]]
            ref_hashes = set()
            for c in ref:
                with open(c.files["manifest"]) as f:
                    ref_hashes.add(json.load(f).get("data_hash"))
            if not ref_hashes:
                out["warn"].append(f"{run}/{uni}: the reference has no ace cell to compare data_hash with")
            elif set(hashes.values()) - ref_hashes or len(ref_hashes) > 1:
                ref_eq = False
                out["fail"].append(f"{run}/{uni}: data_hash differs from the reference "
                                   f"({sorted(set(hashes.values()))} vs {sorted(ref_hashes)})")
    out["data_hash_equal"], out["data_hash_equal_reference"] = eq, ref_eq
    # governance hashes against this checkout's presets
    gov_ok = True
    for (run, uni, sysdir), c in sorted(used.items()):
        man = c["manifest"]
        cfg = head_config(sysdir, man)
        want = governance.config_hash(cfg)
        got = man.get("governance_hash")
        if got == want:
            continue
        diff = {k: (v, (man.get("governance") or {}).get(k)) for k, v in governance.config_dict(cfg).items()
                if (man.get("governance") or {}).get(k) != v}
        msg = f"{run}/{uni}/{sysdir}: governance_hash {got} != {want} (HEAD preset {PRESET[sysdir]}); fields (HEAD, manifest): {diff}"
        if c["source"] == "reference":
            out["warn"].append(msg)
        else:
            gov_ok = False
            out["fail"].append(msg)
    out["governance_hash_head"] = gov_ok
    # one tau file and one template across the cal cells
    cal_cells = [c for k, c in sorted(used.items()) if k[2] in CAL]
    critics = [c["manifest"].get("critic") or {} for c in cal_cells]
    missing = [f"{c['run']}/{c['universe']}/{c['sysdir']}" for c, cr in zip(cal_cells, critics) if not cr]
    if missing:
        out["fail"].append(f"cal cells without a critic block in the manifest: {missing}")
    tau_shas = sorted({cr.get("tau_file_sha256") for cr in critics if cr})
    templates = sorted({cr.get("template_sha256") for cr in critics if cr})
    out["tau_file_sha256"], out["template_sha256"] = tau_shas, templates
    out["one_tau_file"] = len(tau_shas) == 1 and not missing
    out["one_template"] = len(templates) == 1 and not missing
    if len(tau_shas) > 1:
        out["fail"].append(f"cal cells used {len(tau_shas)} different tau files: {tau_shas}")
    if len(templates) > 1:
        out["fail"].append(f"cal cells used {len(templates)} different critic templates: {templates}")
    current = critic_cal.template_sha256()
    out["template_matches_checkout"] = templates == [current] if templates else None
    if templates and templates != [current]:
        out["warn"].append(f"the cal cells' template_sha256 {templates} differs from this checkout's {current}")
    # the cal cells ran the registered code the tau was calibrated with
    code_ok, compared = True, {}
    for c, cr in zip(cal_cells, critics):
        if c["source"] != "root":
            continue
        name = f"{c['run']}/{c['universe']}/{c['sysdir']}"
        cell_sha, tau_sha = c["manifest"].get("git_sha"), cr.get("tau_git_sha")
        if not cell_sha or not tau_sha:
            code_ok = False
            out["fail"].append(f"{name}: manifest git_sha {cell_sha!r} or critic.tau_git_sha {tau_sha!r} is missing, "
                               f"so the cell's code cannot be tied to the calibration's")
            continue
        if cell_sha == tau_sha:
            continue
        if (tau_sha, cell_sha) not in compared:
            compared[(tau_sha, cell_sha)] = registered_code_diff(tau_sha, cell_sha, critic_cal.REGISTERED_CODE_PATHS)
        rc = compared[(tau_sha, cell_sha)]
        if rc is None:
            code_ok = False
            out["fail"].append(f"{name}: cannot compare the calibration commit {tau_sha} with the cell's commit "
                               f"{cell_sha} in {C.REPO_ROOT}; run git fetch origin there, then analyze again")
        elif rc:
            code_ok = False
            out["fail"].append(f"{name}: registered code differs between the calibration commit {tau_sha[:12]} and "
                               f"the cell's commit {cell_sha[:12]}: git diff {tau_sha[:12]} {cell_sha[:12]} -- "
                               f"{' '.join(critic_cal.REGISTERED_CODE_PATHS)}")
    out["registered_code_matches_tau"] = code_ok
    # serving and tree
    root_runs = sorted({k[0] for k, c in used.items() if c["source"] == "root"})
    bad_serving = [run for run in root_runs if _serving(root, run) != "prefix caching off"]
    out["prefix_caching_off"] = not bad_serving
    if bad_serving:
        out["fail"].append(f"RUN_CONFIG without prefix_caching=off: {bad_serving}")
    dirty = [f"{k[0]}/{k[1]}/{k[2]}" for k, c in sorted(used.items())
             if c["source"] == "root" and c["manifest"].get("git_dirty") is not False]
    out["git_clean"] = not dirty
    if dirty:
        out["fail"].append(f"cells whose manifest does not say git_dirty false: {dirty}")
    out["ok"] = not out["fail"]
    return out


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def analyze(root, runs=None, universes=None, reference=None):
    root = os.path.abspath(root)
    reference = os.path.abspath(reference) if reference else None
    used, incomplete, grid = collect(root, runs, universes, reference)
    per_system = {s: system_stats([c for k, c in sorted(used.items()) if k[2] == s]) for s in SYSTEMS}
    pooled = system_stats([c for k, c in sorted(used.items()) if k[2] in CAL])
    checks = {
        "MC1": {"rule": f"round-1 accept rate over all decisions in [{MC1_RANGE[0]}, {MC1_RANGE[1]}]",
                **{s: {"rate": per_system[s]["r1_accept_all"], "pass": mc1(per_system[s]["r1_accept_all"])}
                   for s in CAL},
                "pooled": {"rate": pooled["r1_accept_all"], "pass": mc1(pooled["r1_accept_all"])}},
        "MC2": {"rule": f"AUTOGOV-CAL storage share >= {MC2_MIN}", "share": per_system["autogov_cal"]["storage_share"],
                "pass": mc2(per_system["autogov_cal"]["storage_share"])},
    }
    contrasts = [contrast(used, grid, a, b, name) for a, b, name in CONTRASTS]
    cells = [{"run": k[0], "universe": k[1], "sysdir": k[2], "source": c["source"], "serving": c["serving"],
              "path": c["path"], "n_decisions": len(c["decisions"]),
              "tokens": _total(c), **{m: (c["metrics"] or {}).get(m) for m in METRICS}}
             for k, c in sorted(used.items())]
    return {"header": HEADER, "root": root, "reference": reference, "runs": runs, "universes": universes,
            "grid": [list(g) for g in grid], "cells": cells, "incomplete": incomplete,
            "systems": per_system, "pooled_cal": pooled, "checks": checks, "contrasts": contrasts,
            "integrity": integrity(used, grid, root, reference)}


def _f(x, nd=3):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return f"{x:.{nd}f}"


def _pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def to_markdown(res):
    L = [f"# AUTOGOV-CAL and REMO-CAL on 2024", "", f"**{res['header']}**", "",
         f"Root: `{res['root']}`. Reference: `{res['reference'] or 'none'}`.", ""]
    L += ["## Cells", "", "| run | universe | system | source | serving | decisions | tokens | TotalRet% | Sharpe |",
          "|---|---|---|---|---|---|---|---|---|"]
    for c in res["cells"]:
        L.append(f"| {c['run']} | {c['universe']} | {LABELS[c['sysdir']]} | {c['source']} | {c['serving']} | "
                 f"{c['n_decisions']} | {int(c['tokens'])} | {_f(c['total_return_pct'], 2)} | {_f(c['sharpe'])} |")
    if res["incomplete"]:
        L += ["", "Not finished (not used): " + "; ".join(res["incomplete"]) + "."]
    L += ["", "## Per system", "", "| statistic | " + " | ".join(LABELS[s] for s in SYSTEMS) + " |",
          "|---|" + "---|" * len(SYSTEMS)]
    rows = [("cells", "n_cells", _f), ("decisions", "n_decisions", _f),
            ("round-1 accept (all decisions)", "r1_accept_all", _pct),
            ("round-1 accept (parsed round 1)", "r1_accept_parsed", _pct),
            ("accept rate, all rounds", "accept_rate_all_rounds", _pct),
            ("parse rate, all rounds", "parse_rate_all_rounds", _pct), ("parse failures", "n_parse_failures", _f),
            ("reviews / decision", "reviews_per_decision", _f),
            ("Solver proposals / decision", "solver_rounds_per_decision", _f),
            ("Solver LLM calls / decision", "solver_calls_per_decision", _f),
            ("admitted share", "admitted_share", _pct), ("storage share (consolidated)", "storage_share", _pct),
            ("freeze events", "freeze_events", _f), ("frozen months", "frozen_months", _f),
            ("probe months", "probe_months", _f), ("reopen events", "reopen_events", _f),
            ("probes that stayed frozen", "stayed_frozen_probe_months", _f),
            ("  of which slow loop ran", "stayed_frozen_probe_slow_loops", _f),
            ("  bullets added in them (memory grew while frozen)", "stayed_frozen_probe_new_bullets", _f),
            ("n_freezes (final, summed)", "n_freezes_final", _f),
            ("slow loop skipped (months)", "slow_loop_skipped_months", _f),
            ("slow loop skipped after month 1", "slow_loop_skipped_after_first", _f),
            ("identical resubmissions", "identical_resubmission_rate", _pct),
            ("tokens / decision", "tokens_per_decision", lambda x: _f(x, 0))]
    for label, key, fmt in rows:
        L.append(f"| {label} | " + " | ".join(fmt(res["systems"][s][key]) for s in SYSTEMS) + " |")
    for role in ROLES:
        L.append(f"| {role} tokens / decision | " + " | ".join(
            _f(res["systems"][s]["by_role"][role]["tokens_per_decision"], 0) for s in SYSTEMS) + " |")
        L.append(f"| {role} calls / decision | " + " | ".join(
            _f(res["systems"][s]["by_role"][role]["calls_per_decision"], 2) for s in SYSTEMS) + " |")
    for m in METRICS:
        L.append(f"| mean {m} | " + " | ".join(_f(res["systems"][s]["metrics_mean"][m], 3) for s in SYSTEMS) + " |")
    L.append("| stop mix | " + " | ".join(", ".join(f"{k} {v}" for k, v in res["systems"][s]["stop_mix"].items())
                                          or "-" for s in SYSTEMS) + " |")
    ch = res["checks"]
    L += ["", "## Manipulation checks", "", f"- MC1 ({ch['MC1']['rule']}): "
          + "; ".join(f"{LABELS.get(k, k)} {_pct(v['rate'])} -> {'pass' if v['pass'] else 'FAIL'}"
                      for k, v in ch["MC1"].items() if k != "rule"),
          f"- MC2 ({ch['MC2']['rule']}): {_pct(ch['MC2']['share'])} -> {'pass' if ch['MC2']['pass'] else 'FAIL'}"]
    L += ["", "## Paired contrasts (a - b per run x universe; sign-flip test with universe clusters)", "",
          "Only REMO-CAL - REMO isolates the calibrated critic. AUTOGOV-CAL also uses amendment A1 (only admitted "
          "months enter the freeze window), so AUTOGOV-CAL - AUTOGOV is the critic plus A1, and AUTOGOV-CAL - "
          "REMO-CAL and AUTOGOV - REMO differ in both the critic and the freeze-demand rule.", ""]
    for c in res["contrasts"]:
        L += [f"### {LABELS[c['a']]} - {LABELS[c['b']]} ({c['name']}): {c['n_pairs']} pairs"
              + (" (mixed serving: see the cells table)" if c["mixed_serving"] else ""), ""]
        if not c["n_pairs"]:
            L += ["No pair with both cells finished.", ""]
            continue
        L += ["| quantity | mean | per run | p (two-sided) | sign patterns |", "|---|---|---|---|---|"]
        items = [("token saving 1 - T(a)/T(b)", c["token_saving"])] + \
                [(f"  of which {role}", c["role_saving"][role]) for role in ROLES] + \
                [("total return diff (pp)", c["return_diff_pp"]), ("Sharpe diff", c["sharpe_diff"])]
        for label, s in items:
            if s is None:
                L.append(f"| {label} | - | - | - | - |")
                continue
            per = ", ".join(f"{r} {_f(v, 4)}" for r, v in s["per_run"].items())
            L.append(f"| {label} | {_f(s['mean'], 4)} | {per} | {_f(s['sign_flip']['p_two'], 3)} | "
                     f"{s['sign_flip']['n_perm']}{' (exact)' if s['sign_flip']['exact'] else ''} |")
        L += ["", "First divergence (executed weights): " + "; ".join(
            f"{r['run']}/{r['universe']} {r['first_divergence']['date'] if r['first_divergence'] else 'never'}"
            for r in c["rows"]) + ".", ""]
    ig = res["integrity"]
    L += ["## Integrity", "",
          f"- data_hash equal across systems: {ig['data_hash_equal']}; equal to the reference: "
          f"{ig['data_hash_equal_reference']}",
          f"- governance_hash equal to this checkout's presets: {ig['governance_hash_head']}",
          f"- one tau file: {ig['one_tau_file']} {ig['tau_file_sha256']}; one template: {ig['one_template']} "
          f"{ig['template_sha256']} (matches this checkout: {ig['template_matches_checkout']})",
          f"- prefix_caching=off in RUN_CONFIG: {ig['prefix_caching_off']}; git_dirty false: {ig['git_clean']}",
          f"- cal cells ran the calibration's registered code: {ig['registered_code_matches_tau']}",
          f"- overall: {'OK' if ig['ok'] else 'FAIL'}"]
    L += [f"- FAIL: {m}" for m in ig["fail"]] + [f"- WARN: {m}" for m in ig["warn"]]
    return "\n".join(L) + "\n"


def write(res, out_md):
    out_json = os.path.splitext(out_md)[0] + ".json"
    os.makedirs(os.path.dirname(os.path.abspath(out_md)), exist_ok=True)
    with open(out_md, "w") as f:
        f.write(to_markdown(res))
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2, default=float)
    return out_md, out_json


def main(argv=None):
    p = argparse.ArgumentParser(description="AUTOGOV-cal / REMO-cal: the registered 2024 analysis.")
    p.add_argument("--root", required=True, help="OUT_ROOT of the cal arms (holds runK/<universe>/<system>)")
    p.add_argument("--runs", nargs="+", default=None)
    p.add_argument("--universes", nargs="+", default=None)
    p.add_argument("--reference", default=None, help="campaign_2024: REMO/AUTOGOV cells when not rerun")
    p.add_argument("--out", default=None, help="markdown report (default ROOT/cal_analysis.md); .json next to it")
    args = p.parse_args(argv)
    res = analyze(args.root, runs=args.runs, universes=args.universes, reference=args.reference)
    md, js = write(res, args.out or os.path.join(args.root, "cal_analysis.md"))
    print(f"[analyze_cal] {HEADER}")
    print(f"[analyze_cal] {len(res['cells'])} cells used, {len(res['incomplete'])} not finished; "
          f"integrity {'OK' if res['integrity']['ok'] else 'FAIL'}")
    print(f"[analyze_cal] report: {md} ({js})")
    return res


if __name__ == "__main__":
    main()
