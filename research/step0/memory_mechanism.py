"""Step 0.5: memory mechanism diagnostics.

    python3 -m research.step0.memory_mechanism --campaign C --out OUT [--boot 9999] [--perm 9999] [--seed 0]
        [--exclude_runs run1 ...] [--integrity OUT/0.1_integrity.json]

Writes OUT/0.5_memory.json and OUT/0.5_memory.md. Returns are one-month net
returns (decision to next decision, 15 bps on turnover from pre_weights) at
each cell's own state (research/step0/ladder.py, decision_rows). Runs follow
gates.md 0.1 as in ladder.py (select_runs): flagged runs are dropped for the
variant shown alongside. memlog (a rerun of HARNESS+MEMORY) is pooled only in a
(run, universe) without memory data.

(i) Memory-gap decomposition, PATH LEVEL, per (run, universe, month), for each
    memory system m and its twin t (research.common.campaign.TWINS; the first
    twin present is used for the pooled shares). With e = equity share of the
    executed weights, s = return of the equity sleeve (sum_a x_a r_a / sum_a x_a)
    and fee = e*s - r (gross minus net, the whole cost of turnover):
        gap = r_m - r_t = (e_m - e_t) s_t + e_m (s_m - s_t) - (fee_m - fee_t)
                          exposure          selection          cost
    The identity is exact. Pooled share = sum of a component / sum of gaps.
(ii) ADAP first exposure: per ADAP cell the first decision with
    governance.n_visible > 0; ADAP minus DEBATER+STOP before and after it.
(iii) Month-1 placebo: at the first decision every system holds the same
    equal-weight state, so memory_only's month-1 proposal (it saw the "memory is
    empty" line) is compared with the round-1 month-1 proposals of BASE and
    HARNESS+DEBATER (L1 distance; return of each through the harness). n =
    universes x runs, one month. HARNESS+DEBATER vs DEBATER+STOP (identical
    prompts) is the reference.
(iv) Critic statistics per system: accept rate (verdict accept and parse_ok),
    direction mix over parsed replies (a reply that fails to parse defaults to
    well_calibrated in agents.py, so it is counted separately), lessons per
    review, share of feedback citing a bullet id (regex \\[[a-z]{1,3}-\\d{5}\\]),
    a numeric threshold (a comparison word or sign, an optional article, then a
    number that is not an SMA length or a time span) or a metric value (a
    screener field quoted with a number); critic saw memory (DUAL, REMO,
    AUTOGOV: yes; ADAP: when governance.n_visible > 0; HARNESS+DEBATER,
    DEBATER+STOP: no) and a 2x2 Fisher exact test of accepts vs memory seen.
    The text is rounds[].feedback_full when logged, else rounds[].feedback, which
    the 2024 accounting.py cut to 300 characters; the field used and the share
    of reviews exactly 300 characters long are reported.
(v) Solver truncations by system: by_role.solver.truncated / calls from the
    tokens sidecars (decision records when a sidecar is missing).
(vi) ADAP confirmation rate (n_confirmed / n_staged_graded, decisions with
    n_staged_graded > 0) vs the equal-weight return of the graded month (the
    previous decision's close to the realized prices the Reflector used:
    info_date of this decision). Spearman r with a month-block permutation p.
"""
import argparse
import collections
import datetime
import re
import sys

import numpy as np
import pandas as pd

from research.common import campaign as C
from research.common import stats as S
from research.step0 import ladder as L

CHECK_ID = "0.5_memory"
TITLE = "Memory mechanism: gap decomposition, exposure, placebo, critic, truncation, confirmation"

# The decision rules are quoted from research/step0/gates.md (heading 0.5_memory) by
# research.step0.report.write_check.

BULLET_ID_RE = re.compile(r"\[[a-z]{1,3}-\d{5}\]")
# a comparison word or sign, an optional article, then a number that is not an SMA length or a time span
# ("1M-Vol above 35%", "exceeds the 35% threshold"; not "above 200d-SMA", not "over 3 months")
THRESHOLD_RE = re.compile(
    r"(?:[<>]=?|[≤≥]|\b(?:above|below|over|under|exceeds?|exceeding|exceeded|greater than|more than|less than|"
    r"at least|at most|beyond|higher than|lower than)\b)\s*(?:(?:the|a|an)\s+)?[-+−]?\$?\d+(?:\.\d+)?(?!\d)"
    r"(?!\s*-?\s*(?:d|day|days|week|weeks|month|months|year|years|bps|bp)\b)\s*%?", re.IGNORECASE)
# a screener metric quoted with its value ("6M-Mom is -8%", "1M-Vol of 45%", "6M-Mom=12.3%")
METRIC_VALUE_RE = re.compile(
    r"(?:\b(?:1M|6M)-?(?:Mom|Vol)\b|\b(?:20|50|200)d-?SMA\b)\s*(?:\(\s*)?(?:(?:is|was|of|at|=|:|near|around|"
    r"reads|reading|stands at|sits at)\s*)?[-+−]?\$?\d+(?:\.\d+)?", re.IGNORECASE)
LOGGED_FEEDBACK_CHARS = 300  # accounting.py keeps rounds[].feedback to 300 characters (feedback_full is newer)
CRITIC_SYSDIRS = ("debater", "debater_stop", "dual", "remo", "autogov", "adap")
SAW_MEMORY = {"dual": True, "remo": True, "autogov": True, "debater": False, "debater_stop": False}


# ---------------------------------------------------------------------------
# (i) decomposition
# ---------------------------------------------------------------------------

def _components(row):
    assets = list(row["rets"])
    x = row["executed"]
    e = L.equity_share(x, assets)
    s = L.equity_return(x, row["rets"])
    r = row["r_exec"]
    return e, s, r, e * s - r


def decomposition(camp, B, seed):
    present = {c.sysdir for c in camp.cells}
    pairs, pooled = {}, []
    for m in L.MEMORY_SYSDIRS:
        if m not in present:
            continue
        first = True
        for t in L.twins_for(m):
            if t not in present:
                continue
            recs = []
            for cm in camp.cells_of(m):
                ct = camp.find(cm.run, cm.universe, t)
                if ct is None:
                    continue
                for _, a, b in L.paired(camp.rows(cm), camp.rows(ct)):
                    em, sm, rm, fm = _components(a)
                    et, stt, rt, ft = _components(b)
                    recs.append({"run": a["run"], "universe": a["universe"], "date": a["date"],
                                 "month": a["month"], "gap": rm - rt, "exposure": (em - et) * stt,
                                 "selection": em * (sm - stt), "cost": -(fm - ft), "e_m": em, "e_t": et})
            if not recs:
                continue
            df = pd.DataFrame(recs)
            bad = ~np.isfinite(df[["gap", "exposure", "selection", "cost"]].to_numpy(dtype=float)).all(axis=1)
            df = df[~bad]  # a missing price gives NaN; research.common.stats refuses it, so drop and count
            if not len(df):
                continue
            resid = (df["exposure"] + df["selection"] + df["cost"] - df["gap"]).abs().max()
            tot = df[["gap", "exposure", "selection", "cost"]].sum()
            pairs[f"{m}-{t}"] = {
                "n": int(len(df)), "n_dropped_nonfinite": int(bad.sum()), "max_identity_error": float(resid),
                "mean_pp": {k: L.ci_mean(df[k].to_numpy(), df["month"].tolist(), B, seed, 100.0)
                            for k in ("gap", "exposure", "selection", "cost")},
                "share_of_gap": {k: (float(tot[k] / tot["gap"]) if tot["gap"] != 0 else None)
                                 for k in ("exposure", "selection", "cost")},
                "mean_equity_share": {"memory": float(df["e_m"].mean()), "twin": float(df["e_t"].mean())},
                "first_twin": first,
                "by_universe_gap_pp": {u: float(g["gap"].mean() * 100.0) for u, g in df.groupby("universe")},
            }
            if first:
                pooled.append(df.assign(pair=f"{m}-{t}", sysdir=m))
            first = False
    out = {"pairs": pairs, "pooled": None,
           "pooling": "every memory system against its first twin present; memlog (a rerun of HARNESS+MEMORY) only "
                      "in a (run, universe) without memory data"}
    if pooled:
        df = pd.concat(pooled, ignore_index=True)
        have = set(map(tuple, df[["sysdir", "run", "universe"]].drop_duplicates().to_numpy().tolist()))
        df = df[[L.pooled_in(m, r, u, have) for m, r, u in zip(df["sysdir"], df["run"], df["universe"])]]
    if pooled and len(df):
        tot = df[["gap", "exposure", "selection", "cost"]].sum()
        out["pooled"] = {
            "pairs": sorted(df["pair"].unique().tolist()), "n": int(len(df)),
            "sum_pp": {k: float(tot[k] * 100.0) for k in ("gap", "exposure", "selection", "cost")},
            "share_of_gap": {k: (float(tot[k] / tot["gap"]) if tot["gap"] != 0 else None)
                             for k in ("exposure", "selection", "cost")},
            "mean_gap": L.ci_mean(df["gap"].to_numpy(), df["month"].tolist(), B, seed, 100.0)}
    return out


def decomposition_gate(dec):
    p = dec.get("pooled")
    if not p:
        return {}, "not applicable: no memory system with a twin present"
    share = p["share_of_gap"]["exposure"]
    outcome = {"pooled_gap_sum_pp": p["sum_pp"]["gap"], "exposure_share": share,
               "selection_share": p["share_of_gap"]["selection"], "cost_share": p["share_of_gap"]["cost"],
               "pairs": p["pairs"]}
    literal = ("describe memory's loss as mainly de-risking (exposure share > 50%)" if share is not None and share > 0.5
               else "describe memory's loss as selection (exposure share <= 50%)")
    outcome["rule_read_literally"] = literal
    if p["sum_pp"]["gap"] >= 0:
        # gates.md has no branch for a non-negative gap; the literal reading is reported next to it
        return outcome, ("not applicable: the pooled memory gap is not negative, so there is no loss to describe "
                         f"(read literally, the rule would say: {literal})")
    return outcome, literal


# ---------------------------------------------------------------------------
# (ii) ADAP first exposure
# ---------------------------------------------------------------------------

def adap_first_exposure(camp, B, seed):
    cells, recs = [], []
    for ca in camp.cells_of("adap"):
        cd = camp.find(ca.run, ca.universe, "debater_stop")
        rows = camp.rows(ca)
        if not rows:
            continue
        first = next((r["date"] for r in rows
                      if ((r["rec"].get("governance") or {}).get("n_visible") or 0) > 0), None)
        entry = {"cell": f"{ca.run}/{ca.universe}", "first_visible": first, "n_before": 0, "n_after": 0}
        if cd is None or not camp.rows(cd):
            entry["note"] = "no DEBATER+STOP twin"
            cells.append(entry)
            continue
        l1_before = []
        for _, a, b in L.paired(rows, camp.rows(cd)):
            after = first is not None and a["date"] >= first
            recs.append({"cell": entry["cell"], "month": a["month"], "after": int(after),
                         "d": a["r_exec"] - b["r_exec"]})
            if not after:
                l1_before.append(C.l1_pp(a["executed"], b["executed"]))
        sub = [r for r in recs if r["cell"] == entry["cell"]]
        bef = [r["d"] for r in sub if not r["after"]]
        aft = [r["d"] for r in sub if r["after"]]
        entry.update(n_before=len(bef), n_after=len(aft),
                     mean_before_pp=float(np.mean(bef) * 100.0) if bef else None,
                     mean_after_pp=float(np.mean(aft) * 100.0) if aft else None,
                     max_l1_executed_before_pp=max(l1_before) if l1_before else None,
                     identical_before=bool(l1_before) and max(l1_before) < 1e-6)
        cells.append(entry)
    out = {"cells": cells, "n_cells": len(cells),
           "n_cells_never_visible": sum(1 for c in cells if c["first_visible"] is None)}
    if recs:
        df = pd.DataFrame(recs)
        bad = ~np.isfinite(df["d"].to_numpy(dtype=float))
        if bad.any():  # research.common.stats refuses non-finite values: drop and count them
            out["n_dropped_nonfinite"] = int(bad.sum())
            df = df[~bad]
        for name, g in (("before", df[df["after"] == 0]), ("after", df[df["after"] == 1])):
            out[f"mean_{name}"] = L.ci_mean(g["d"].to_numpy(), g["month"].tolist(), B, seed, 100.0)
        if df["after"].nunique() == 2 and df["month"].nunique() >= 2:
            X = pd.DataFrame({"const": 1.0, "after": df["after"].astype(float)})
            r = S.wild_cluster_bootstrap_coef(df["d"].to_numpy() * 100.0, X, df["month"].tolist(), "after", B=B,
                                              seed=seed)
            out["after_minus_before"] = {"coef_pp": r["coef"], "se": r["se"], "t": r["t"], "p": r["p_two"],
                                         "ci95": list(r["ci95"]), "n": r["n"], "n_clusters": r["n_clusters"]}
    return out


# ---------------------------------------------------------------------------
# (iii) month-1 placebo
# ---------------------------------------------------------------------------

def month1_placebo(camp, B, seed):
    comparisons = {"memory-base": ("memory", "base"), "memory-debater": ("memory", "debater"),
                   "reference debater-debater_stop": ("debater", "debater_stop")}
    out = {"n_note": "n = universes x runs; all at the first decision month, so the units are (run, universe)"}
    empty_seen = []
    for name, (a, b) in comparisons.items():
        recs = []
        for ca in camp.cells_of(a):
            cb = camp.find(ca.run, ca.universe, b)
            ra, rb = camp.rows(ca), camp.rows(cb) if cb else []
            if not ra or not rb or ra[0]["date"] != rb[0]["date"]:
                continue
            x, y = ra[0], rb[0]
            if x["p1"] is None or y["p1"] is None:
                continue
            hc = camp.harness(x["u"])
            hx = hc.apply(x["p1"], x["date"], params=x["params"])
            hy = hc.apply(y["p1"], y["date"], params=y["params"])
            same_state = C.l1_pp(x["pre"], y["pre"]) < 1e-6
            recs.append({"unit": f"{ca.run}/{ca.universe}", "l1_pp": C.l1_pp(x["p1"], y["p1"]),
                         "d": L.net(hx, x["pre"], x["rets"]) - L.net(hy, x["pre"], x["rets"]),
                         "same_state": same_state})
        if not recs:
            out[name] = {"n": 0, "note": f"no ({a}, {b}) cells with a month-1 proposal"}
            continue
        df = pd.DataFrame(recs)
        df = df[np.isfinite(df["d"].to_numpy(dtype=float))]  # ci_mean drops these too; keep the counts consistent
        out[name] = {"n": int(len(df)), "n_dropped_nonfinite": len(recs) - int(len(df)),
                     "mean_l1_pp": float(df["l1_pp"].mean()) if len(df) else None,
                     "max_l1_pp": float(df["l1_pp"].max()) if len(df) else None,
                     "n_identical": int((df["l1_pp"] < 1e-6).sum()),
                     "return_diff_pp": L.ci_mean(df["d"].to_numpy(), df["unit"].tolist(), B, seed, 100.0),
                     "all_same_state": bool(df["same_state"].all())}
    for cell in camp.cells_of("memory"):  # the month-1 playbook text, where the cell logged it
        rows = camp.rows(cell)
        snap = rows[0]["rec"].get("playbook_snapshot") if rows else None
        if snap is not None:
            empty_seen.append("empty" in snap.lower())
    out["memory_month1_saw_empty_line"] = {"n_logged": len(empty_seen), "n_with_empty_line": int(sum(empty_seen))}
    return out


# ---------------------------------------------------------------------------
# (iv) critic statistics
# ---------------------------------------------------------------------------

def _saw_memory(sysdir, rec):
    if sysdir == "adap":
        return ((rec.get("governance") or {}).get("n_visible") or 0) > 0
    return SAW_MEMORY.get(sysdir)


def critic_stats(camp):
    per, table = {}, {"saw": [0, 0], "not": [0, 0]}  # [accepts, non-accepts]
    for sysdir in CRITIC_SYSDIRS:
        reviews = []
        for cell in camp.cells_of(sysdir):
            if not camp.usable(cell, prices=False):
                continue
            loaded = camp.load(cell)
            for rec in (loaded or {}).get("decisions") or []:
                saw = _saw_memory(sysdir, rec)
                for rd in rec.get("rounds") or []:
                    if not rd.get("reviewed", "verdict" in rd):
                        continue
                    full = rd.get("feedback_full")
                    text = str(full if full is not None else rd.get("feedback") or "")
                    accept = str(rd.get("verdict") or "").strip().lower() == "accept" and rd.get("parse_ok") is True
                    reviews.append({"accept": accept, "parse_ok": rd.get("parse_ok") is True,
                                    "direction": rd.get("direction") or "none",
                                    "n_lessons": int(rd.get("n_lessons") or 0),
                                    "cites_id": bool(BULLET_ID_RE.search(text)),
                                    "cites_threshold": bool(THRESHOLD_RE.search(text)),
                                    "cites_value": bool(METRIC_VALUE_RE.search(text)), "saw": saw,
                                    "round": rd.get("round"), "full": full is not None,
                                    "maybe_cut": full is None and len(text) == LOGGED_FEEDBACK_CHARS})
        if not reviews:
            continue
        df = pd.DataFrame(reviews)
        ok = df[df["parse_ok"]]
        # a reply that failed to parse gets direction "well_calibrated" by default (agents.py): excluded
        dirs = collections.Counter(ok["direction"])
        n_full = int(df["full"].sum())
        per[sysdir] = {
            "n_reviews": int(len(df)), "n_accepts": int(df["accept"].sum()),
            "accept_rate": float(df["accept"].mean()), "parse_ok_rate": float(df["parse_ok"].mean()),
            "n_parse_failures": int((~df["parse_ok"]).sum()),
            "round1_accept_rate": float(df[df["round"] == 1]["accept"].mean()) if (df["round"] == 1).any() else None,
            "direction_mix": {k: v / len(ok) for k, v in sorted(dirs.items())},
            "direction_mix_over": "reviews with parse_ok (parse failures default to well_calibrated)",
            "lessons_per_review": float(df["n_lessons"].mean()),
            "share_citing_bullet_id": float(df["cites_id"].mean()),
            "share_citing_threshold": float(df["cites_threshold"].mean()),
            "share_citing_metric_value": float(df["cites_value"].mean()),
            "share_citing_any": float((df["cites_id"] | df["cites_threshold"] | df["cites_value"]).mean()),
            "feedback_field": ("feedback_full" if n_full == len(df) else "feedback (first 300 characters)"
                               if n_full == 0 else f"mixed: feedback_full in {n_full} of {len(df)}"),
            "share_feedback_possibly_truncated": float(df["maybe_cut"].mean()),
            "n_reviews_saw_memory": int((df["saw"] == True).sum()),  # noqa: E712
        }
        for saw, g in df.groupby("saw"):
            key = "saw" if saw else "not"
            table[key][0] += int(g["accept"].sum())
            table[key][1] += int((~g["accept"]).sum())
    tab = [table["saw"], table["not"]]
    fisher = None
    if sum(map(sum, tab)) > 0:
        odds, p = S.fisher_exact_2x2(tab)
        _, p_g = S.fisher_exact_2x2(tab, "greater")
        fisher = {"table": {"saw_memory": {"accept": tab[0][0], "not_accept": tab[0][1]},
                            "no_memory": {"accept": tab[1][0], "not_accept": tab[1][1]}},
                  "odds_ratio": odds, "p_two_sided": p, "p_greater": p_g}
    return {"by_system": per, "fisher_accepts_vs_memory_seen": fisher,
            "classification": "critic saw memory: dual, remo, autogov yes; adap when governance.n_visible > 0; "
                              "debater, debater_stop no",
            "citations": "bullet id: [xx-00000]; threshold: a comparison word or sign before a number that is not an "
                         "SMA length or time span; metric value: a screener field quoted with a number. The 2024 logs "
                         "keep only the first 300 characters of each feedback (feedback_field), so citations later "
                         "in a long reply are missed (share_feedback_possibly_truncated)"}


# ---------------------------------------------------------------------------
# (v) Solver truncations
# ---------------------------------------------------------------------------

def truncations(camp):
    by_sys, cells = {}, []
    for cell in camp.cells:
        if cell.kind != "ace" or not camp.usable(cell, prices=False):
            continue
        loaded = camp.load(cell) or {}
        tok = loaded.get("tokens")
        source = "tokens sidecar"
        roles = (tok or {}).get("by_role")
        if not roles:
            source = "decision records"
            roles = {}
            for rec in loaded.get("decisions") or []:
                for role, v in ((rec.get("tokens") or {}).get("by_role") or {}).items():
                    agg = roles.setdefault(role, {"calls": 0, "truncated": 0})
                    agg["calls"] += int(v.get("calls") or 0)
                    agg["truncated"] += int(v.get("truncated") or 0)
            if not roles:
                camp.note(f"{cell.run}/{cell.universe}/{cell.sysdir}: no token counts")
                continue
        for role, v in roles.items():
            agg = by_sys.setdefault(cell.sysdir, {}).setdefault(role, {"calls": 0, "truncated": 0})
            agg["calls"] += int(v.get("calls") or 0)
            agg["truncated"] += int(v.get("truncated") or 0)
        sv = roles.get("solver") or {}
        if int(sv.get("truncated") or 0):
            cells.append({"cell": f"{cell.run}/{cell.universe}/{cell.sysdir}", "truncated": int(sv["truncated"]),
                          "calls": int(sv.get("calls") or 0), "source": source})
    for roles in by_sys.values():
        for v in roles.values():
            v["rate"] = v["truncated"] / v["calls"] if v["calls"] else None
    solver = {s: r.get("solver", {}).get("rate") for s, r in by_sys.items()}
    return {"by_system": by_sys, "solver_rate": solver, "cells_with_solver_truncation": cells}


def truncation_gate(tr):
    rates = {s: r for s, r in tr["solver_rate"].items() if r is not None}
    if not rates:
        return {}, "not applicable: no Solver token counts"
    worst = max(rates, key=rates.get)
    outcome = {"solver_truncation_rate": rates, "max_arm": worst, "max_rate": rates[worst]}
    if rates[worst] > 0.01:
        return outcome, "raise the Solver's max_tokens uniformly for every arm in new runs"
    return outcome, "keep the Solver's max_tokens (no arm above 1%)"


# ---------------------------------------------------------------------------
# (vi) ADAP confirmation rate vs the graded month's EW return
# ---------------------------------------------------------------------------

def confirmation(camp, n_perm, seed):
    recs, table, n_dropped = [], {}, 0
    for cell in camp.cells_of("adap"):
        rows = camp.rows(cell)
        for k, r in enumerate(rows):
            u = r["u"]
            if k == 0:
                continue
            prev = rows[k - 1]
            realized = u.info_date(r["date"]) if hasattr(u, "info_date") else r["date"]
            ew = float(np.mean(list(camp.returns(u, prev["date"], realized).values())))
            if not np.isfinite(ew):  # a missing price: leave the month out (counted below)
                n_dropped += 1
                continue
            table[(cell.universe, prev["month"])] = ew * 100.0
            gov = r["rec"].get("governance") or {}
            graded = int(gov.get("n_staged_graded") or 0)
            if graded > 0:
                recs.append({"cell": f"{cell.run}/{cell.universe}", "universe": cell.universe,
                             "graded_month": prev["month"], "rate": int(gov.get("n_confirmed") or 0) / graded,
                             "n_staged_graded": graded, "ew_return_pp": ew * 100.0})
    out = {"n_decisions": len(recs), "rows": recs, "n_dropped_nonfinite": n_dropped}
    if recs:
        df = pd.DataFrame(recs)
        res = L.month_block_perm_corr(df["rate"].to_numpy(), df["universe"].tolist(), df["graded_month"].tolist(),
                                      table, n_perm=n_perm, seed=seed)
        out["spearman"] = res
        out["mean_rate"] = float(df["rate"].mean())
        up, down = df[df["ew_return_pp"] > 0], df[df["ew_return_pp"] <= 0]
        out["mean_rate_up_months"] = float(up["rate"].mean()) if len(up) else None
        out["mean_rate_down_months"] = float(down["rate"].mean()) if len(down) else None
    return out


def confirmation_gate(conf):
    sp = conf.get("spearman") or {}
    if sp.get("r") is None:
        return {"n": conf.get("n_decisions", 0)}, ("not applicable: too few ADAP decisions with graded candidates "
                                                   "or no variation")
    outcome = {"spearman_r": sp["r"], "p_month_block_two_sided": sp["p_two"], "n": sp["n"],
               "n_months": sp["n_months"]}
    if sp["r"] > 0.3 and sp["p_two"] < 0.05:
        return outcome, "report it as the real-data evidence that motivates Study 2"
    return outcome, "do not report it as motivating evidence (r <= 0.3 or month-block p >= 0.05)"


# ---------------------------------------------------------------------------

def analyse(camp, boot=9999, n_perm=9999, seed=0):
    """The 0.5 analysis on camp: {outcome, decisions, decision, results}."""
    dec = decomposition(camp, boot, seed)
    dg_out, dg_dec = decomposition_gate(dec)
    adap = adap_first_exposure(camp, boot, seed)
    placebo = month1_placebo(camp, boot, seed)
    critic = critic_stats(camp)
    trunc = truncations(camp)
    tg_out, tg_dec = truncation_gate(trunc)
    conf = confirmation(camp, n_perm, seed)
    cg_out, cg_dec = confirmation_gate(conf)
    outcome = {"decomposition": dg_out, "confirmation": cg_out, "truncation": tg_out}
    decisions = {"decomposition": dg_dec, "confirmation": cg_dec, "truncation": tg_dec}
    decision = f"Decomposition: {dg_dec}. Confirmation: {cg_dec}. Truncation: {tg_dec}."
    results = {"units": "pp per month; returns net of 15 bps on turnover, at each cell's own state",
               "runs": list(camp.runs), "decisions": decisions, "decomposition": dec, "adap_first_exposure": adap,
               "month1_placebo": placebo, "critic": critic, "truncations": trunc, "confirmation": conf,
               "boot": boot, "n_perm": n_perm, "seed": seed}
    return {"outcome": outcome, "decisions": decisions, "decision": decision, "results": results}


def run(campaign, out, boot=9999, n_perm=9999, seed=0, exclude_runs=None, integrity=None):
    """0.5 on campaign; runs chosen by ladder.select_runs (gates.md 0.1)."""
    cid = CHECK_ID + L.variant_suffix(exclude_runs)
    base = L.Campaign(campaign)
    sel = L.select_runs(base, out, exclude_runs, integrity)
    prim = analyse(base.subset(sel["primary"]), boot, n_perm, seed)
    alt = analyse(base.subset(sel["alongside"]), boot, n_perm, seed) if sel["alongside"] else None
    outcome, decision, results = L.combine_variants(prim, alt, sel)
    if alt is not None:
        results["alongside"]["confirmation"] = {k: v for k, v in alt["results"]["confirmation"].items() if k != "rows"}
    results.update(missing=base.missing, campaign=base.dir,
                   generated_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    gate = {"rule": L.gate_rule(cid), "outcome": outcome, "decision": decision}
    L.write_check(out, cid, TITLE + (f" (excluding {', '.join(sorted(exclude_runs))})" if exclude_runs else ""),
                  outcome, decision, results, _markdown(gate, results, sel))
    return {"check": cid, "gate": gate, "results": results}


def _ci(v):
    return f"{L.fmt(v.get('mean'))} [{L.fmt(v['ci95'][0])}, {L.fmt(v['ci95'][1])}]" if v else "-"


def _markdown(gate, res, sel):
    f = L.fmt
    out = ["Units: pp per month, path level (each system at its own states), "
           "95% CIs month-clustered.", L.runs_md(sel, gate["outcome"])]
    if res["missing"]:
        out.append(f"Missing ({len(res['missing'])}): " + "; ".join(res["missing"][:4])
                   + (" ..." if len(res["missing"]) > 4 else ""))
    out += ["", "## (i) Memory gap = exposure + selection + cost"]
    rows = [[k, _ci(v["mean_pp"]["gap"]), f(v["mean_pp"]["exposure"]["mean"]), f(v["mean_pp"]["selection"]["mean"]),
             f(v["mean_pp"]["cost"]["mean"]), f(v["share_of_gap"]["exposure"]), v["n"]]
            for k, v in res["decomposition"]["pairs"].items()]
    out += L.md_table(["pair", "gap [CI]", "exposure", "selection", "cost", "exposure share", "n"], rows)
    p = res["decomposition"].get("pooled")
    if p:
        out.append(f"Pooled ({', '.join(p['pairs'])}): exposure share {f(p['share_of_gap']['exposure'])}, "
                   f"selection {f(p['share_of_gap']['selection'])}, cost {f(p['share_of_gap']['cost'])}.")
    a = res["adap_first_exposure"]
    out += ["", f"## (ii) ADAP first exposure ({a['n_cells']} cells, {a['n_cells_never_visible']} never visible)"]
    out.append(f"ADAP - DEBATER+STOP before: {_ci(a.get('mean_before'))}; after: {_ci(a.get('mean_after'))}.")
    if a.get("after_minus_before"):
        amb = a["after_minus_before"]
        out.append(f"After minus before: {f(amb['coef_pp'])} [{f(amb['ci95'][0])}, {f(amb['ci95'][1])}], "
                   f"p = {f(amb['p'], 3)}.")
    n_ident = sum(1 for c in a["cells"] if c.get("identical_before"))
    out.append(f"Cells with identical executed weights before first exposure: {n_ident} of {a['n_cells']}.")
    out += ["", "## (iii) Month-1 placebo (n = universes x runs, one month)"]
    rows = []
    for k, v in res["month1_placebo"].items():
        if isinstance(v, dict) and "n" in v and v["n"]:
            rows.append([k, v["n"], f(v["mean_l1_pp"]), v["n_identical"], _ci(v["return_diff_pp"])])
    out += L.md_table(["comparison", "n", "mean L1 pp", "identical", "return diff pp [CI]"], rows)
    out += ["", "## (iv) Critic (directions over parsed replies; citations in the logged feedback text)"]
    rows = [[C.SYSDIRS[s].label, v["n_reviews"], v["n_accepts"], f(v["accept_rate"] * 100, 1), v["n_parse_failures"],
             f(v["lessons_per_review"]), f(v["share_citing_bullet_id"] * 100, 0),
             f(v["share_citing_threshold"] * 100, 0), f(v["share_citing_metric_value"] * 100, 0),
             ", ".join(f"{d[:4]} {f(x * 100, 0)}" for d, x in v["direction_mix"].items())]
            for s, v in res["critic"]["by_system"].items()]
    out += L.md_table(["system", "reviews", "accepts", "accept %", "parse fail", "lessons/review", "cites id %",
                       "cites threshold %", "cites value %", "directions %"], rows)
    fields = {v["feedback_field"] for v in res["critic"]["by_system"].values()}
    cut = max((v["share_feedback_possibly_truncated"] for v in res["critic"]["by_system"].values()), default=0.0)
    if fields:
        out.append(f"Feedback text read: {'; '.join(sorted(fields))}; up to {f(cut * 100, 0)}% of a system's "
                   "reviews are exactly 300 characters (possibly cut).")
    fz = res["critic"]["fisher_accepts_vs_memory_seen"]
    if fz:
        t = fz["table"]
        out.append(f"Fisher: accepts {t['saw_memory']['accept']}/{t['saw_memory']['accept'] + t['saw_memory']['not_accept']}"
                   f" when the critic saw memory vs {t['no_memory']['accept']}/"
                   f"{t['no_memory']['accept'] + t['no_memory']['not_accept']} without; p = {f(fz['p_two_sided'], 4)}.")
    out += ["", "## (v) Solver truncations"]
    tr = res["truncations"]
    out += L.md_table(["system", "solver calls", "truncated", "rate %"],
                      [[C.SYSDIRS[s].label, r.get("solver", {}).get("calls", 0), r.get("solver", {}).get("truncated", 0),
                        f((r.get("solver", {}).get("rate") or 0) * 100, 2)] for s, r in tr["by_system"].items()])
    c = res["confirmation"]
    sp = c.get("spearman") or {}
    out += ["", "## (vi) ADAP confirmation rate vs graded month's EW return",
            f"n = {c['n_decisions']}; Spearman r = {f(sp.get('r'), 3)}, month-block p = {f(sp.get('p_two'), 4)} "
            f"({sp.get('n_months', 0)} months); mean rate up months {f(c.get('mean_rate_up_months'))}, down months "
            f"{f(c.get('mean_rate_down_months'))}."]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=TITLE)
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=9999)
    ap.add_argument("--perm", type=int, default=9999)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude_runs", nargs="*", default=[],
                    help="leave these runs out (check id gets _excl_<runs>); without it the runs follow 0.1's verdicts")
    ap.add_argument("--integrity", default=None, help="0.1_integrity.json to read (default: OUT/0.1_integrity.json)")
    args = ap.parse_args(argv)
    res = run(args.campaign, args.out, boot=args.boot, n_perm=args.perm, seed=args.seed,
              exclude_runs=tuple(args.exclude_runs), integrity=args.integrity)
    print(f"[{res['check']}] {res['gate']['decision']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
