"""Step 0.2: fallback audit.

    python3 -m research.step0.fallback_audit --campaign C --out OUT

ReAct cells (target_allocations are percent, keyed by ticker):
  * REACT and QWEN: months whose target is exactly equal weight (largest minus
    smallest equity weight < 0.01 pp and CASH < 0.01 pp);
  * HARNESS: months whose target is within 0.5 pp L1 of react_apply(EW), the
    HARNESS script's own harness applied to the 100/N fallback, on that script's
    price snapshot (source yesharnessgpt; the ace snapshot if it is missing,
    which the output says).
ace cells: critic replies with parse_ok false, Solver equal-weight fallbacks
(pre_harness or any round allocation exactly 100/N), and truncated / unparsed
replies by role from the token sidecars.

Applies the 0.2 rule of research/step0/gates.md (REACT relabel at >= 90% EW
months; HARNESS described as partly H(EW) above 20%).
Writes OUT/0.2_fallbacks.json and OUT/0.2_fallbacks.md.
"""
import argparse
import collections
import os

from research.common import campaign as C
from research.common.harness_replay import react_apply
from research.step0.report import fnum, list_cells_safe, md_table, write_check

CHECK_ID = "0.2_fallbacks"
TITLE = "Fallback audit (REACT/QWEN equal weight, HARNESS = H(EW), ace parse failures)"
EW_SPREAD_PP = 0.01
EW_CASH_PP = 0.01
HEW_L1_PP = 0.5
REACT_RELABEL_SHARE = 0.90
HARNESS_SHARE = 0.20
SOLVER_EW_TOL_PP = 1e-4


def equity_ew(alloc, tickers):
    """(is_ew, spread_pp, cash_pp) by the 0.2 definition."""
    w = [float(alloc.get(t, 0.0)) for t in tickers]
    spread = max(w) - min(w) if w else 0.0
    cash = float(alloc.get("CASH", 0.0))
    return spread < EW_SPREAD_PP and cash < EW_CASH_PP, spread, cash


def _universe(cell, loaded, cache, notes):
    """Universe for a ReAct cell under its own snapshot, else the ace snapshot."""
    key = (cell.run, cell.universe, cell.price_source)
    if key in cache:
        return cache[key]
    try:
        u = C.universe_for_cell(cell, loaded=loaded)
        src = cell.price_source
    except FileNotFoundError as exc:
        start, end = C.cell_window(cell, loaded)
        tickers = cell.tickers or (loaded.get("summary") or {}).get("universe")
        frames = C.load_frames(os.path.join(cell.campaign_dir, "price_cache"), tickers, "ace", start, end)
        u = C.make_universe(tickers, frames)
        src = "ace (the " + cell.price_source + " snapshot is missing)"
        notes.append(f"{cell.run}/{cell.universe}/{cell.sysdir}: {str(exc).splitlines()[0]}; used the ace snapshot")
    cache[key] = (u, src)
    return cache[key]


def audit_react(cells, notes):
    rows, cache = [], {}
    for cell in cells:
        if cell.kind != "react":
            continue
        loaded = cell.load()
        rebs = loaded.get("rebalances")
        base = {"run": cell.run, "universe": cell.universe, "sysdir": cell.sysdir, "label": cell.label}
        if not rebs:
            rows.append({**base, "n_months": 0, "missing": "no results_raw.json or no rebalances"})
            continue
        tickers = cell.tickers or (loaded.get("summary") or {}).get("universe") or []
        tickers = [str(t).upper() for t in tickers]
        row = {**base, "n_months": len(rebs), "ew_dates": [], "hew_dates": [], "price_source": None,
               "max_spread_pp_ew": 0.0, "min_l1_pp": None}
        if cell.sysdir == "harness":
            try:
                u, src = _universe(cell, loaded, cache, notes)
            except (FileNotFoundError, KeyError, ValueError) as exc:
                row["missing"] = f"no price snapshot for H(EW): {str(exc).splitlines()[0]}"
                rows.append(row)
                continue
            row["price_source"] = src
            amap = dict(u.anon_map)
            assets = list(u.anon_universe)
            l1s = []
            for r in rebs:
                if not r.get("target_allocations"):
                    row.setdefault("months_without_target", []).append(r.get("date"))
                    continue
                target = C.to_anon({str(k).upper() if k != "CASH" else k: v
                                    for k, v in r["target_allocations"].items()}, amap)
                hew = react_apply(u, C.equal_weight(assets), r["date"])
                l1 = C.l1_pp(target, hew)
                l1s.append(l1)
                if l1 <= HEW_L1_PP:
                    row["hew_dates"].append(r["date"])
                if equity_ew(r["target_allocations"], tickers)[0]:
                    row["ew_dates"].append(r["date"])
            row["min_l1_pp"] = min(l1s) if l1s else None
            row["l1_pp"] = dict(zip([r["date"] for r in rebs if r.get("target_allocations")], l1s))
        else:
            for r in rebs:
                if not r.get("target_allocations"):
                    row.setdefault("months_without_target", []).append(r.get("date"))
                    continue
                alloc = {str(k).upper() if k != "CASH" else k: v for k, v in r["target_allocations"].items()}
                ew, spread, _ = equity_ew(alloc, tickers)
                if ew:
                    row["ew_dates"].append(r["date"])
                    row["max_spread_pp_ew"] = max(row["max_spread_pp_ew"], spread)
        row["n_ew"] = len(row["ew_dates"])
        row["n_hew"] = len(row["hew_dates"])
        rows.append(row)
    return rows


def audit_ace(cells):
    rows = []
    for cell in cells:
        if cell.kind != "ace":
            continue
        loaded = cell.load()
        decs = loaded.get("decisions")
        tok = loaded.get("tokens") or {}
        base = {"run": cell.run, "universe": cell.universe, "sysdir": cell.sysdir, "label": cell.label}
        if decs is None:
            rows.append({**base, "missing": "no decisions.jsonl", "by_role": tok.get("by_role") or {}})
            continue
        assets = list(((loaded.get("manifest") or {}).get("anon_map") or {}).values()) or \
            sorted({k for d in decs for k in (d.get("executed") or {}) if k != "CASH"})
        n_reviews = n_parse_fail = n_parse_unknown = n_props = n_ew_props = 0
        ew_dates, pre_ew_dates, fail_dates = [], [], []
        for d in decs:
            any_ew = False
            for rd in d.get("rounds") or []:
                alloc = rd.get("allocations")
                if alloc:
                    n_props += 1
                    if C.is_equal_weight(alloc, assets, SOLVER_EW_TOL_PP):
                        n_ew_props += 1
                        any_ew = True
                if rd.get("reviewed"):
                    n_reviews += 1
                    if "parse_ok" not in rd:
                        n_parse_unknown += 1
                    elif rd.get("parse_ok") is False:
                        n_parse_fail += 1
                        fail_dates.append(d["date"])
            pre = d.get("pre_harness")
            if pre:
                if not d.get("rounds"):
                    n_props += 1
                if C.is_equal_weight(pre, assets, SOLVER_EW_TOL_PP):
                    pre_ew_dates.append(d["date"])
                    if not d.get("rounds"):
                        n_ew_props += 1
                    any_ew = True
            if any_ew:
                ew_dates.append(d["date"])
        rows.append({**base, "n_decisions": len(decs), "n_reviews": n_reviews, "n_parse_fail": n_parse_fail,
                     "n_parse_unknown": n_parse_unknown, "parse_fail_dates": sorted(set(fail_dates)),
                     "n_proposals": n_props, "n_ew_proposals": n_ew_props, "solver_ew_decisions": ew_dates,
                     "pre_harness_ew_dates": pre_ew_dates, "by_role": tok.get("by_role") or {},
                     "tokens_sidecar": bool(tok)})
    return rows


def summarise(react_rows, ace_rows):
    def pooled(sysdir, key):
        """Cells that could not be checked (no results, no prices) are left out and counted."""
        rs = [r for r in react_rows if r["sysdir"] == sysdir and r.get("n_months") and not r.get("missing")]
        n = sum(r["n_months"] - len(r.get("months_without_target", [])) for r in rs)
        k = sum(r.get(key, 0) for r in rs)
        unchecked = sum(1 for r in react_rows if r["sysdir"] == sysdir and r.get("missing"))
        return {"cells": len(rs), "months": n, "count": k, "share": (k / n) if n else None,
                "cells_unchecked": unchecked}
    react = {s: {"ew": pooled(s, "n_ew"), "hew": pooled(s, "n_hew")} for s in ("react", "qwen", "harness")}
    by_universe = collections.defaultdict(dict)
    for r in react_rows:
        if not r.get("n_months") or r.get("missing"):
            continue
        key = "n_hew" if r["sysdir"] == "harness" else "n_ew"
        d = by_universe[r["universe"]].setdefault(r["sysdir"], [0, 0])
        d[0] += r.get(key, 0)
        d[1] += r["n_months"] - len(r.get("months_without_target", []))
    ace = collections.OrderedDict()
    for r in ace_rows:
        s = ace.setdefault(r["sysdir"], {"cells": 0, "decisions": 0, "reviews": 0, "parse_fail": 0,
                                         "parse_unknown": 0, "proposals": 0, "ew_proposals": 0,
                                         "ew_decisions": 0, "roles": {}})
        s["cells"] += 1
        s["decisions"] += r.get("n_decisions", 0)
        s["reviews"] += r.get("n_reviews", 0)
        s["parse_fail"] += r.get("n_parse_fail", 0)
        s["parse_unknown"] += r.get("n_parse_unknown", 0)
        s["proposals"] += r.get("n_proposals", 0)
        s["ew_proposals"] += r.get("n_ew_proposals", 0)
        s["ew_decisions"] += len(r.get("solver_ew_decisions", []))
        for role, c in (r.get("by_role") or {}).items():
            agg = s["roles"].setdefault(role, {"calls": 0, "truncated": 0, "unparsed": 0})
            for k in agg:
                agg[k] += int(c.get(k, 0) or 0)
    return react, {u: {s: {"count": v[0], "months": v[1], "share": v[0] / v[1] if v[1] else None}
                       for s, v in d.items()} for u, d in by_universe.items()}, ace


def decide(react):
    rs, hs = react["react"]["ew"], react["harness"]["hew"]
    outcome = {"react_ew_share": rs["share"], "react_ew_months": rs["count"], "react_months": rs["months"],
               "harness_hew_share": hs["share"], "harness_hew_months": hs["count"], "harness_months": hs["months"],
               "react_cells_unchecked": rs.get("cells_unchecked", 0),
               "harness_cells_unchecked": hs.get("cells_unchecked", 0)}
    parts = []
    if rs["months"]:
        if rs["share"] >= REACT_RELABEL_SHARE:
            parts.append(f"REACT is equal weight in {rs['count']}/{rs['months']} months "
                         f"({rs['share']:.1%} >= 90%): relabel the row \"REACT (parse fallback = EW)\" and report "
                         f"EW in its place")
        else:
            parts.append(f"REACT is equal weight in {rs['count']}/{rs['months']} months ({rs['share']:.1%} < 90%): "
                         f"keep the REACT label")
    else:
        parts.append("REACT rule not applicable: no readable REACT cells")
    if hs["months"]:
        if hs["share"] > HARNESS_SHARE:
            parts.append(f"HARNESS equals H(EW) within 0.5 pp in {hs['count']}/{hs['months']} months "
                         f"({hs['share']:.1%} > 20%): describe the HARNESS row as partly H(EW) and make BASE the "
                         f"primary comparison row")
        else:
            parts.append(f"HARNESS equals H(EW) within 0.5 pp in {hs['count']}/{hs['months']} months "
                         f"({hs['share']:.1%} <= 20%): HARNESS stays the comparison row")
    else:
        parts.append("HARNESS rule not applicable: no HARNESS cell could be checked")
    for name, p in (("REACT", rs), ("HARNESS", hs)):
        if p.get("cells_unchecked"):
            parts.append(f"{p['cells_unchecked']} {name} cell(s) could not be checked (missing results or prices; "
                         f"see the JSON) and are left out of the share")
    return outcome, "; ".join(parts) + "."


def markdown(react, by_uni, ace, react_rows, notes):
    lines = ["ReAct cells (pooled over runs and universes):", ""]
    rows = []
    for s, key, what in (("react", "ew", "exactly EW"), ("qwen", "ew", "exactly EW"),
                         ("harness", "hew", "H(EW) within 0.5 pp L1")):
        p = react[s][key]
        rows.append([C.SYSDIRS[s].label, what, p["cells"], f"{p['count']}/{p['months']}",
                     fnum(100 * p["share"], 1) + "%" if p["share"] is not None else "-"])
    lines += md_table(["row", "test", "cells", "months", "share"], rows)
    if by_uni:
        lines += ["", "By universe (fallback months / months):", ""]
        rows = [[u] + [f"{d[s]['count']}/{d[s]['months']}" if s in d else "-" for s in ("react", "qwen", "harness")]
                for u, d in by_uni.items()]
        lines += md_table(["universe", "REACT EW", "QWEN EW", "HARNESS H(EW)"], rows)
    srcs = sorted({r["price_source"] for r in react_rows if r.get("price_source")})
    if srcs:
        lines += ["", "H(EW) for HARNESS computed on price source: " + ", ".join(srcs) + "."]
    lines += ["", "ace cells (critic parse failures, Solver equal-weight fallbacks, replies by role):", ""]
    rows = []
    for s, v in ace.items():
        roles = ", ".join(f"{r} {c['calls']}/{c['truncated']}/{c['unparsed']}" for r, c in v["roles"].items())
        rows.append([C.SYSDIRS[s].label, v["cells"], v["decisions"],
                     f"{v['parse_fail']}/{v['reviews']}" + (f" ({v['parse_unknown']} unlogged)" if v["parse_unknown"]
                                                            else ""),
                     f"{v['ew_proposals']}/{v['proposals']}", v["ew_decisions"], roles or "-"])
    lines += md_table(["system", "cells", "decisions", "critic parse_ok=false / reviews", "EW proposals",
                       "decisions with an EW proposal", "role calls/truncated/unparsed"], rows)
    lines += ["", "An exactly-EW Solver proposal is the equal_weight fallback or a genuine 100/N answer; the logs "
                  "cannot tell them apart."]
    missing = [f"{r['run']}/{r['universe']}/{r['sysdir']}: {r['missing']}" for r in react_rows if r.get("missing")]
    for item in (missing + notes)[:8]:
        lines.append(f"- {item}")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    campaign = os.path.abspath(args.campaign)
    notes = []
    cells = list_cells_safe(campaign, notes)
    react_rows = audit_react(cells, notes)
    ace_rows = audit_ace(cells)
    react, by_uni, ace = summarise(react_rows, ace_rows)
    outcome, decision = decide(react)
    results = {"campaign": campaign, "thresholds": {"ew_spread_pp": EW_SPREAD_PP, "ew_cash_pp": EW_CASH_PP,
                                                    "hew_l1_pp": HEW_L1_PP, "solver_ew_tol_pp": SOLVER_EW_TOL_PP},
               "react_pooled": react, "react_by_universe": by_uni, "ace_by_system": ace,
               "react_cells": react_rows, "ace_cells": ace_rows, "notes": notes}
    write_check(args.out, CHECK_ID, TITLE, outcome, decision, results, markdown(react, by_uni, ace, react_rows, notes))
    print(f"[{CHECK_ID}] {decision}")


if __name__ == "__main__":
    main()
