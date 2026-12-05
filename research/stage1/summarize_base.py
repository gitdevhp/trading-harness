"""BASE on 2024 next to the campaign's HARNESS row, and gate stage1_base (Stage 1).

    python3 -m research.stage1.summarize_base --stage1 OUT_ROOT --campaign CAMPAIGN
        [--runs run1 ...] [--universes mag7 ...] [--out FILE.md]

BASE is run_monthly --systems baseline (the in-codebase Solver plus the ace
ConvictionHarness, no debate, no memory), in OUT_ROOT/<run>/<universe>/base
(run_stage1.sh JOB=base). HARNESS is the campaign's ReAct/yesharnessgpt.py
cell CAMPAIGN/<run>/<universe>/harness. For every requested (run, universe)
both rows get total return, annualised volatility, Sharpe and max drawdown
with the definitions of ace_harness.make_table (compare_results), plus BASE
minus HARNESS. Then the mean over universes per run (only universes where
both cells exist, so both means cover the same cells) and over all runs.

The requested pairs are compare_memlog.expected_grid: --runs x --universes
(without them, every campaign run and every universe of its ASSET_ORDER). A
requested pair without a BASE directory is a row with status missing.

Gate stage1_base (research/step0/gates.md, quoted in the report) is computed
exactly as registered: over the n requested (run, universe) cells,
    d_i = TR(BASE) - TR(HARNESS),  p_i = TR(HARNESS+DEBATER) - TR(DEBATER+STOP)
(total return in pp, make_table.raw_metrics; HARNESS+DEBATER and DEBATER+STOP
are the campaign's debater and debater_stop cells), BASE is within the noise
of HARNESS when |mean(d)| <= 1.96 x SD(p, ddof=1) / sqrt(n). The outcome is
"undetermined" when any requested cell lacks one of the four finished cells,
or n < 2. It is reported for every requested run and, when run1 is among
them with other runs, for the runs without run1 as well: gate 0.1_integrity
(Step 0 report) says which of the two sets is the 2024 inference set.

Numbers only: apart from what the registered rule says, the script makes no
claim about the rows.

Writes FILE.md and FILE.json (default OUT_ROOT/base_summary.md).
"""
import argparse
import json
import math
import os

import numpy as np

from ace_harness import make_table
from research.common import campaign as C
from research.stage1.compare_memlog import expected_grid, run_key
from research.stage1.determinism_compare import gate_rule

METRICS = (("total_return_pct", "TotalRet%"), ("ann_vol_pct", "AnnVol%"), ("sharpe", "Sharpe"),
           ("max_drawdown_pct", "MaxDD%"))
GATE_ID = "stage1_base"
GATE_Z = 1.96
PLACEBO_SYSDIRS = ("debater", "debater_stop")  # HARNESS+DEBATER and DEBATER+STOP: identical decision logic
DECISIONS = {
    "within_noise": "BASE is within the noise of HARNESS: both rows stay.",
    "outside_noise": ("BASE is not within the noise of HARNESS: BASE becomes the comparison row, and the part of "
                      "paper 1's \"every HARNESS+ system is below HARNESS\" that is a code-path effect is reported "
                      "as such."),
}


def cell_metrics(cell):
    """make_table.raw_metrics of a finished cell (ace or ReAct), plus calls and
    total tokens for ace cells; None when the cell has not finished."""
    if cell is None or not cell.complete:
        return None
    path = cell.files["results"] if cell.kind == "ace" else cell.files["results_raw"]
    m = {k: float(v) for k, v in make_table.raw_metrics(make_table.load_records(path)).items()}
    m["path"] = path
    if cell.kind == "ace":
        tok = (C.load_ace_cell(cell)["tokens"] or {}).get("totals") or {}
        m["calls"], m["total_tokens"] = tok.get("calls"), tok.get("total")
    return m


def _status(cell, metrics):
    return "complete" if metrics else ("missing" if cell is None else "unfinished")


def base_gate(rows, label):
    """Gate stage1_base over the cells of rows (see the module docstring)."""
    out = {"set": label, "n": len(rows), "cells": [f"{r['run']}/{r['universe']}" for r in rows],
           "mean_base_minus_harness_pp": None, "sd_p_pp": None, "band_pp": None, "mean_p_pp": None,
           "outcome": "undetermined", "decision": None, "missing": []}
    for r in rows:
        why = [f"{name} {r[key]}" for key, name in (("base_status", "BASE"), ("harness_status", "HARNESS"),
                                                   ("debater_status", "HARNESS+DEBATER"),
                                                   ("debater_stop_status", "DEBATER+STOP"))
               if r[key] != "complete"]
        if why:
            out["missing"].append(f"{r['run']}/{r['universe']}: {', '.join(why)}")
    if not rows:
        out["decision"] = "undetermined: no requested cells"
        return out
    if out["missing"]:
        out["decision"] = (f"undetermined: {len(out['missing'])} of the {len(rows)} cells lack a finished BASE, "
                           f"HARNESS, HARNESS+DEBATER or DEBATER+STOP cell")
        return out
    d = np.array([r["diff"]["total_return_pct"] for r in rows], dtype=float)
    p = np.array([r["p_pp"] for r in rows], dtype=float)
    out["mean_base_minus_harness_pp"], out["mean_p_pp"] = float(d.mean()), float(p.mean())
    if len(rows) < 2:
        out["decision"] = "undetermined: SD(p) needs at least 2 cells"
        return out
    sd = float(p.std(ddof=1))
    band = GATE_Z * sd / math.sqrt(len(rows))
    out["sd_p_pp"], out["band_pp"] = sd, band
    out["outcome"] = "within_noise" if abs(out["mean_base_minus_harness_pp"]) <= band else "outside_noise"
    out["decision"] = DECISIONS[out["outcome"]]
    return out


def summarize(stage1, campaign, runs=None, universes=None):
    grid = expected_grid(stage1, campaign, runs, universes, sysdir="base")
    base_cells = C.list_cells(stage1, runs=runs, universes=universes, sysdirs=("base",))
    camp = C.list_cells(campaign, runs=runs, universes=universes, sysdirs=("harness",) + PLACEBO_SYSDIRS)
    pairs = grid + [(c.run, c.universe) for c in base_cells if (c.run, c.universe) not in grid]
    rows = []
    for run, u in pairs:
        cb, ch = C.find_cell(base_cells, run, u, "base"), C.find_cell(camp, run, u, "harness")
        cd, cs = C.find_cell(camp, run, u, "debater"), C.find_cell(camp, run, u, "debater_stop")
        b, hm, dm, sm = cell_metrics(cb), cell_metrics(ch), cell_metrics(cd), cell_metrics(cs)
        row = {"run": run, "universe": u, "base": b, "harness": hm,
               "base_status": _status(cb, b), "harness_status": _status(ch, hm),
               "debater_total_return_pct": dm["total_return_pct"] if dm else None,
               "debater_stop_total_return_pct": sm["total_return_pct"] if sm else None,
               "debater_status": _status(cd, dm), "debater_stop_status": _status(cs, sm),
               "p_pp": (dm["total_return_pct"] - sm["total_return_pct"]) if dm and sm else None, "diff": None}
        if b and hm:
            row["diff"] = {k: b[k] - hm[k] for k, _ in METRICS}
        rows.append(row)
    both = [r for r in rows if r["diff"] is not None]

    def mean_block(sel):
        if not sel:
            return None
        return {"n_universes": len(sel),
                "base": {k: float(np.mean([r["base"][k] for r in sel])) for k, _ in METRICS},
                "harness": {k: float(np.mean([r["harness"][k] for r in sel])) for k, _ in METRICS},
                "diff": {k: float(np.mean([r["diff"][k] for r in sel])) for k, _ in METRICS}}

    by_run = {run: mean_block([r for r in both if r["run"] == run])
              for run in sorted({r["run"] for r in both}, key=run_key)}
    gates = [base_gate(rows, "every requested run")]
    run_names = {r["run"] for r in rows}
    if "run1" in run_names and len(run_names) > 1:
        gates.append(base_gate([r for r in rows if r["run"] != "run1"], "without run1"))
    return {"stage1": os.path.abspath(stage1), "campaign": os.path.abspath(campaign), "rows": rows,
            "requested": [list(p) for p in grid],
            "n_base": len(rows), "n_base_complete": sum(1 for r in rows if r["base"]), "n_pairs": len(both),
            "mean_over_universes": by_run, "mean_over_runs_and_universes": mean_block(both),
            "gate": {"id": GATE_ID, "rule": gate_rule(GATE_ID), "z": GATE_Z, "sets": gates,
                     "note": "the 2024 inference set (every run, or without run1) is the one gate 0.1_integrity "
                             "names in the Step 0 report"},
            "definitions": "ace_harness.make_table.raw_metrics (compare_results): total return and max drawdown "
                           "in %, annualised volatility of daily returns in %, Sharpe of daily returns "
                           "annualised; diff = BASE - HARNESS; p = HARNESS+DEBATER - DEBATER+STOP total return"}


def _f(x, nd=2):
    return "" if x is None else f"{x:.{nd}f}"


def to_markdown(res):
    head = ("| run | universe | " + " | ".join(f"BASE {h}" for _, h in METRICS) + " | "
            + " | ".join(f"HARNESS {h}" for _, h in METRICS) + " | "
            + " | ".join(f"diff {h}" for _, h in METRICS)
            + " | HARNESS+DEBATER TotalRet% | DEBATER+STOP TotalRet% | p (pp) | BASE calls | BASE tokens |")
    sep = "|" + "---|" * (2 + 3 * len(METRICS) + 5)
    lines = ["# BASE on 2024 next to the campaign's HARNESS row (Stage 1, numbers only)", "",
             f"Stage 1: `{res['stage1']}`. Campaign: `{res['campaign']}`.", "",
             f"Definitions: {res['definitions']}. BASE cells finished: {res['n_base_complete']} of {res['n_base']} "
             f"requested; pairs with both rows: {res['n_pairs']}.", ""]
    g = res["gate"]
    quoted = "\n".join("> " + ln for ln in g["rule"].split("\n")) if g["rule"] else "> (rule not found)"
    lines += [f"## Gate {g['id']}", "", "The rule as registered in research/step0/gates.md:", "", quoted, "",
              f"Band = {g['z']} x SD(p, ddof 1) / sqrt(n); BASE is within the noise when |mean(BASE - HARNESS)| "
              f"<= band. Total returns in pp. {g['note'][0].upper() + g['note'][1:]}.", "",
              "| set | n | mean(BASE - HARNESS) | mean(p) | SD(p) | band | outcome | what the rule says |",
              "|---|---|---|---|---|---|---|---|"]
    for s in g["sets"]:
        lines.append(f"| {s['set']} | {s['n']} | {_f(s['mean_base_minus_harness_pp'], 3)} | {_f(s['mean_p_pp'], 3)} | "
                     f"{_f(s['sd_p_pp'], 3)} | {_f(s['band_pp'], 3)} | {s['outcome']} | {s['decision']} |")
    for s in g["sets"]:
        if s["missing"]:
            lines += ["", f"Cells without the four finished cells ({s['set']}): " + "; ".join(s["missing"]) + "."]
    lines += ["", "## Cells", "", head, sep]
    for r in res["rows"]:
        b, h, d = r["base"] or {}, r["harness"] or {}, r["diff"] or {}
        cells = [_f(b.get(k)) for k, _ in METRICS] + [_f(h.get(k)) for k, _ in METRICS] + \
                [_f(d.get(k)) for k, _ in METRICS]
        if not r["base"]:
            cells[0] = r["base_status"]
        if not r["harness"]:
            cells[len(METRICS)] = r["harness_status"]
        dv = _f(r["debater_total_return_pct"]) if r["debater_total_return_pct"] is not None else r["debater_status"]
        sv = (_f(r["debater_stop_total_return_pct"]) if r["debater_stop_total_return_pct"] is not None
              else r["debater_stop_status"])
        lines.append(f"| {r['run']} | {r['universe']} | " + " | ".join(cells) + f" | {dv} | {sv} | {_f(r['p_pp'])} | "
                     f"{b.get('calls') or ''} | {b.get('total_tokens') or ''} |")
    mhead = ("| set | universes | " + " | ".join(f"BASE {h}" for _, h in METRICS) + " | "
             + " | ".join(f"HARNESS {h}" for _, h in METRICS) + " | "
             + " | ".join(f"diff {h}" for _, h in METRICS) + " |")
    msep = "|" + "---|" * (2 + 3 * len(METRICS))
    lines += ["", "## Mean over universes", "", mhead, msep]
    blocks = list(res["mean_over_universes"].items()) + [("all runs", res["mean_over_runs_and_universes"])]
    for name, m in blocks:
        if not m:
            continue
        vals = [_f(m["base"][k]) for k, _ in METRICS] + [_f(m["harness"][k]) for k, _ in METRICS] + \
               [_f(m["diff"][k]) for k, _ in METRICS]
        lines.append(f"| {name} | {m['n_universes']} | " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def write(res, out_md):
    out_json = os.path.splitext(out_md)[0] + ".json"
    os.makedirs(os.path.dirname(os.path.abspath(out_md)), exist_ok=True)
    with open(out_md, "w") as f:
        f.write(to_markdown(res))
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2, default=float)
    return out_md, out_json


def main(argv=None):
    p = argparse.ArgumentParser(description="BASE cells next to the campaign's HARNESS row, and gate stage1_base.")
    p.add_argument("--stage1", required=True, help="Stage 1 output root (holds runK/<universe>/base)")
    p.add_argument("--campaign", required=True, help="campaign root (holds runK/<universe>/{harness,debater,"
                                                     "debater_stop})")
    p.add_argument("--runs", nargs="+", default=None)
    p.add_argument("--universes", nargs="+", default=None)
    p.add_argument("--out", default=None, help="markdown report (default STAGE1/base_summary.md)")
    args = p.parse_args(argv)
    res = summarize(args.stage1, args.campaign, runs=args.runs, universes=args.universes)
    md, js = write(res, args.out or os.path.join(args.stage1, "base_summary.md"))
    m = res["mean_over_runs_and_universes"]
    if m:
        print(f"[summarize_base] {res['n_pairs']} pairs; mean total return BASE {m['base']['total_return_pct']:.2f}%, "
              f"HARNESS {m['harness']['total_return_pct']:.2f}%")
    else:
        print(f"[summarize_base] no (BASE, HARNESS) pair finished yet ({res['n_base_complete']} BASE cells finished)")
    for s in res["gate"]["sets"]:
        print(f"[summarize_base] gate {GATE_ID} ({s['set']}, n={s['n']}): {s['outcome']}: {s['decision']}")
    print(f"[summarize_base] report: {md} ({js})")
    return res


if __name__ == "__main__":
    main()
