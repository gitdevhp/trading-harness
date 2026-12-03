"""BASE on 2024 next to the campaign's HARNESS row (Stage 1, numbers only).

    python3 -m research.stage1.summarize_base --stage1 OUT_ROOT --campaign CAMPAIGN
        [--runs run1 ...] [--universes mag7 ...] [--out FILE.md]

BASE is run_monthly --systems baseline (the in-codebase Solver plus the ace
ConvictionHarness, no debate, no memory), in OUT_ROOT/<run>/<universe>/base
(run_stage1.sh JOB=base). HARNESS is the campaign's ReAct/yesharnessgpt.py
cell CAMPAIGN/<run>/<universe>/harness. For every (run, universe) both rows
get total return, annualised volatility, Sharpe and max drawdown with the
definitions of ace_harness.make_table (compare_results), plus BASE minus
HARNESS. Then the mean over universes per run (only universes where both
cells exist, so both means cover the same cells) and over all runs.

Numbers only. This script makes no claim about which row is better; the
plan's Stage 1 rule about the comparison row is applied by a person, from
these numbers and the noise estimates of Step 0.

Writes FILE.md and FILE.json (default OUT_ROOT/base_summary.md).
"""
import argparse
import json
import os

import numpy as np

from ace_harness import make_table
from research.common import campaign as C

METRICS = (("total_return_pct", "TotalRet%"), ("ann_vol_pct", "AnnVol%"), ("sharpe", "Sharpe"),
           ("max_drawdown_pct", "MaxDD%"))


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


def summarize(stage1, campaign, runs=None, universes=None):
    base_cells = C.list_cells(stage1, runs=runs, universes=universes, sysdirs=("base",))
    camp = C.list_cells(campaign, runs=runs, universes=universes, sysdirs=("harness",))
    rows = []
    for cell in base_cells:
        h = C.find_cell(camp, cell.run, cell.universe, "harness")
        b, hm = cell_metrics(cell), cell_metrics(h)
        row = {"run": cell.run, "universe": cell.universe, "base": b, "harness": hm,
               "base_status": "complete" if b else "unfinished",
               "harness_status": "complete" if hm else ("missing" if h is None else "unfinished"),
               "diff": None}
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

    by_run = {run: mean_block([r for r in both if r["run"] == run]) for run in sorted({r["run"] for r in both},
                                                                                        key=_run_key)}
    return {"stage1": os.path.abspath(stage1), "campaign": os.path.abspath(campaign), "rows": rows,
            "n_base": len(rows), "n_base_complete": sum(1 for r in rows if r["base"]), "n_pairs": len(both),
            "mean_over_universes": by_run, "mean_over_runs_and_universes": mean_block(both),
            "definitions": "ace_harness.make_table.raw_metrics (compare_results): total return and max drawdown "
                           "in %, annualised volatility of daily returns in %, Sharpe of daily returns "
                           "annualised; diff = BASE - HARNESS"}


def _run_key(name):
    digits = "".join(ch for ch in name if ch.isdigit())
    return (int(digits) if digits else 0, name)


def _f(x, nd=2):
    return "" if x is None else f"{x:.{nd}f}"


def to_markdown(res):
    head = ("| run | universe | " + " | ".join(f"BASE {h}" for _, h in METRICS) + " | "
            + " | ".join(f"HARNESS {h}" for _, h in METRICS) + " | "
            + " | ".join(f"diff {h}" for _, h in METRICS) + " | BASE calls | BASE tokens |")
    sep = "|" + "---|" * (2 + 3 * len(METRICS) + 2)
    lines = ["# BASE on 2024 next to the campaign's HARNESS row (Stage 1, numbers only)", "",
             f"Stage 1: `{res['stage1']}`. Campaign: `{res['campaign']}`.", "",
             f"Definitions: {res['definitions']}. BASE cells finished: {res['n_base_complete']} of {res['n_base']}; "
             f"pairs with both rows: {res['n_pairs']}.", "", "## Cells", "", head, sep]
    for r in res["rows"]:
        b, h, d = r["base"] or {}, r["harness"] or {}, r["diff"] or {}
        cells = [_f(b.get(k)) for k, _ in METRICS] + [_f(h.get(k)) for k, _ in METRICS] + \
                [_f(d.get(k)) for k, _ in METRICS]
        if not r["base"]:
            cells[0] = r["base_status"]
        if not r["harness"]:
            cells[len(METRICS)] = r["harness_status"]
        lines.append(f"| {r['run']} | {r['universe']} | " + " | ".join(cells) + f" | {b.get('calls') or ''} | "
                     f"{b.get('total_tokens') or ''} |")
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
    p = argparse.ArgumentParser(description="BASE cells next to the campaign's HARNESS row (numbers only).")
    p.add_argument("--stage1", required=True, help="Stage 1 output root (holds runK/<universe>/base)")
    p.add_argument("--campaign", required=True, help="campaign root (holds runK/<universe>/harness)")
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
    print(f"[summarize_base] report: {md} ({js})")
    return res


if __name__ == "__main__":
    main()
