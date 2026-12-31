"""Which 2024 critic replies said "accept", and what the loop did with them (CPU only).

    python3 -m research.stage1.audit_critic_2024 --campaign CAMPAIGN_2024
        [--runs run1 ...] [--universes mag7 ...] [--out FILE.md]          # also writes the .json

For the campaign's dual, remo and autogov cells (decisions.jsonl only), every
reviewed round whose logged verdict satisfies str(verdict).strip().lower() ==
"accept" and whose parse_ok is true, with:
  * the raw verdict and whether it is the exact string "accept" or a case /
    whitespace variant (every legacy loop admits only the exact string:
    harnesses.py `review["verdict"] == "accept"`, autogov_v2.py verdict_norm),
  * the record's admitted, governance.stop_reason (DUAL logs no governance) and
    consolidated,
  * the logged should_store (the legacy bool() of the reply's field: a missing
    field is False and the string "false" is True, agents.py) and n_lessons.
Per cell it also counts the reviewed rounds, the parse failures, and the rounds
with parse_ok false whose verdict field reads "accept" (a reply without a
verdict, which the legacy loops read as an accept).

Numbers only. Writes FILE.md and FILE.json (default CAMPAIGN/audit_critic_2024.md).
"""
import argparse
import collections
import json
import os

from research.common import campaign as C

SYSDIRS = ("dual", "remo", "autogov")


def accept_like(verdict):
    return str(verdict).strip().lower() == "accept"


def audit_cell(cell):
    recs = C.read_jsonl(cell.files["decisions"])
    rows, counts = [], collections.Counter()
    for rec in recs:
        gov = rec.get("governance") or {}
        for rd in rec.get("rounds") or []:
            if not rd.get("reviewed"):
                continue
            counts["reviews"] += 1
            verdict = rd.get("verdict")
            parse_ok = bool(rd.get("parse_ok"))
            counts["parse_fail"] += not parse_ok
            if not parse_ok and verdict == "accept":
                counts["parse_fail_read_as_accept"] += 1
            if not (parse_ok and accept_like(verdict)):
                continue
            exact = verdict == "accept"
            counts["accept_exact" if exact else "accept_variant"] += 1
            rows.append({"run": cell.run, "universe": cell.universe, "sysdir": cell.sysdir, "date": rec.get("date"),
                         "task_idx": rec.get("task_idx"), "round": rd.get("round"), "verdict_raw": verdict,
                         "exact": exact, "admitted": rec.get("admitted"), "stop_reason": gov.get("stop_reason"),
                         "consolidated": rec.get("consolidated"), "should_store": rd.get("should_store"),
                         "n_lessons": rd.get("n_lessons")})
    return rows, {"run": cell.run, "universe": cell.universe, "sysdir": cell.sysdir, "decisions": len(recs),
                  **{k: counts[k] for k in ("reviews", "parse_fail", "parse_fail_read_as_accept", "accept_exact",
                                            "accept_variant")}}


def audit(campaign, runs=None, universes=None):
    campaign = os.path.abspath(campaign)
    rows, cells, skipped = [], [], []
    for cell in C.list_cells(campaign, runs=runs, universes=universes, sysdirs=SYSDIRS):
        if not cell.complete or not cell.files["decisions"]:
            skipped.append(f"{cell.run}/{cell.universe}/{cell.sysdir}: {'; '.join(cell.missing()) or 'no decisions'}")
            continue
        r, c = audit_cell(cell)
        rows += r
        cells.append(c)
    totals = {}
    for s in SYSDIRS:
        mine = [c for c in cells if c["sysdir"] == s]
        totals[s] = {k: sum(c[k] for c in mine) for k in ("decisions", "reviews", "parse_fail",
                                                           "parse_fail_read_as_accept", "accept_exact",
                                                           "accept_variant")}
        totals[s]["cells"] = len(mine)
        totals[s]["verdicts"] = dict(sorted(collections.Counter(r["verdict_raw"] for r in rows
                                                                if r["sysdir"] == s).items()))
    return {"campaign": campaign, "runs": runs, "universes": universes, "cells": cells, "skipped": skipped,
            "totals": totals, "rows": rows}


def to_markdown(res):
    L = ["# 2024 critic replies that said accept (numbers only)", "", f"Campaign: `{res['campaign']}`.", "",
         "A row is a reviewed round with parse_ok true and str(verdict).strip().lower() == \"accept\". The "
         "legacy loops admit only the exact string \"accept\"; should_store is the legacy bool() of the field.", "",
         "| system | cells | decisions | reviews | parse failures | parse failures read as accept | "
         "accept (exact) | accept (case variant) | raw verdicts |", "|---|---|---|---|---|---|---|---|---|"]
    for s, t in res["totals"].items():
        L.append(f"| {s} | {t['cells']} | {t['decisions']} | {t['reviews']} | {t['parse_fail']} | "
                 f"{t['parse_fail_read_as_accept']} | {t['accept_exact']} | {t['accept_variant']} | "
                 f"{', '.join(f'{k!r} {v}' for k, v in t['verdicts'].items()) or '-'} |")
    L += ["", "| run | universe | system | date | round | raw verdict | exact | admitted | stop_reason | consolidated "
          "| should_store | n_lessons |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["rows"]:
        L.append(f"| {r['run']} | {r['universe']} | {r['sysdir']} | {r['date']} | {r['round']} | "
                 f"{r['verdict_raw']!r} | {r['exact']} | {r['admitted']} | {r['stop_reason'] or '-'} | "
                 f"{r['consolidated']} | {r['should_store']} | {r['n_lessons']} |")
    if res["skipped"]:
        L += ["", "Not used (not finished): " + "; ".join(res["skipped"]) + "."]
    return "\n".join(L) + "\n"


def write(res, out_md):
    out_json = os.path.splitext(out_md)[0] + ".json"
    os.makedirs(os.path.dirname(os.path.abspath(out_md)), exist_ok=True)
    with open(out_md, "w") as f:
        f.write(to_markdown(res))
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)
    return out_md, out_json


def main(argv=None):
    p = argparse.ArgumentParser(description="2024 critic accept replies of the dual, remo and autogov cells.")
    p.add_argument("--campaign", required=True)
    p.add_argument("--runs", nargs="+", default=None)
    p.add_argument("--universes", nargs="+", default=None)
    p.add_argument("--out", default=None, help="markdown report (default CAMPAIGN/audit_critic_2024.md)")
    args = p.parse_args(argv)
    res = audit(args.campaign, runs=args.runs, universes=args.universes)
    md, js = write(res, args.out or os.path.join(args.campaign, "audit_critic_2024.md"))
    for s, t in res["totals"].items():
        print(f"[audit_critic_2024] {s}: {t['cells']} cells, {t['reviews']} reviews, accept exact "
              f"{t['accept_exact']}, case variants {t['accept_variant']}, parse failures read as accept "
              f"{t['parse_fail_read_as_accept']}")
    print(f"[audit_critic_2024] report: {md} ({js})")
    return res


if __name__ == "__main__":
    main()
