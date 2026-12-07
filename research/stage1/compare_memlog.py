"""Does the logged HARNESS+MEMORY rerun reproduce the campaign? (Stage 1)

    python3 -m research.stage1.compare_memlog --stage1 OUT_ROOT --campaign CAMPAIGN
        [--runs run1 ...] [--universes mag7 ...] [--out FILE.md]

Pairs every memlog cell OUT_ROOT/<run>/<universe>/memlog (run_stage1.sh
JOB=memlog) with the campaign's memory cell CAMPAIGN/<run>/<universe>/memory
(the same system, flags, tickers and order; the rerun only adds logging) and
compares, month by month:
  * executed weights (exact equality of the logged dicts),
  * the Solver's proposal before the harness (pre_harness, exact equality),
  * the first decision date where the executed weights differ, and the L1
    distance there,
  * final NAV and total return (results.json), and the largest daily NAV gap,
  * the final playbook text, LLM call counts, price data hash and settings.

The pairs compared are the requested grid (expected_grid): --runs x
--universes; without --runs every run of the campaign (and of OUT_ROOT),
without --universes every universe in that run's ASSET_ORDER. A requested
pair with no memlog directory is a row with status missing, never left out.

Verdict rule (fixed before any rerun exists):
  identical     same decision dates and identical executed weights in every
                month (cell level);
  diverged      anything else, with the first divergence date;
  incomplete    the memlog cell has not finished;
  missing       the memlog cell does not exist;
  no_campaign   the campaign has no finished memory cell for (run, universe).
Overall:
  REPRODUCED      every requested pair finished and is identical: "logging
                  and serving reproduce the campaign";
  NOT REPRODUCED  at least one finished pair diverged;
  INCOMPLETE      no finished pair diverged but some pair is not finished,
                  missing or without a campaign cell;
  NO DATA         no pair could be compared.
Numbers only: nothing here says why a cell diverged. A data_hash or settings
difference is listed next to the cell.

Writes FILE.md and FILE.json (default OUT_ROOT/memlog_compare.md).
"""
import argparse
import json
import os

from research.common import campaign as C

# run_monthly.run_system arguments that must agree for the rerun to be the same backtest
SETTINGS = ("start", "end", "initial_capital", "rebalance_days", "use_risk_harness", "risk_harness_type",
            "adaptive_risk", "include_screener_tool", "fallback_mode", "truncate_context", "max_tokens",
            "max_rounds", "gov_overrides", "gov_tag", "init_memory", "debater_sizing_context", "info_lag")
_DEFAULT_INFO_LAG = 0


def _read(path):
    if not path or not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return f.read()


def _nav(results):
    return [float(r["portfolio_value"]) for r in results or []]


def _settings(manifest):
    """The recorded SETTINGS (only keys the manifest has: older cells lack newer
    arguments), plus info_lag (absent = lag 0), risk_tuner and system."""
    args = (manifest or {}).get("args") or {}
    out = {k: args[k] for k in SETTINGS if k in args}
    if out.get("info_lag") is None:  # cells written before --info_lag existed ran at lag 0
        out["info_lag"] = int((manifest or {}).get("info_lag") or _DEFAULT_INFO_LAG)
    out["risk_tuner"] = bool((manifest or {}).get("risk_tuner"))
    out["system"] = (manifest or {}).get("system")
    return out


def run_key(name):
    digits = "".join(ch for ch in name if ch.isdigit())
    return (int(digits) if digits else 0, name)


def _universe_key(u):
    order = C.UNIVERSE_ORDER
    return (order.index(u) if u in order else len(order), u)


def expected_grid(stage1, campaign, runs=None, universes=None, sysdir="memlog"):
    """[(run, universe)] a comparison must cover, in run and universe order:
    the requested runs x the requested universes. runs=None: every run of the
    campaign and of the stage1 tree. universes=None: the universes in the
    run's ASSET_ORDER (the campaign's, else the stage1 tree's), else the
    universe directories holding a `sysdir` cell; a requested run with none of
    these gets the universes of the other runs, so it is never dropped."""
    if runs is None:
        found = set()
        for root in (campaign, stage1):
            if os.path.isdir(root):
                found |= set(C.list_runs(root))
        runs = sorted(found, key=run_key)
    per_run = {}
    for run in runs:
        if universes is not None:
            per_run[run] = list(universes)
            continue
        unis = []
        for root in (campaign, stage1):
            if os.path.exists(os.path.join(root, run, "ASSET_ORDER")):
                unis = list(C.read_asset_order(os.path.join(root, run)))
                break
        if not unis and os.path.isdir(os.path.join(stage1, run)):
            unis = sorted({c.universe for c in C.list_cells(stage1, runs=[run], sysdirs=(sysdir,))},
                          key=_universe_key)
        per_run[run] = unis
    union = sorted({u for us in per_run.values() for u in us}, key=_universe_key)
    grid = []
    for run in runs:
        grid += [(run, u) for u in (per_run[run] or union) if (run, u) not in grid]
    return grid


def compare_cells(memlog, memory, run=None, universe=None):
    """Compare one memlog cell with its campaign memory cell (Cell objects;
    memory may be None; memlog None gives a row with status missing for
    run, universe). Returns a dict (see the module docstring)."""
    row = {"run": memlog.run if memlog is not None else run,
           "universe": memlog.universe if memlog is not None else universe,
           "memlog": memlog.path if memlog is not None else None,
           "memory": memory.path if memory is not None else None, "status": None,
           "n_decisions": None, "n_executed_identical": None, "n_pre_harness_identical": None,
           "first_divergence": None, "first_divergence_l1_pp": None, "max_l1_pp": None,
           "final_nav_memlog": None, "final_nav_memory": None, "nav_diff": None, "total_return_diff_pp": None,
           "max_daily_nav_rel_diff": None, "playbook_identical": None, "calls_memlog": None, "calls_memory": None,
           "data_hash_equal": None, "tickers_equal": None, "settings_differ": {}, "request_log": None,
           "git_sha_memlog": None, "git_sha_memory": None, "notes": []}
    if memlog is None:
        row["status"] = "missing"
        return row
    if not memlog.complete:
        row["status"] = "incomplete"
        return row
    if memory is None or not memory.complete:
        row["status"] = "no_campaign"
        return row
    a, b = C.load_ace_cell(memlog), C.load_ace_cell(memory)
    ma, mb = a["manifest"] or {}, b["manifest"] or {}
    row["git_sha_memlog"], row["git_sha_memory"] = ma.get("git_sha"), mb.get("git_sha")
    row["request_log"] = memlog.files.get("requests")
    row["tickers_equal"] = list(ma.get("tickers") or []) == list(mb.get("tickers") or []) and \
        dict(ma.get("anon_map") or {}) == dict(mb.get("anon_map") or {})
    if ma.get("data_hash") and mb.get("data_hash"):
        row["data_hash_equal"] = ma["data_hash"] == mb["data_hash"]
    sa, sb = _settings(ma), _settings(mb)
    row["settings_differ"] = {k: [sa[k], sb[k]] for k in sa if k in sb and sa[k] != sb[k]}
    if not row["tickers_equal"]:
        row["notes"].append("tickers or labels differ")
    if row["data_hash_equal"] is False:
        row["notes"].append("price data_hash differs")
    if row["settings_differ"]:
        row["notes"].append("settings differ: " + ", ".join(sorted(row["settings_differ"])))

    da, db = a["decisions"] or [], b["decisions"] or []
    row["n_decisions"] = len(da)
    dates_a, dates_b = [r["date"] for r in da], [r["date"] for r in db]
    if dates_a != dates_b:
        row["notes"].append(f"decision dates differ ({len(dates_a)} vs {len(dates_b)})")
    same_exec = same_pre = 0
    max_l1 = 0.0
    for ra, rb in zip(da, db):
        if ra["date"] != rb["date"]:
            if row["first_divergence"] is None:
                row["first_divergence"] = f"{ra['date']} vs {rb['date']}"
            continue
        l1 = C.l1_pp(ra["executed"], rb["executed"])
        max_l1 = max(max_l1, l1)
        if ra["executed"] == rb["executed"]:
            same_exec += 1
        elif row["first_divergence"] is None:
            row["first_divergence"], row["first_divergence_l1_pp"] = ra["date"], l1
        if ra.get("pre_harness") == rb.get("pre_harness"):
            same_pre += 1
    if row["first_divergence"] is None and len(da) != len(db):
        row["first_divergence"] = "number of decisions differs"
    row["n_executed_identical"], row["n_pre_harness_identical"], row["max_l1_pp"] = same_exec, same_pre, max_l1

    na, nb = _nav(a["results"]), _nav(b["results"])
    if na and nb:
        row["final_nav_memlog"], row["final_nav_memory"] = na[-1], nb[-1]
        row["nav_diff"] = na[-1] - nb[-1]
        row["total_return_diff_pp"] = 100.0 * (na[-1] / na[0] - nb[-1] / nb[0])
        if len(na) == len(nb):
            row["max_daily_nav_rel_diff"] = max(abs(x - y) / max(abs(y), 1e-12) for x, y in zip(na, nb))
        else:
            row["notes"].append(f"daily results differ in length ({len(na)} vs {len(nb)})")
    pa, pb = _read(memlog.files.get("playbook")), _read(memory.files.get("playbook"))
    if pa is not None and pb is not None:
        row["playbook_identical"] = pa == pb
    row["calls_memlog"] = ((a["tokens"] or {}).get("totals") or {}).get("calls")
    row["calls_memory"] = ((b["tokens"] or {}).get("totals") or {}).get("calls")
    identical = dates_a == dates_b and same_exec == len(da) == len(db)
    row["status"] = "identical" if identical else "diverged"
    return row


def verdict(rows):
    """(code, one line) from the overall rule in the module docstring."""
    n = len(rows)
    by = {s: [r for r in rows if r["status"] == s]
          for s in ("identical", "diverged", "incomplete", "missing", "no_campaign")}
    done = len(by["identical"]) + len(by["diverged"])
    if done == 0:
        return "no_data", (f"NO DATA: none of the {n} requested pairs could be compared ({len(by['missing'])} "
                           f"memlog cells missing, {len(by['incomplete'])} unfinished, {len(by['no_campaign'])} "
                           f"without a finished campaign cell)")
    if by["diverged"]:
        firsts = ", ".join(f"{r['run']}/{r['universe']} {r['first_divergence']}" for r in by["diverged"])
        return "not_reproduced", (f"NOT REPRODUCED: {len(by['diverged'])} of {done} finished cells diverge from the "
                                  f"campaign (first divergence: {firsts})")
    if len(by["identical"]) < n:
        return "incomplete", (f"INCOMPLETE: all {done} finished cells are identical to the campaign in every month; "
                              f"of the {n} requested pairs, {len(by['incomplete'])} memlog cells unfinished, "
                              f"{len(by['missing'])} missing, {len(by['no_campaign'])} without a finished "
                              f"campaign cell")
    return "reproduced", (f"REPRODUCED: logging and serving reproduce the campaign ({n} of {n} cells identical "
                          f"in every month)")


def compare(stage1, campaign, runs=None, universes=None):
    grid = expected_grid(stage1, campaign, runs, universes)
    cells = C.list_cells(stage1, runs=runs, universes=universes, sysdirs=("memlog",))
    camp = C.list_cells(campaign, runs=runs, universes=universes, sysdirs=("memory",))
    pairs = grid + [(c.run, c.universe) for c in cells if (c.run, c.universe) not in grid]
    rows = [compare_cells(C.find_cell(cells, run, u, "memlog"), C.find_cell(camp, run, u, "memory"), run, u)
            for run, u in pairs]
    code, text = verdict(rows)
    return {"stage1": os.path.abspath(stage1), "campaign": os.path.abspath(campaign), "n_cells": len(rows),
            "requested": [list(p) for p in grid], "verdict_code": code, "verdict": text, "rows": rows}


def _f(x, nd=2):
    return "" if x is None else f"{x:,.{nd}f}"


def _b(x):
    return "" if x is None else ("yes" if x else "no")


def to_markdown(res):
    lines = ["# Logged HARNESS+MEMORY rerun vs the campaign's memory cells (Stage 1)", "",
             f"Stage 1: `{res['stage1']}`. Campaign: `{res['campaign']}`.", "",
             f"Verdict: {res['verdict']}", "",
             "Rule: a cell is identical when its decision dates and executed weights equal the campaign cell's "
             "in every month (exact equality). The rule is in research/stage1/compare_memlog.py.", "",
             "| run | universe | status | months identical (executed) | months identical (pre-harness) | "
             "first divergence | L1 there (pp) | max L1 (pp) | final NAV memlog | final NAV campaign | "
             "total return diff (pp) | playbook identical | calls memlog / campaign | notes |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["rows"]:
        months = "" if r["n_decisions"] is None else f"{r['n_executed_identical']} of {r['n_decisions']}"
        pre = "" if r["n_decisions"] is None else f"{r['n_pre_harness_identical']} of {r['n_decisions']}"
        calls = "" if r["calls_memlog"] is None and r["calls_memory"] is None else \
            f"{r['calls_memlog']} / {r['calls_memory']}"
        lines.append(f"| {r['run']} | {r['universe']} | {r['status']} | {months} | {pre} | "
                     f"{r['first_divergence'] or ''} | {_f(r['first_divergence_l1_pp'], 3)} | {_f(r['max_l1_pp'], 3)} | "
                     f"{_f(r['final_nav_memlog'])} | {_f(r['final_nav_memory'])} | "
                     f"{_f(r['total_return_diff_pp'], 3)} | {_b(r['playbook_identical'])} | {calls} | "
                     f"{'; '.join(r['notes'])} |")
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
    p = argparse.ArgumentParser(description="Compare the memlog rerun with the campaign's memory cells.")
    p.add_argument("--stage1", required=True, help="Stage 1 output root (holds runK/<universe>/memlog)")
    p.add_argument("--campaign", required=True, help="campaign root (holds runK/<universe>/memory)")
    p.add_argument("--runs", nargs="+", default=None)
    p.add_argument("--universes", nargs="+", default=None)
    p.add_argument("--out", default=None, help="markdown report (default STAGE1/memlog_compare.md)")
    args = p.parse_args(argv)
    res = compare(args.stage1, args.campaign, runs=args.runs, universes=args.universes)
    md, js = write(res, args.out or os.path.join(args.stage1, "memlog_compare.md"))
    print(f"[compare_memlog] {res['verdict']}")
    print(f"[compare_memlog] report: {md} ({js})")
    return res


if __name__ == "__main__":
    main()
