"""Step 0.8: protocol (information lag) and cost (throughput).

    python3 -m research.step0.protocol_cost --campaign C --out OUT [--sacct FILE]

Lag effect: EW and H(EW) full backtests per universe on the ace snapshot
(engine_monthly rules: equal weight at the first close, rebalance at the first
trading day of each month at that day's close, fee 0.15% of value times
turnover, cash earns 0), at info lag 0 and at info lag 1 (the harness reads
closes through the previous trading day; execution stays at the same close).
Universes and tickers come from the runs' ASSET_ORDER (the label-seed-0 run's
order, else the first run's).

Throughput: per ace cell, tokens from the token sidecar and LLM time from the
manifest's started_utc / finished_utc; tokens per hour by system and by job;
with --sacct FILE (output of sacct -j <jobs> --format=JobID,Elapsed,Start,End,
plain or --parsable2), tokens per GPU-hour per job (GPU count from the run's
ENV_<job>.txt). The job plan gives the 24-hour jobs each budget block of the
plan needs at the measured rate.
Writes OUT/0.8_protocol_cost.json and OUT/0.8_protocol_cost.md.
"""
import argparse
import collections
import datetime
import math
import os
import re

import numpy as np

from research.common import campaign as C
from research.common.harness_replay import ace_apply
from research.step0.report import fnum, list_cells_safe, md_table, write_check

CHECK_ID = "0.8_protocol_cost"
TITLE = "Protocol (information lag) and cost (throughput)"
BUDGET_TOKENS = {"Stage 1": 12e6, "Study 2": 3e6, "Study 3": 24e6, "Study 4": 43e6}  # plan 5.6
JOB_HOURS = 24.0


# ---------------------------------------------------------------------------
# Lag effect
# ---------------------------------------------------------------------------

def nav_metrics(sim):
    nav = np.asarray(sim["nav"], dtype=float)
    daily = nav[1:] / nav[:-1] - 1.0
    peak = np.maximum.accumulate(nav)
    vol = float(np.std(daily, ddof=1) * math.sqrt(252)) if len(daily) > 1 else None
    sharpe = float(np.mean(daily) / np.std(daily, ddof=1) * math.sqrt(252)) if len(daily) > 1 and np.std(daily) > 0 \
        else None
    return {"total_return_pct": 100.0 * (nav[-1] / nav[0] - 1.0), "vol_pct": 100.0 * vol if vol is not None else None,
            "sharpe": sharpe, "max_drawdown_pct": 100.0 * float(np.min(nav / peak - 1.0)),
            "turnover": float(sum(d["turnover"] for d in sim["decisions"])),
            "fees": float(sum(d["fee"] for d in sim["decisions"])), "n_decisions": len(sim["decisions"]),
            "mean_cash_pct": float(np.mean([d["target"].get("CASH", 0.0) for d in sim["decisions"]]))
            if sim["decisions"] else None}


def reference_universes(campaign_dir):
    """({universe: tickers}, reference run, {universe: [runs whose ticker SET differs]})."""
    runs = C.list_runs(campaign_dir)
    info = {r: C.read_run(os.path.join(campaign_dir, r)) for r in runs}
    ref = next((r for r in runs if info[r]["label_seed"] == 0), runs[0] if runs else None)
    unis, differs = {}, {}
    for r in ([ref] if ref else []) + [x for x in runs if x != ref]:
        for u, t in info[r]["asset_order"].items():
            if u not in unis:
                unis[u] = list(t)
            elif sorted(t) != sorted(unis[u]):
                differs.setdefault(u, []).append(r)
    order = sorted(unis, key=lambda u: (C.UNIVERSE_ORDER.index(u) if u in C.UNIVERSE_ORDER else 99, u))
    cfg = info[ref]["run_config"] if ref else {}
    return {u: unis[u] for u in order}, ref, differs, cfg


def lag_effect(campaign_dir):
    unis, ref, differs, cfg = reference_universes(campaign_dir)
    start, end = cfg.get("start", "2024-01-01"), cfg.get("end", "2024-12-31")
    capital = float(cfg.get("capital", 1_000_000))
    cache = os.path.join(campaign_dir, "price_cache")
    out, missing = {}, {}
    for u, tickers in unis.items():
        try:
            frames = C.load_frames(cache, tickers, "ace", start, end)
        except FileNotFoundError as exc:
            missing[u] = str(exc).splitlines()[0]
            continue
        row = {"n_assets": len(tickers)}
        for lag in (0, 1):
            uni = C.make_universe(tickers, frames, info_lag=lag)
            assets = list(uni.anon_universe)
            closes = C.close_matrix(uni, start, end)
            ew = C.simulate_nav(closes, lambda d, s: C.equal_weight(assets), capital)
            hew = C.simulate_nav(closes, lambda d, s, uni=uni: ace_apply(uni, C.equal_weight(assets), d,
                                                                       s["portfolio_value"]), capital)
            row[f"EW_lag{lag}"] = nav_metrics(ew)
            row[f"HEW_lag{lag}"] = nav_metrics(hew)
        for s in ("EW", "HEW"):
            row[f"{s}_lag_effect_pp"] = row[f"{s}_lag1"]["total_return_pct"] - row[f"{s}_lag0"]["total_return_pct"]
        out[u] = row
    return {"window": [start, end], "reference_run": ref, "universes": out, "missing": missing,
            "ticker_sets_differ": differs}


# ---------------------------------------------------------------------------
# Throughput
# ---------------------------------------------------------------------------

def _ts(text):
    if not text:
        return None
    try:
        return datetime.datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc)
    except ValueError:
        try:
            return datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None


def cell_throughput(cell):
    """{run, universe, sysdir, job, tokens totals, hours, decisions} for an ace cell."""
    loaded = cell.load()
    man = loaded.get("manifest") or {}
    tok = (loaded.get("tokens") or {}).get("totals") or man.get("tokens") or {}
    t0, t1 = _ts(man.get("started_utc")), _ts(man.get("finished_utc"))
    hours = (t1 - t0).total_seconds() / 3600.0 if t0 and t1 else None
    return {"run": cell.run, "universe": cell.universe, "sysdir": cell.sysdir, "label": cell.label,
            "job": str((man.get("env") or {}).get("SLURM_JOB_ID")), "host": man.get("host"),
            "status": man.get("status"), "started_utc": man.get("started_utc"), "finished_utc": man.get("finished_utc"),
            "hours": hours if hours and hours > 0 else None,
            "calls": int(tok.get("calls", 0) or 0), "prompt": int(tok.get("prompt", 0) or 0),
            "completion": int(tok.get("completion", 0) or 0), "total": int(tok.get("total", 0) or 0),
            "decisions": len(loaded.get("decisions") or []), "has_tokens": bool(tok)}


def _rate(rows, key):
    hours = sum(r["hours"] for r in rows if r["hours"])
    tokens = sum(r[key] for r in rows if r["hours"])
    return tokens / hours if hours > 0 else None


def _elapsed_hours(text):
    """sacct Elapsed [D-]HH:MM:SS (or MM:SS) -> hours."""
    m = re.match(r"^(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)(?:\.\d+)?$", text.strip())
    if not m:
        return None
    d, h, mi, s = (int(x) if x else 0 for x in m.groups())
    return d * 24 + h + mi / 60.0 + s / 3600.0


def parse_sacct(path):
    """{job id: {elapsed_hours, start, end}} from plain or --parsable2 sacct output (main job lines only)."""
    out = {}
    with open(path) as f:
        lines = [ln.rstrip("\n") for ln in f if ln.strip()]
    if not lines:
        return out
    sep = "|" if "|" in lines[0] else None
    header = [h.strip().lower() for h in (lines[0].split(sep) if sep else lines[0].split())]
    if "jobid" not in header or "elapsed" not in header:
        raise ValueError(f"{path}: expected a header with JobID and Elapsed, got {lines[0]!r}")
    for line in lines[1:]:
        parts = [p.strip() for p in (line.split(sep) if sep else line.split())]
        if not parts or set(parts[0]) <= {"-"}:
            continue
        rec = dict(zip(header, parts))
        job = rec.get("jobid", "")
        if "." in job:
            continue
        out[job] = {"elapsed_hours": _elapsed_hours(rec.get("elapsed", "")), "start": rec.get("start"),
                    "end": rec.get("end")}
    return out


def _gpus(env_text):
    n = sum(1 for line in (env_text or "").splitlines() if line.strip().startswith("GPU "))
    return n or 1


def throughput(campaign_dir, sacct_path=None):
    problems = []
    cells = [c for c in list_cells_safe(campaign_dir, problems) if c.kind == "ace"]
    rows = [cell_throughput(c) for c in cells]
    by_sys = collections.OrderedDict()
    for r in rows:
        by_sys.setdefault(r["sysdir"], []).append(r)
    sys_tab = {}
    for s, rs in by_sys.items():
        dec = sum(r["decisions"] for r in rs)
        sys_tab[s] = {"cells": len(rs), "cells_timed": sum(1 for r in rs if r["hours"]),
                      "hours": sum(r["hours"] for r in rs if r["hours"]), "total": sum(r["total"] for r in rs),
                      "completion": sum(r["completion"] for r in rs), "calls": sum(r["calls"] for r in rs),
                      "tokens_per_hour": _rate(rs, "total"), "completion_per_hour": _rate(rs, "completion"),
                      "tokens_per_decision": (sum(r["total"] for r in rs) / dec) if dec else None}
    envs = {}
    for run in C.list_runs(campaign_dir):
        envs.update(C.read_run(os.path.join(campaign_dir, run))["env"])
    jobs = collections.OrderedDict()
    for r in rows:
        j = jobs.setdefault(r["job"], {"cells": 0, "total": 0, "completion": 0, "cell_hours": 0.0, "first": None,
                                       "last": None, "runs": set()})
        j["cells"] += 1
        j["total"] += r["total"]
        j["completion"] += r["completion"]
        j["runs"].add(r["run"])
        if r["hours"]:
            j["cell_hours"] += r["hours"]
        for k, key, pick in (("first", "started_utc", min), ("last", "finished_utc", max)):
            t = _ts(r[key])
            if t:
                j[k] = t if j[k] is None else pick(j[k], t)
    sacct, sacct_error = {}, None
    if sacct_path:
        try:
            sacct = parse_sacct(sacct_path)
        except (OSError, ValueError) as exc:
            sacct_error = str(exc)
    job_tab = {}
    for job, j in jobs.items():
        span = (j["last"] - j["first"]).total_seconds() / 3600.0 if j["first"] and j["last"] else None
        entry = {"cells": j["cells"], "runs": sorted(j["runs"]), "total": j["total"], "completion": j["completion"],
                 "cell_hours": j["cell_hours"] or None, "span_hours": span if span and span > 0 else None,
                 "gpus": _gpus(envs.get(job)),
                 "tokens_per_cell_hour": j["total"] / j["cell_hours"] if j["cell_hours"] else None}
        s = sacct.get(job)
        if s and s.get("elapsed_hours"):
            gh = s["elapsed_hours"] * entry["gpus"]
            entry.update(sacct_elapsed_hours=s["elapsed_hours"], gpu_hours=gh, tokens_per_gpu_hour=j["total"] / gh,
                         completion_per_gpu_hour=j["completion"] / gh)
        job_tab[job] = entry
    rate = _rate(rows, "total")
    rate_source = "ace cells' manifest start/finish times (LLM time of ace cells only)"
    gpu_rates = [v["tokens_per_gpu_hour"] for v in job_tab.values() if v.get("tokens_per_gpu_hour")]
    if gpu_rates:
        tot = sum(v["total"] for v in job_tab.values() if v.get("gpu_hours"))
        gh = sum(v["gpu_hours"] for v in job_tab.values() if v.get("gpu_hours"))
        rate_gpu = tot / gh
    else:
        rate_gpu = None
    plan_rate = rate_gpu or rate
    plan = {}
    if plan_rate:
        for block, tokens in BUDGET_TOKENS.items():
            hours = tokens / plan_rate
            plan[block] = {"tokens": tokens, "hours": hours, "jobs_24h": math.ceil(hours / JOB_HOURS)}
    return {"cells": rows, "by_system": sys_tab, "by_job": job_tab, "tokens_per_hour": rate,
            "completion_per_hour": _rate(rows, "completion"), "tokens_per_gpu_hour": rate_gpu,
            "plan_rate": plan_rate, "plan_rate_source": ("sacct GPU-hours (ace tokens only: a lower bound)"
                                                         if rate_gpu else rate_source if rate else None),
            "plan": plan, "sacct": sacct_path, "sacct_error": sacct_error,
            "problems": problems,
            "note": "ReAct cells (QWEN, REACT, HARNESS) record no token counts; their GPU time is not in these rates."}


# ---------------------------------------------------------------------------
# Gate, markdown, CLI
# ---------------------------------------------------------------------------

def decide(lag, thr):
    unis = lag["universes"]
    eff = {u: {"EW": v["EW_lag_effect_pp"], "H(EW)": v["HEW_lag_effect_pp"]} for u, v in unis.items()}
    hew = [v["H(EW)"] for v in eff.values()]
    outcome = {"lag_effect_pp": eff, "mean_HEW_lag_effect_pp": float(np.mean(hew)) if hew else None,
               "tokens_per_hour": thr["tokens_per_hour"], "tokens_per_gpu_hour": thr["tokens_per_gpu_hour"],
               "jobs_24h": {b: p["jobs_24h"] for b, p in thr["plan"].items()}}
    parts = []
    if hew:
        parts.append(f"Lag effect (lag 1 minus lag 0, 2024 total return): H(EW) mean {np.mean(hew):+.2f} pp "
                     f"(range {min(hew):+.2f} to {max(hew):+.2f}) over {len(hew)} universes; EW "
                     f"{np.mean([v['EW'] for v in eff.values()]):+.2f} pp (EW reads no prices, so 0 by construction)")
    else:
        parts.append("Lag effect not computed: no ace price snapshot for any universe")
    if thr["plan"]:
        plan = ", ".join(f"{b} {p['tokens'] / 1e6:.0f}M = {p['jobs_24h']} job(s)" for b, p in thr["plan"].items())
        parts.append(f"job plan at {thr['plan_rate'] / 1e6:.2f}M tokens/hour ({thr['plan_rate_source']}): {plan}")
    else:
        parts.append("job plan not set: no cell has usable start/finish times or token counts")
    return outcome, "; ".join(parts) + "."


def markdown(lag, thr):
    lines = [f"Lag effect on the ace snapshot, window {lag['window'][0]} to {lag['window'][1]}, tickers in "
             f"{lag['reference_run']}'s order:", ""]
    rows = []
    for u, v in lag["universes"].items():
        rows.append([u, v["n_assets"], fnum(v["EW_lag0"]["total_return_pct"]), fnum(v["HEW_lag0"]["total_return_pct"]),
                     fnum(v["HEW_lag1"]["total_return_pct"]), fnum(v["HEW_lag_effect_pp"], 2, True),
                     fnum(v["HEW_lag0"]["sharpe"]), fnum(v["HEW_lag1"]["sharpe"]),
                     fnum(v["HEW_lag0"]["mean_cash_pct"], 1)])
    lines += md_table(["universe", "N", "EW %", "H(EW) lag0 %", "H(EW) lag1 %", "lag effect pp", "Sharpe lag0",
                       "Sharpe lag1", "H(EW) mean cash %"], rows)
    for u, msg in lag["missing"].items():
        lines.append(f"- {u}: {msg}")
    for u, runs in lag["ticker_sets_differ"].items():
        lines.append(f"- {u}: ticker set differs in {', '.join(runs)}")
    lines += ["", "Throughput by system (ace cells; LLM time = manifest finish minus start):", ""]
    rows = []
    for s, v in thr["by_system"].items():
        rows.append([C.SYSDIRS[s].label, f"{v['cells_timed']}/{v['cells']}", fnum(v["hours"], 1),
                     fnum(v["total"] / 1e6, 2), fnum(v["tokens_per_decision"], 0),
                     fnum((v["tokens_per_hour"] or 0) / 1e3, 1) if v["tokens_per_hour"] else "-",
                     fnum((v["completion_per_hour"] or 0) / 1e3, 1) if v["completion_per_hour"] else "-"])
    lines += md_table(["system", "timed cells", "hours", "tokens (M)", "tokens/decision", "k tokens/h",
                       "k completion/h"], rows)
    lines += ["", "By job:", ""]
    rows = []
    for j, v in thr["by_job"].items():
        rows.append([j, ",".join(v["runs"]), v["cells"], fnum(v["total"] / 1e6, 2), fnum(v["cell_hours"], 1),
                     fnum(v["span_hours"], 1), fnum(v.get("sacct_elapsed_hours"), 1), v["gpus"],
                     fnum((v.get("tokens_per_gpu_hour") or 0) / 1e3, 1) if v.get("tokens_per_gpu_hour") else "-"])
    lines += md_table(["job", "runs", "ace cells", "tokens (M)", "cell hours", "span hours", "sacct hours", "GPUs",
                       "k tokens/GPU-h"], rows)
    if thr["plan"]:
        lines += ["", "Job plan (24-hour jobs at the measured rate):", ""]
        lines += md_table(["block", "tokens (M)", "hours", "jobs"],
                          [[b, fnum(p["tokens"] / 1e6, 0), fnum(p["hours"], 1), p["jobs_24h"]]
                           for b, p in thr["plan"].items()])
    if thr.get("sacct_error"):
        lines.append(f"- sacct: {thr['sacct_error']}")
    for p in thr.get("problems", [])[:5]:
        lines.append(f"- {p}")
    lines.append(f"- {thr['note']}")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--sacct", default=None, help="sacct output (JobID,Elapsed,Start,End)")
    args = parser.parse_args(argv)
    campaign = os.path.abspath(args.campaign)
    lag = lag_effect(campaign)
    thr = throughput(campaign, args.sacct)
    outcome, decision = decide(lag, thr)
    results = {"campaign": campaign, "lag": lag, "throughput": thr, "budget_tokens": BUDGET_TOKENS}
    write_check(args.out, CHECK_ID, TITLE, outcome, decision, results, markdown(lag, thr))
    print(f"[{CHECK_ID}] {decision}")


if __name__ == "__main__":
    main()
