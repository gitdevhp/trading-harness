"""Presence vs content split of 2024 memory from the Stage 1 shadows (EXPLORATORY).

    python3 -m research.stage1.analyze_shadows SHADOWS_DIR [--boot 9999] [--seed 0]

Reads SHADOWS_DIR/<run>/<universe>.jsonl (research.stage1.shadows). For every
decision with all three variants, in percentage points of one-month net
return (after the fee on the turnover from the logged pre-trade weights):
    presence = r(placebo) - r(none)    having memory-shaped text in the prompt
    content  = r(real) - r(placebo)    what the text says, at matched length
    total    = r(real) - r(none)
Decision sets:
  * memory decisions: the real snapshot holds at least one bullet (decision 2 on);
  * first decision: the real snapshot is the empty-memory line, so the placebo
    is the same line, content is 0 by construction and presence = total =
    r(empty-memory line) - r(none). This is every cell's first decision; a later
    decision whose memory was emptied would also land here and is counted.
Inference: mean, CR1 standard error and the restricted wild cluster bootstrap
p value and 95% CI (research.common.stats.wild_cluster_bootstrap_mean, Webb
weights, B and seed from the command line), clusters = decision month, pooled
over runs and universes and per universe (and per run). Every first decision
falls in the same month, so its clusters are universes; the output says so.
Also reported: how often the real variant reproduced the logged pre_harness
exactly, its L1 distance, request and reply matches against the memlog cell's
own request log, r(real) - r(logged executed) (the same prompt asked twice: a
measure of serving noise), and how the placebos were built. Sensitivity: the
same split on decisions whose placebo met the length rule and on decisions
whose real variant reproduced the log.

Writes SHADOWS_DIR/analysis.json and SHADOWS_DIR/analysis.md. Exploratory: no
decision rule depends on these numbers, and nothing here selects a method.
"""
import argparse
import collections
import glob
import json
import math
import os

import numpy as np

from research.common import stats as S

VARIANTS = ("none", "real", "placebo")
EFFECTS = ("presence", "content", "total")
B_DEFAULT = 9999
SEED_DEFAULT = 0
MIN_CLUSTERS = 4  # fewer clusters: mean and sd only (a wild bootstrap on 2-3 clusters is not informative)


def load_rows(shadow_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(shadow_dir, "*", "*.jsonl"))):
        if path.endswith("_requests.jsonl"):
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass  # an unfinished last line; shadows.py drops it on resume
    return rows


def by_decision(rows):
    """{(run, universe, date): {variant: row}}"""
    out = collections.OrderedDict()
    for r in rows:
        out.setdefault((r["run"], r["universe"], r["date"]), {})[r["variant"]] = r
    return out


def _pp(row):
    v = row.get("net_return") if row else None
    return None if v is None else 100.0 * float(v)


def effects(decisions):
    """One dict per decision with all three returns: run, universe, date,
    month, first, presence, content, total (pp), length_ok, reproduced."""
    out = []
    for (run, uni, date), v in decisions.items():
        r = {k: _pp(v.get(k)) for k in VARIANTS}
        if any(x is None for x in r.values()):
            continue
        real = v["real"]
        placebo = v["placebo"].get("placebo") or {}
        out.append({"run": run, "universe": uni, "date": date, "month": date[:7],
                    "first": not real.get("n_bullets"), "task_idx": real.get("task_idx"),
                    "presence": r["placebo"] - r["none"], "content": r["real"] - r["placebo"],
                    "total": r["real"] - r["none"], "r_none": r["none"], "r_real": r["real"],
                    "r_placebo": r["placebo"], "length_ok": bool(placebo.get("length_ok")),
                    "placebo_rule": placebo.get("rule"), "reproduced": bool(real.get("reproduces_pre_harness"))})
    return out


def summarize(values, clusters, B=B_DEFAULT, seed=SEED_DEFAULT, cluster_name="month"):
    y = np.asarray(values, dtype=float)
    out = {"n": int(len(y)), "mean": float(y.mean()) if len(y) else None,
           "sd": float(y.std(ddof=1)) if len(y) > 1 else None, "n_clusters": len(set(clusters)),
           "n_positive": int((y > 0).sum()), "n_negative": int((y < 0).sum()),
           "clusters": cluster_name, "se": None, "t": None, "p_two": None, "ci95": None, "note": None}
    if len(y) == 0:
        out["note"] = "no observations"
    elif np.ptp(y) == 0:
        out["note"] = "every value is identical"
    elif out["n_clusters"] < MIN_CLUSTERS or len(y) < 3:
        out["note"] = f"fewer than {MIN_CLUSTERS} clusters: no bootstrap"
    else:
        w = S.wild_cluster_bootstrap_mean(y, list(clusters), B=B, seed=seed)
        out.update(se=w["se"], t=w["t"], p_two=w["p_two"], ci95=list(w["ci95"]))
    return out


def split(effs, B, seed, cluster_key="month"):
    clusters = [e[cluster_key] for e in effs]
    return {k: summarize([e[k] for e in effs], clusters, B, seed, cluster_key) for k in EFFECTS}


def reproduction(decisions):
    reals = [v["real"] for v in decisions.values() if v.get("real") and v["real"].get("proposal") is not None]
    rep = [r for r in reals if r.get("reproduces_pre_harness") is not None]
    l1 = [float(r["pre_harness_l1"]) for r in rep if r.get("pre_harness_l1") is not None]
    gap = [100.0 * (float(r["net_return"]) - float(r["logged_net_return"])) for r in reals
           if r.get("logged_net_return") is not None]

    def rate(key):
        xs = [r[key] for r in reals if r.get(key) is not None]
        return {"n": len(xs), "true": int(sum(bool(x) for x in xs)),
                "rate": (sum(bool(x) for x in xs) / len(xs)) if xs else None}

    cells = collections.OrderedDict()
    for r in rep:
        c = cells.setdefault((r["run"], r["universe"]), {"n": 0, "exact": 0, "max_l1": 0.0})
        c["n"] += 1
        c["exact"] += int(bool(r["reproduces_pre_harness"]))
        c["max_l1"] = max(c["max_l1"], float(r.get("pre_harness_l1") or 0.0))
    return {
        "exact": rate("reproduces_pre_harness"),
        "first_request_matches_log": rate("first_request_matches_log"),
        "requests_match_log": rate("requests_match_log"),
        "replies_match_log": rate("replies_match_log"),
        "l1_pp": {"mean": float(np.mean(l1)) if l1 else None, "max": float(np.max(l1)) if l1 else None},
        "real_minus_logged_pp": {"n": len(gap), "mean": float(np.mean(gap)) if gap else None,
                                 "sd": float(np.std(gap, ddof=1)) if len(gap) > 1 else None,
                                 "max_abs": float(np.max(np.abs(gap))) if gap else None,
                                 "share_zero": float(np.mean(np.abs(gap) < 1e-12)) if gap else None},
        "by_cell": [{"run": k[0], "universe": k[1], **v} for k, v in cells.items()],
    }


def placebo_stats(decisions):
    rules, ranks, ratios = collections.Counter(), collections.Counter(), []
    for v in decisions.values():
        p = (v.get("placebo") or {}).get("placebo") or {}
        if not p:
            continue
        rules[p.get("rule")] += 1
        if p.get("donor_rank") is not None:
            ranks[p["donor_rank"]] += 1
        real_chars = p.get("real_chars")
        if p.get("rule") in ("same_date", "over_length") and real_chars:
            ratios.append(v["placebo"]["chars"] / real_chars)
    return {"rules": dict(rules), "donor_rank": {str(k): n for k, n in sorted(ranks.items())},
            "length_ratio": {"n": len(ratios), "mean": float(np.mean(ratios)) if ratios else None,
                             "min": float(np.min(ratios)) if ratios else None,
                             "max": float(np.max(ratios)) if ratios else None}}


def analyse(shadow_dir, B=B_DEFAULT, seed=SEED_DEFAULT):
    shadow_dir = os.path.abspath(shadow_dir)
    rows = load_rows(shadow_dir)
    decs = by_decision(rows)
    effs = effects(decs)
    mem = [e for e in effs if not e["first"]]
    first = [e for e in effs if e["first"]]
    out = {
        "label": "EXPLORATORY (Stage 1). No decision rule depends on these numbers.",
        "dir": shadow_dir, "B": B, "seed": seed, "units": "percentage points of one-month net return",
        "n_rows": len(rows), "n_decisions": len(decs), "n_complete": len(effs),
        "n_memory_decisions": len(mem), "n_first_decisions": len(first),
        "runs": sorted({e["run"] for e in effs}), "universes": sorted({e["universe"] for e in effs}),
        "pooled": split(mem, B, seed),
        "by_universe": {u: split([e for e in mem if e["universe"] == u], B, seed)
                        for u in sorted({e["universe"] for e in mem})},
        "by_run": {r: split([e for e in mem if e["run"] == r], B, seed) for r in sorted({e["run"] for e in mem})},
        "first_decision": {"total": summarize([e["total"] for e in first], [e["universe"] for e in first], B, seed,
                                              "universe"),
                           "content_max_abs": max((abs(e["content"]) for e in first), default=None),
                           "n_not_first_task": sum(1 for e in first if e.get("task_idx") not in (0, None)),
                           "note": "content is 0 by construction (the placebo is the same empty-memory line); "
                                   "clusters are universes because every first decision is in the same month"},
        "sensitivity": {"length_ok": split([e for e in mem if e["length_ok"]], B, seed),
                        "reproduced": split([e for e in mem if e["reproduced"]], B, seed)},
        "reproduction": reproduction(decs),
        "placebo": placebo_stats(decs),
        "variant_means_pp": {k: (float(np.mean([e[f"r_{k}"] for e in mem])) if mem else None) for k in VARIANTS},
    }
    return out


def _f(x, nd=3):
    if x is None:
        return ""
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return str(x)
    return f"{x:.{nd}f}"


def _ci(ci):
    return "" if not ci else f"[{_f(ci[0])}, {_f(ci[1])}]"


def _effect_rows(name, block):
    rows = []
    for k in EFFECTS:
        s = block[k]
        rows.append(f"| {name} | {k} | {s['n']} | {s['n_clusters']} | {_f(s['mean'])} | {_f(s['sd'])} | "
                    f"{_f(s['se'])} | {_f(s['p_two'])} | {_ci(s['ci95'])} | "
                    f"{s['note'] or ''} |")
    return rows


def to_markdown(res):
    head = "| set | effect | n | clusters | mean | sd | se | p (two-sided, WCR) | 95% CI | note |"
    sep = "|---|---|---|---|---|---|---|---|---|---|"
    lines = ["# Memory shadows: presence vs content (Stage 1, EXPLORATORY)", "",
             res["label"], "",
             f"Source: `{res['dir']}`. Units: {res['units']}. presence = r(placebo) - r(none), "
             f"content = r(real) - r(placebo), total = r(real) - r(none). Month-clustered wild bootstrap "
             f"(Webb weights, B = {res['B']}, seed {res['seed']}).", "",
             f"Rows {res['n_rows']}; decisions {res['n_decisions']}; with all three variants {res['n_complete']} "
             f"({res['n_memory_decisions']} with memory bullets, {res['n_first_decisions']} first decisions). "
             f"Runs: {', '.join(res['runs'])}. Universes: {', '.join(res['universes'])}.", "",
             "## Pooled over runs and universes (decisions with memory bullets)", "", head, sep]
    lines += _effect_rows("pooled", res["pooled"])
    vm = res["variant_means_pp"]
    lines += ["", f"Mean one-month net return by variant (pp): none {_f(vm['none'])}, real {_f(vm['real'])}, "
                  f"placebo {_f(vm['placebo'])}.", "", "## Per universe", "", head, sep]
    for u, block in res["by_universe"].items():
        lines += _effect_rows(u, block)
    lines += ["", "## Per run", "", head, sep]
    for r, block in res["by_run"].items():
        lines += _effect_rows(r, block)
    fd = res["first_decision"]
    s = fd["total"]
    lines += ["", "## First decision (the empty-memory line vs no memory block)", "",
              f"{fd['note']}. Decisions in this set that are not a cell's first decision (memory emptied "
              f"later): {fd['n_not_first_task']}.", "",
              "| effect | n | positive / negative | clusters | mean | sd | se | p (two-sided, WCR) | 95% CI | note |",
              "|---|---|---|---|---|---|---|---|---|---|",
              f"| total = presence | {s['n']} | {s['n_positive']} / {s['n_negative']} | "
              f"{s['n_clusters']} ({s['clusters']}) | {_f(s['mean'])} | "
              f"{_f(s['sd'])} | {_f(s['se'])} | {_f(s['p_two'])} | "
              f"{_ci(s['ci95'])} | "
              f"{s['note'] or ''} |", "",
              "## Sensitivity", "", head, sep]
    lines += _effect_rows("placebo length rule met", res["sensitivity"]["length_ok"])
    lines += _effect_rows("real variant reproduced the log", res["sensitivity"]["reproduced"])
    rp = res["reproduction"]
    g = rp["real_minus_logged_pp"]

    def rate(x):
        return f"{x['true']} of {x['n']}" + (f" ({100 * x['rate']:.1f}%)" if x["rate"] is not None else "")

    lines += ["", "## Reproduction of the logged decisions by the real variant", "",
              "| measure | value |", "|---|---|",
              f"| proposal equals the logged pre_harness exactly | {rate(rp['exact'])} |",
              f"| first Solver request identical to the memlog log | {rate(rp['first_request_matches_log'])} |",
              f"| all Solver requests identical to the memlog log | {rate(rp['requests_match_log'])} |",
              f"| all Solver replies identical to the memlog log | {rate(rp['replies_match_log'])} |",
              f"| L1 to the logged pre_harness, mean / max (pp) | {_f(rp['l1_pp']['mean'])} / {_f(rp['l1_pp']['max'])} |",
              f"| r(real) - r(logged), n / mean / sd / max abs (pp) | {g['n']} / {_f(g['mean'])} / {_f(g['sd'])} / "
              f"{_f(g['max_abs'])} |",
              f"| share of decisions with r(real) = r(logged) | {_f(g['share_zero'])} |", "",
              "| run | universe | decisions | exact | max L1 (pp) |", "|---|---|---|---|---|"]
    for c in rp["by_cell"]:
        lines.append(f"| {c['run']} | {c['universe']} | {c['n']} | {c['exact']} | {_f(c['max_l1'])} |")
    pb = res["placebo"]
    lr = pb["length_ratio"]
    lines += ["", "## Placebo construction", "",
              f"Rules: {', '.join(f'{k} {v}' for k, v in sorted(pb['rules'].items(), key=lambda kv: str(kv[0])))}. "
              f"Donor rank (1 = next universe in the rotation): "
              f"{', '.join(f'{k}: {v}' for k, v in pb['donor_rank'].items()) or 'none'}. "
              f"Placebo length / real length: mean {_f(lr['mean'])}, min {_f(lr['min'])}, max {_f(lr['max'])} "
              f"(n {lr['n']}).", ""]
    return "\n".join(lines)


def write(res, shadow_dir):
    js = os.path.join(shadow_dir, "analysis.json")
    md = os.path.join(shadow_dir, "analysis.md")
    with open(js, "w") as f:
        json.dump(res, f, indent=2)
    with open(md, "w") as f:
        f.write(to_markdown(res))
    return js, md


def main(argv=None):
    p = argparse.ArgumentParser(description="Presence vs content split from the Stage 1 shadows (exploratory).")
    p.add_argument("dir", help="shadows output directory (research.stage1.shadows --out)")
    p.add_argument("--boot", type=int, default=B_DEFAULT)
    p.add_argument("--seed", type=int, default=SEED_DEFAULT)
    args = p.parse_args(argv)
    res = analyse(args.dir, B=args.boot, seed=args.seed)
    js, md = write(res, os.path.abspath(args.dir))
    pooled = res["pooled"]
    print(f"[analyze_shadows] {res['n_memory_decisions']} memory decisions: "
          + ", ".join(f"{k} {_f(pooled[k]['mean'])} pp" for k in EFFECTS) + f" -> {md}")
    return res


if __name__ == "__main__":
    main()
