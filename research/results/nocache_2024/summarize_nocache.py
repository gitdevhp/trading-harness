"""Summary of the deterministic rerun (prefix caching off) of HARNESS+DEBATER, DEBATER+STOP, DUAL, ADAP.
Input: run{1,2,3}_table.tsv (make_table output pasted from the cluster). Output: summary.md, summary.json.
Cell-level statistics are descriptive: the 18 cells are 6 overlapping universes x 3 label orders."""
import csv, json, math, statistics as st, sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
U = ['tech18', 'mag7', 'balanced15', 'sp30', 'diversified40', 'volatile25']
S = ['HARNESS+DEBATER', 'DEBATER+STOP', 'DUAL', 'ADAP']
R = (1, 2, 3)
rows = {}
for r in R:
    with open(os.path.join(HERE, f"run{r}_table.tsv")) as f:
        for x in csv.DictReader(f.read().splitlines()[1:], delimiter='\t'):
            rows[(x['System'], x['Universe'], r)] = x
assert len(rows) == 72, len(rows)
g = lambda s, u, r, k: float(rows[(s, u, r)][k])
cells = [(u, r) for u in U for r in R]
out = {"systems": {}, "pairs": {}}
for s in S:
    ret = [g(s, u, r, 'TotalRet%') for u, r in cells]
    runmeans = [st.mean(g(s, u, r, 'TotalRet%') for u in U) for r in R]
    out["systems"][s] = {
        "mean_total_return_pct": round(st.mean(ret), 2),
        "sd_of_run_means_pp": round(st.stdev(runmeans), 2),
        "median_within_universe_run_sd_pp": round(st.median(st.stdev(g(s, u, r, 'TotalRet%') for r in R) for u in U), 2),
        "mean_sharpe": round(st.mean(g(s, u, r, 'Sharpe') for u, r in cells), 2),
        "mean_ann_vol_pct": round(st.mean(g(s, u, r, 'AnnVol%') for u, r in cells), 2),
        "mean_total_tokens_k": round(st.mean(g(s, u, r, 'Total_Tokens') for u, r in cells) / 1000, 1),
        "mean_llm_calls": round(st.mean(g(s, u, r, 'LLM_Calls') for u, r in cells), 1),
        "per_universe_mean_return_pct": {u: round(st.mean(g(s, u, r, 'TotalRet%') for r in R), 2) for u in U},
        "per_universe_mean_tokens_k": {u: round(st.mean(g(s, u, r, 'Total_Tokens') for r in R) / 1000, 1) for u in U},
    }
def pair(a, b):
    d = [g(a, u, r, 'TotalRet%') - g(b, u, r, 'TotalRet%') for u, r in cells]
    ta = st.mean(g(a, u, r, 'Total_Tokens') for u, r in cells); tb = st.mean(g(b, u, r, 'Total_Tokens') for u, r in cells)
    per = [1 - g(a, u, r, 'Total_Tokens') / g(b, u, r, 'Total_Tokens') for u, r in cells]
    same = sum(all(rows[(a, u, r)][k] == rows[(b, u, r)][k] for k in ('TotalRet%', 'AnnVol%', 'Sharpe', 'MaxDD%')) for u, r in cells)
    half = 1.96 * st.stdev(d) / math.sqrt(len(d))
    return {"mean_return_diff_pp": round(st.mean(d), 2), "sd_pp": round(st.stdev(d), 2),
            "normal_95_interval_pp": [round(st.mean(d) - half, 2), round(st.mean(d) + half, 2)],
            "cells_higher": sum(x > 0 for x in d), "cells_lower": sum(x < 0 for x in d), "cells_equal": sum(x == 0 for x in d),
            "cells_identical_metrics": same, "token_saving_pct": round(100 * (1 - ta / tb), 1),
            "token_saving_range_pct": [round(100 * min(per), 1), round(100 * max(per), 1)],
            "cells_fewer_tokens": sum(x > 0 for x in per),
            "sharpe_diff": round(st.mean(g(a, u, r, 'Sharpe') for u, r in cells) - st.mean(g(b, u, r, 'Sharpe') for u, r in cells), 2)}
for a, b in [('DEBATER+STOP', 'HARNESS+DEBATER'), ('ADAP', 'DUAL'), ('DUAL', 'HARNESS+DEBATER'), ('ADAP', 'DEBATER+STOP')]:
    out["pairs"][f"{a} - {b}"] = pair(a, b)
out["adap_equals_debater_stop_cells"] = [f"{u} run{r}" for u, r in cells if rows[('ADAP', u, r)]['TotalRet%'] == rows[('DEBATER+STOP', u, r)]['TotalRet%']]
campaign = {"HARNESS+DEBATER": 52.80, "DEBATER+STOP": 47.89, "DUAL": 45.14, "ADAP": 47.69}  # paper/finance_facts.md F047-F052, prefix caching on
out["campaign_prefix_caching_on_mean_return_pct"] = campaign
with open(os.path.join(HERE, "summary.json"), "w") as f:
    json.dump(out, f, indent=1)
L = ["# Deterministic rerun, prefix caching off (2024, 6 universes x 3 label orders)", "",
     "Source: run{1,2,3}_table.tsv (campaign_2024_nocache on the cluster, jobs 11831756, 11831776 and the run-1 job before them).",
     "Cell-level statistics are descriptive: 18 cells = 6 overlapping universes x 3 label orders, not independent draws.", "",
     "| System | Return % | SD of run means | Sharpe | Vol % | Tokens (k/universe) | Calls | Campaign return % (caching on) |", "|---|---|---|---|---|---|---|---|"]
for s in S:
    v = out["systems"][s]
    L.append(f"| {s} | {v['mean_total_return_pct']} | {v['sd_of_run_means_pp']} | {v['mean_sharpe']} | {v['mean_ann_vol_pct']} | {v['mean_total_tokens_k']} | {v['mean_llm_calls']} | {campaign[s]} |")
L += ["", "| Pair (a - b) | Return diff pp | 95% normal interval | cells a>b / a<b / equal | identical-metric cells | token saving of a | range | Sharpe diff |", "|---|---|---|---|---|---|---|---|"]
for k, p in out["pairs"].items():
    L.append(f"| {k} | {p['mean_return_diff_pp']} | [{p['normal_95_interval_pp'][0]}, {p['normal_95_interval_pp'][1]}] | {p['cells_higher']} / {p['cells_lower']} / {p['cells_equal']} | {p['cells_identical_metrics']} | {p['token_saving_pct']}% | {p['token_saving_range_pct'][0]}% to {p['token_saving_range_pct'][1]}% | {p['sharpe_diff']} |")
L += ["", f"ADAP's return equals DEBATER+STOP's in: {', '.join(out['adap_equals_debater_stop_cells'])}.", "",
      "Per-universe mean return (%):", "", "| System | " + " | ".join(U) + " |", "|---|" + "---|" * len(U)]
for s in S:
    L.append(f"| {s} | " + " | ".join(str(out['systems'][s]['per_universe_mean_return_pct'][u]) for u in U) + " |")
open(os.path.join(HERE, "summary.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
