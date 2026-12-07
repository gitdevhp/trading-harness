"""Step 0.7: same-state noise between debate rounds.

    python3 -m research.step0.same_state_noise --campaign C --out OUT

In every cell with several rounds at one state (debater, debater_stop, dual,
remo, autogov, adap), the one-month net return of each round's harnessed
proposal at that state: rounds[].harnessed when logged, else
ConvictionHarness (research.common.harness_replay.ace_apply) on
rounds[].allocations at the decision date, on the ace snapshot. Fees are
charged from the logged pre-trade weights, so every round of a state starts
from the same holdings. d12 = r(round 1) - r(round 2) in pp/month, and the
same for every round pair. Each state is held from its decision date to the
engine's next decision date (the last one to the last trading day), taken from
the engine calendar, not from the cell's next logged decision, so a cell that
stopped early still gives one-month returns. Cells whose manifest status is
not 'complete' are included (each logged state is a valid same-state
measurement) and named in the notes and in the outcome.

Runs follow the 0.1 verdicts (OUT/0.1_integrity.json, or --integrity PATH),
as research.step0.ladder.select_runs applies them: a run 0.1 excludes leaves
the pooled numbers (0.1 covers all 2024 inference, so it takes precedence over
"every run" in the 0.7 rule); a run kept but flagged stays in, and
sigma_shadow without it is shown alongside.

sigma_shadow = SD (ddof 1) of d12 over all states pooled; the 0.7 rule of
research/step0/gates.md adds 2 staggered streams if it exceeds 1.4 pp/month.
Also reports month-clustered summaries (between- and within-month SD, the
wild cluster bootstrap mean of d12) and breakdowns by system and universe.
Writes OUT/0.7_same_state_noise.json and OUT/0.7_same_state_noise.md.
"""
import argparse
import collections
import itertools
import math
import os
import types

import numpy as np

from research.common import campaign as C
from research.common import stats as S
from research.common.harness_replay import ace_apply
from research.step0.report import fnum, list_cells_safe, md_table, write_check

CHECK_ID = "0.7_same_state_noise"
TITLE = "Same-state noise between debate rounds (sigma_shadow)"
SYSDIRS = ("debater", "debater_stop", "dual", "remo", "autogov", "adap")
THRESHOLD_PP = 1.4
B = 9999


def _sd(x):
    x = np.asarray(x, dtype=float)
    return float(np.std(x, ddof=1)) if len(x) > 1 else None


def cell_states(cell, notes):
    """Rows {run, universe, sysdir, date, month, n_rounds, r {round: pp}, harnessed_logged} for one cell."""
    loaded = cell.load()
    decs = loaded.get("decisions")
    if not decs:
        notes.append(f"{cell.run}/{cell.universe}/{cell.sysdir}: no decisions.jsonl")
        return [], None
    multi = [d for d in decs if sum(1 for r in d.get("rounds") or [] if r.get("allocations")) >= 2]
    if not multi:
        return [], None
    try:
        u = C.universe_for_cell(cell, loaded=loaded)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        notes.append(f"{cell.run}/{cell.universe}/{cell.sysdir}: no universe ({str(exc).splitlines()[0]})")
        return [], None
    start, end = C.cell_window(cell, loaded)
    days = u.common_trading_days(start, end)
    calendar = C.decision_dates_from_days(days)
    status = (loaded.get("manifest") or {}).get("status")
    if status != "complete":
        notes.append(f"{cell.run}/{cell.universe}/{cell.sysdir}: manifest status {status!r} "
                     f"({len(decs)} of {len(calendar)} decisions logged); its states are included")
    replay_err = 0.0
    rows = []
    for i, d in enumerate(decs):
        rounds = [r for r in d.get("rounds") or [] if r.get("allocations")]
        if len(rounds) < 2:
            continue
        d0 = d["date"]
        if d0 not in calendar:
            notes.append(f"{cell.run}/{cell.universe}/{cell.sysdir}: {d0} is not an engine decision date; skipped")
            continue
        d1 = C.next_date(calendar, d0) or days[-1]
        if d1 == d0:
            continue
        rets = C.period_returns(u, d0, d1)
        pre = d.get("pre_weights") or {}
        r_pp, logged = {}, True
        for rd in rounds:
            harnessed = rd.get("harnessed")
            if harnessed is None:
                logged = False
                harnessed = ace_apply(u, rd["allocations"], d0, d.get("portfolio_value", 1e6))
            elif rd is rounds[0]:  # check the snapshot reproduces what the cell logged
                again = ace_apply(u, rd["allocations"], d0, d.get("portfolio_value", 1e6))
                replay_err = max(replay_err, C.l1_pp(again, harnessed))
            r_pp[int(rd.get("round") or len(r_pp) + 1)] = 100.0 * C.net_return(harnessed, pre, rets)
        rows.append({"run": cell.run, "universe": cell.universe, "sysdir": cell.sysdir, "date": d0, "next": d1,
                     "month": d0[:7], "n_rounds": len(rounds), "r": r_pp, "harnessed_logged": logged,
                     "cell_complete": status == "complete"})
    return rows, replay_err


def pair_stats(rows, a, b):
    """d = r(round a) - r(round b) over the states that have both rounds. A
    non-finite d (a missing price) is dropped and counted in
    n_dropped_nonfinite: research.common.stats refuses non-finite values."""
    both = [row for row in rows if a in row["r"] and b in row["r"]]
    d_all = [row["r"][a] - row["r"][b] for row in both]
    keep = [math.isfinite(x) for x in d_all]
    d = [x for x, k in zip(d_all, keep) if k]
    months = [row["month"] for row, k in zip(both, keep) if k]
    out = {"pair": f"{a}-{b}", "n": len(d), "n_dropped_nonfinite": len(d_all) - len(d),
           "mean": float(np.mean(d)) if d else None, "sd": _sd(d),
           "mean_abs": float(np.mean(np.abs(d))) if d else None,
           "share_zero": float(np.mean(np.abs(np.asarray(d)) < 1e-9)) if d else None}
    return out, d, months


def month_summary(d, months):
    """Between-month SD (of month means), pooled within-month SD, and the
    wild cluster bootstrap mean of d (month clusters)."""
    by = collections.defaultdict(list)
    for x, m in zip(d, months):
        by[m].append(x)
    means = {m: float(np.mean(v)) for m, v in sorted(by.items())}
    resid = [x - means[m] for x, m in zip(d, months)]
    dof = len(d) - len(by)
    within = math.sqrt(sum(r * r for r in resid) / dof) if dof > 0 else None
    out = {"n_months": len(by), "month_means": means, "month_n": {m: len(v) for m, v in sorted(by.items())},
           "sd_between_months": _sd(list(means.values())), "sd_within_months": within, "wcb": None}
    if len(by) >= 2 and len(d) >= 3:
        out["wcb"] = S.wild_cluster_bootstrap_mean(d, months, B=B, seed=0)
    return out


def collect_states(campaign_dir):
    """(rows, notes, replay errors) for every listed cell of every run."""
    rows, notes, replay = [], [], {}
    cells = list_cells_safe(os.path.abspath(campaign_dir), notes, sysdirs=SYSDIRS)
    for cell in cells:
        r, err = cell_states(cell, notes)
        rows += r
        if err is not None:
            replay[f"{cell.run}/{cell.universe}/{cell.sysdir}"] = err
    return rows, notes, replay


def run_selection(campaign_dir, out_dir, integrity=None):
    """gates.md 0.1 applied to this check (research.step0.ladder.select_runs)."""
    from research.step0 import ladder as L
    runs = C.list_runs(campaign_dir)
    info = {}
    for r in runs:
        try:
            info[r] = C.read_run(os.path.join(campaign_dir, r))
        except Exception:  # noqa: BLE001  an unreadable run dir: no patch information
            info[r] = {}
    return L.select_runs(types.SimpleNamespace(runs=runs, run_info=info), out_dir, integrity=integrity)


def analyse(campaign_dir, runs=None, collected=None):
    """Statistics over the states of the given runs (None: every run).
    collected: the output of collect_states, to reuse it for several run sets."""
    campaign_dir = os.path.abspath(campaign_dir)
    rows, notes, replay = collected if collected is not None else collect_states(campaign_dir)
    if runs is not None:
        keep = set(runs)
        rows = [r for r in rows if r["run"] in keep]
        replay = {k: v for k, v in replay.items() if k.split("/")[0] in keep}
    max_round = max((max(row["r"]) for row in rows), default=0)
    pairs = {}
    for a, b in itertools.combinations(range(1, max_round + 1), 2):
        st, d, months = pair_stats(rows, a, b)
        if st["n"]:
            pairs[st["pair"]] = st
    _, d12, m12 = pair_stats(rows, 1, 2)
    res = {"campaign": campaign_dir, "systems": list(SYSDIRS), "n_cells": len({(r["run"], r["universe"], r["sysdir"])
                                                                              for r in rows}),
           "n_states": len(rows), "pairs": pairs, "sigma_shadow": _sd(d12), "n_d12": len(d12),
           "month_clustered": month_summary(d12, m12) if d12 else None,
           "harnessed_logged_share": (sum(r["harnessed_logged"] for r in rows) / len(rows)) if rows else None,
           "harness_replay_max_l1_pp": max(replay.values()) if replay else None, "harness_replay_by_cell": replay,
           "notes": notes, "states": rows}
    for key in ("sysdir", "universe", "run"):
        groups = collections.defaultdict(list)
        for row in rows:
            if 1 in row["r"] and 2 in row["r"]:
                groups[row[key]].append(row["r"][1] - row["r"][2])
        res[f"by_{key}"] = {g: {"n": len(v), "sd": _sd(v), "mean": float(np.mean(v))} for g, v in groups.items()}
    return res


def decide(res):
    sig = res["sigma_shadow"]
    outcome = {"sigma_shadow_pp": sig, "n_states": res["n_d12"], "threshold_pp": THRESHOLD_PP}
    inc = sorted({f"{r['run']}/{r['universe']}/{r['sysdir']}" for r in res.get("states") or []
                  if not r.get("cell_complete", True)})
    if inc:
        outcome["states_from_incomplete_cells"] = sum(1 for r in res["states"] if not r.get("cell_complete", True))
        outcome["incomplete_cells"] = inc
    if sig is None:
        skipped = len(res.get("notes") or [])
        return outcome, ("not applicable: fewer than 2 states with two harnessed round proposals "
                         f"({res['n_d12']} found)" + (f"; {skipped} cell(s) could not be read (see notes)"
                                                     if skipped else ""))
    extra = (f" ({outcome['states_from_incomplete_cells']} of these states come from {len(inc)} cell(s) whose "
             f"manifest is not 'complete': {', '.join(inc[:3])}{' ...' if len(inc) > 3 else ''})" if inc else "")
    if sig > THRESHOLD_PP:
        return outcome, (f"sigma_shadow = {sig:.2f} pp/month > 1.4 over {res['n_d12']} states{extra}: add 2 "
                         f"staggered streams (starting Mar 2025 and Jul 2025) for BASE, MEM and SAGE in the "
                         f"held-out study.")
    return outcome, (f"sigma_shadow = {sig:.2f} pp/month <= 1.4 over {res['n_d12']} states{extra}: keep the 3 "
                     f"planned streams.")


def run(campaign_dir, out_dir, integrity=None):
    """(results, outcome, decision) with the 0.1 run selection applied."""
    sel = run_selection(campaign_dir, out_dir, integrity)
    collected = collect_states(campaign_dir)
    res = analyse(campaign_dir, sel["primary"], collected)
    outcome, decision = decide(res)
    outcome["runs"] = list(sel["primary"])
    res["run_selection"] = sel
    if sel["excluded"]:
        decision = (f"0.1 excludes {', '.join(sel['excluded'])}, so its states are left out. " + decision)
    if sel["alongside"]:
        alt = analyse(campaign_dir, sel["alongside"], collected)
        a_outcome, a_decision = decide(alt)
        sig, a_sig = outcome["sigma_shadow_pp"], a_outcome["sigma_shadow_pp"]
        differ = (sig is None) != (a_sig is None) or (
            sig is not None and (sig > THRESHOLD_PP) != (a_sig > THRESHOLD_PP))
        outcome["alongside"] = {"runs": list(sel["alongside"]), "without": list(sel["flagged"]),
                                "sigma_shadow_pp": a_sig, "n_states": a_outcome["n_states"],
                                "decision": a_decision, "decisions_differ": bool(differ)}
        label = f"without {', '.join(sel['flagged'])} (runs {', '.join(sel['alongside'])}, as gates.md 0.1 requires)"
        decision += (f" Alongside, {label}: sigma_shadow = "
                     + (f"{a_sig:.2f}" if a_sig is not None else "not available")
                     + (", and the decision DIFFERS: " + a_decision if differ else ", the same decision."))
    return res, outcome, decision


def markdown(res):
    lines = [f"{res['n_states']} states with at least two round proposals in {res['n_cells']} cells; harnessed "
             f"proposals logged in {fnum(100 * (res['harnessed_logged_share'] or 0), 0)}% of states (the rest "
             f"replayed with ConvictionHarness on the ace snapshot). Replay check against logged harnessed "
             f"round 1: max L1 {fnum(res['harness_replay_max_l1_pp'], 6)} pp.", ""]
    rows = [[p, s["n"], fnum(s["mean"], 3, True), fnum(s["sd"], 3), fnum(s["mean_abs"], 3),
             fnum(100 * s["share_zero"], 0) + "%" if s["share_zero"] is not None else "-"]
            for p, s in res["pairs"].items()]
    lines += md_table(["rounds", "states", "mean d (pp)", "SD d (pp/month)", "mean abs d", "identical"], rows)
    mc = res["month_clustered"]
    if mc:
        w = mc["wcb"] or {}
        lines += ["", f"d12 month-clustered: {mc['n_months']} months, SD between month means "
                      f"{fnum(mc['sd_between_months'], 3)}, pooled within-month SD {fnum(mc['sd_within_months'], 3)}; "
                      f"mean {fnum(w.get('mean'), 3, True)} pp, CR1 se {fnum(w.get('se'), 3)}, "
                      f"wild cluster bootstrap p (two-sided) {fnum(w.get('p_two'), 3)}."]
    for key, name in (("by_sysdir", "system"), ("by_universe", "universe"), ("by_run", "run")):
        rows = [[C.SYSDIRS[g].label if key == "by_sysdir" else g, v["n"], fnum(v["mean"], 3, True), fnum(v["sd"], 3)]
                for g, v in res[key].items()]
        if rows:
            lines += ["", f"d12 by {name}:", ""] + md_table([name, "states", "mean (pp)", "SD (pp/month)"], rows)
    for n in res["notes"][:5]:
        lines.append(f"- {n}")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--integrity", default=None,
                        help="0.1_integrity.json with the run verdicts (default OUT/0.1_integrity.json)")
    args = parser.parse_args(argv)
    res, outcome, decision = run(args.campaign, args.out, args.integrity)
    lines = markdown(res)
    lines.insert(0, f"Runs: {', '.join(outcome['runs']) or 'none'} ({res['run_selection']['source']}: "
                    f"{res['run_selection']['note']}).")
    alt = outcome.get("alongside")
    if alt:
        lines.insert(1, f"Alongside, without {', '.join(alt['without'])}: sigma_shadow "
                        f"{fnum(alt['sigma_shadow_pp'], 2)} pp/month over {alt['n_states']} states.")
    write_check(args.out, CHECK_ID, TITLE, outcome, decision, res, lines)
    print(f"[{CHECK_ID}] {decision}")


if __name__ == "__main__":
    main()
