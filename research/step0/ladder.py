"""Step 0.4: the no-LLM ladder and the harness-strength sweep.

    python3 -m research.step0.ladder --campaign C --out OUT [--boot 9999] [--seed 0]
        [--exclude_runs run1 ...] [--integrity OUT/0.1_integrity.json]

Writes OUT/0.4_ladder.json and OUT/0.4_ladder.md (0.4_ladder_excl_<runs> with
--exclude_runs).

Runs (gates.md 0.1, select_runs): without --exclude_runs the module reads the
0.1 verdicts (default OUT/0.1_integrity.json, which the Step 0 driver writes
first). A run with verdict "exclude" leaves every number; runs kept but flagged
("keep_flagged", "unverifiable") stay in the primary numbers and the whole
analysis is repeated without them and shown alongside (gate.outcome.alongside,
results.alongside), with any sub-decision that differs named in gate.decision.
Without a 0.1 output, the runs that saved a git_diff patch are the flagged ones.

Cells: only complete cells that cover their window enter (Campaign.usable);
every skipped cell is named in results.missing.

Per ace decision, at the cell's own logged state (pre_weights, portfolio value)
and with one-month NET returns from the decision date to the next decision date
(the last decision holds to the last trading day), net of the 15 bps fee on the
turnover from that state's pre_weights:

    r_EW         equal weight
    r_H(EW)      ConvictionHarness applied to equal weight at that state
    r_H(p1)      the round-1 Solver proposal through the harness
    r_H(p_final) the final pre_harness proposal through the harness
    r_exec       the executed weights
    OVERLAY   = r_H(EW) - r_EW
    SELECTION = r_H(p1) - r_H(EW)
    DEBATE    = r_H(p_final) - r_H(p1)

Integrity: r_H(p_final) must equal r_exec within 1e-9 (the harness is
stateless and every 2024 cell used it with its logged risk_params); every
mismatch is listed. Systems without debate rounds (memory, base) have p1 =
p_final, so DEBATE = 0.

HARNESS (ReAct/yesharnessgpt.py) cells: the state comes from replaying the
cell's own weights on its own price snapshot (source yesharnessgpt); the
increment HARNESS - H(EW) uses the script's own harness (harness_replay.
react_apply) on equal weight at HARNESS's state. Its pre-overlay proposal is
rebuilt as p proportional to x / f (harness_replay.pre_overlay_from_executed);
the proposal's cash level is recovered when the harness output identifies it
(vol targeting not binding), otherwise the proposal is taken as fully invested
(any level gives the same executed weights in that case).

Path level, per universe and run: EW and H(EW) full backtests on the ace
snapshot (engine_monthly accounting) next to every system's total return from
its own results file.

Harness-strength sweep: harness_replay.LambdaHarness with lam in
{0, .25, .5, .75, 1} and the exposure stages on or off, applied to every logged
final proposal and round-1 proposal at its own state. Memory systems minus their
twins at each lam are PATH-LEVEL comparisons: each system is evaluated at its
own states, paired by (run, universe, decision month).

The module also holds the per-decision machinery the other Step 0 b modules
reuse (Campaign, decision_rows, HarnessCache, ci_mean, write_check).
"""
import argparse
import copy
import datetime
import json
import math
import os
import sys

import numpy as np
import pandas as pd

from research.common import campaign as C
from research.common import harness_replay as H
from research.common import stats as S

CHECK_ID = "0.4_ladder"
TITLE = "No-LLM ladder and harness-strength sweep"
FEE = C.FEE_RATE
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)
INTEGRITY_TOL = 1e-9

# The decision rule is quoted from research/step0/gates.md (heading 0.4_ladder) by
# research.step0.report.write_check; gate_rule(CHECK_ID) returns it.


# ===========================================================================
# Shared machinery (used by memory_mechanism, regime_evidence, lesson_backtest)
# ===========================================================================

MEMORY_SYSDIRS = ("memory", "memlog", "dual", "remo", "autogov", "adap")
# memlog is a logged rerun of HARNESS+MEMORY. It is reported as its own pair,
# but in pooled statistics and gates it stands in for memory only in a
# (run, universe) without memory data, so no system is counted twice.
RERUN_OF = {"memlog": "memory"}


def twins_for(sysdir):
    """Memoryless twins of a memory system, in order of preference (memlog
    is a rerun of HARNESS+MEMORY and shares its twins)."""
    if sysdir == "memlog":
        return C.TWINS["memory"]
    return C.TWINS.get(sysdir, ())


def pooled_in(sysdir, run, universe, present):
    """Whether (sysdir, run, universe) enters a pooled memory statistic.
    present: set of (sysdir, run, universe) that have data in that statistic."""
    orig = RERUN_OF.get(sysdir)
    return orig is None or (orig, run, universe) not in present


# ---------------------------------------------------------------------------
# Runs (gates.md 0.1)
# ---------------------------------------------------------------------------

INTEGRITY_FILE = "0.1_integrity.json"


def variant_suffix(exclude_runs):
    """Check-id suffix of an explicit --exclude_runs variant (as regime_evidence.check_id)."""
    return "_excl_" + "_".join(sorted(exclude_runs)) if exclude_runs else ""


def read_integrity_verdicts(path):
    """{run: verdict} from a 0.1_integrity.json (gate.outcome[run].verdict),
    or None when the file is missing or unreadable."""
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    out = {}
    for run, v in (((data or {}).get("gate") or {}).get("outcome") or {}).items():
        if isinstance(v, dict) and v.get("verdict"):
            out[run] = v["verdict"]
    return out


def select_runs(camp, out_dir, exclude_runs=None, integrity=None):
    """gates.md 0.1 applied to one check. Returns {primary, alongside,
    excluded, flagged, source, note}:
    - explicit exclude_runs (CLI --exclude_runs): primary = the other runs,
      nothing alongside (the caller suffixes the check id);
    - otherwise the 0.1 verdicts (integrity path, default OUT/0.1_integrity.json):
      runs with verdict 'exclude' leave the primary set; runs kept but flagged
      ('keep_flagged', 'unverifiable') are removed for the variant shown
      alongside ("show the runs-2-3 results alongside");
    - without a 0.1 output: primary = every run, alongside = the runs that saved
      no git_diff patch (a dirty tree), so the alongside numbers exist either way."""
    runs = list(camp.runs)
    if exclude_runs:
        ex = [r for r in runs if r in set(exclude_runs)]
        return {"primary": [r for r in runs if r not in set(exclude_runs)], "alongside": None, "excluded": ex,
                "flagged": [], "verdicts": {}, "source": "--exclude_runs",
                "note": f"left out: {', '.join(sorted(exclude_runs))}"}
    path = integrity or os.path.join(out_dir, INTEGRITY_FILE)
    verdicts = read_integrity_verdicts(path)
    if verdicts is not None:
        excluded = [r for r in runs if verdicts.get(r) == "exclude"]
        flagged = [r for r in runs if verdicts.get(r) in ("keep_flagged", "unverifiable")]
        source = f"0.1 verdicts from {os.path.basename(path)}"
        note = ", ".join(f"{r} {verdicts[r]}" for r in runs if r in verdicts) or "no verdicts"
    else:
        verdicts = {}
        excluded = []
        flagged = [r for r in runs if (camp.run_info.get(r) or {}).get("patches")]
        source = f"{os.path.basename(path)} not found"
        note = (f"{', '.join(flagged)} saved a git_diff patch, so it is treated as flagged" if flagged
                else "no run saved a git_diff patch")
    primary = [r for r in runs if r not in excluded]
    alongside = [r for r in primary if r not in flagged]
    if not flagged or not alongside or alongside == primary:
        alongside = None
    return {"primary": primary, "alongside": alongside, "excluded": excluded, "flagged": flagged,
            "verdicts": verdicts, "source": source, "note": note}


def combine_variants(prim, alt, sel, drop=()):
    """(outcome, decision, results) of a check whose primary analysis is prim
    and whose alongside variant (gates.md 0.1) is alt (or None). prim and alt
    are {outcome, decisions{name: text}, decision, results}."""
    outcome = dict(prim["outcome"])
    outcome["runs"] = sel["primary"]
    decision = prim["decision"].rstrip()
    if alt is not None and not decision.endswith("."):
        decision += "."
    results = dict(prim["results"])
    results["run_selection"] = sel
    if alt is not None:
        differ = [k for k, v in prim["decisions"].items() if alt["decisions"].get(k) != v]
        label = (f"without {', '.join(sel['flagged'])} (runs {', '.join(sel['alongside'])}, shown alongside as "
                 "gates.md 0.1 requires)")
        outcome["alongside"] = {"runs": sel["alongside"], "without": sel["flagged"], "outcome": alt["outcome"],
                                "decisions": alt["decisions"], "decisions_differ": differ}
        if differ:
            decision += (f" Alongside, {label}, the decision differs for " + ", ".join(differ) + ": "
                         + "; ".join(f"{k} = {alt['decisions'][k]}" for k in differ) + ".")
        else:
            decision += f" Alongside, {label}: the same decisions."
        results["alongside"] = {k: v for k, v in alt["results"].items() if k not in drop}
    unver = [r for r in sel["primary"] if (sel.get("verdicts") or {}).get(r) == "unverifiable"]
    if unver:  # gates.md 0.1: the rule cannot be applied to such a run; it is read by hand before use
        outcome["unverifiable_runs"] = unver
        decision += (f" {', '.join(unver)}: 0.1 could not apply its rule (dirty tree, no patch saved); read "
                     f"{'it' if len(unver) == 1 else 'them'} by hand before the primary numbers are used.")
    return outcome, decision, results


def runs_md(sel, outcome):
    """One markdown line on the runs used and the alongside variant."""
    line = f"Runs: {', '.join(sel['primary']) or 'none'} ({sel['source']}; {sel['note']})."
    al = outcome.get("alongside")
    if al:
        line += (f" Alongside without {', '.join(al['without'])}: "
                 + ("decisions differ for " + ", ".join(al["decisions_differ"]) if al["decisions_differ"]
                    else "same decisions") + ".")
    return line


def month_of(date):
    """Cluster label: the calendar month of a decision date (YYYY-MM)."""
    return str(date)[:7]


def write_check(out_dir, check_id, title, outcome, decision, results, md_lines):
    """OUT/<id>.json and OUT/<id>.md through research.step0.report.write_check,
    which quotes the rule of check_id from research/step0/gates.md."""
    from research.step0 import report
    return report.write_check(out_dir, check_id, title, outcome, decision, results, md_lines)


def gate_rule(check_id):
    from research.step0 import report
    return report.gate_rule(check_id)


# sysdirs with one Solver proposal per decision (no critic rounds): DEBATE = r(H(p_final)) - r(H(p1)) is 0
# by construction there, and the report says so instead of printing a zero interval as if it were measured
NO_DEBATE = ("harness", "memory", "base", "memlog")


def fmt(x, nd=2):
    """Number for a markdown table ('-' when missing)."""
    if x is None:
        return "-"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not math.isfinite(v):
        return "-"
    return f"{v:.{nd}f}"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def ci_mean(y, clusters, B=9999, seed=0, scale=1.0):
    """Month-clustered wild bootstrap mean (research.common.stats), values
    multiplied by scale (100 turns decimal returns into pp). Compact dict:
    mean, se, t, p (two-sided WCR), ci95 [lo, hi], n, n_clusters.
    Non-finite values (a missing price or cell) are dropped before the
    statistics, which refuse them, and counted in n_dropped_nonfinite."""
    y = np.asarray(y, dtype=float) * scale
    clusters = list(clusters)
    if len(clusters) != len(y):
        raise ValueError(f"ci_mean: {len(y)} values but {len(clusters)} clusters")
    keep = np.isfinite(y)
    n_dropped = int((~keep).sum())
    if n_dropped:
        y = y[keep]
        clusters = [c for c, k in zip(clusters, keep) if k]
    out = {"mean": float(y.mean()) if len(y) else None, "se": None, "t": None, "p": None, "ci95": [None, None],
           "n": int(len(y)), "n_clusters": len(set(clusters)) if len(y) else 0,
           "n_dropped_nonfinite": n_dropped}
    if len(y) == 0 or out["n_clusters"] < 2:
        return out
    r = S.wild_cluster_bootstrap_mean(y, list(clusters), B=B, seed=seed)
    out.update(se=r["se"], t=r["t"], p=r["p_two"], ci95=list(r["ci95"]), p_greater=r["p_greater"],
               p_less=r["p_less"])
    return out


def block_permutations(n_blocks, n_perm=9999, seed=0):
    """(array P x G of block permutations, exact). All G! permutations
    (identity included) when G! <= n_perm, otherwise n_perm random ones."""
    import itertools
    if math.factorial(n_blocks) <= n_perm:
        return np.array(list(itertools.permutations(range(n_blocks))), dtype=int), True
    rng = np.random.default_rng(seed)
    return np.array([rng.permutation(n_blocks) for _ in range(n_perm)], dtype=int), False


def perm_pvalues(stat, stats_perm, exact):
    """Two-sided and one-sided permutation p values (Monte Carlo: (1 + k) / (1 + P))."""
    s = np.asarray(stats_perm, dtype=float)
    tol = 1e-12 * max(1.0, abs(stat))
    k = (np.sum(np.abs(s) >= abs(stat) - tol), np.sum(s >= stat - tol), np.sum(s <= stat + tol))
    if exact:
        ps = [float(v) / len(s) for v in k]
    else:
        ps = [float(1 + v) / (1 + len(s)) for v in k]
    return {"p_two": ps[0], "p_greater": ps[1], "p_less": ps[2], "n_perm": int(len(s)), "exact": bool(exact)}


def month_block_perm_corr(x, units, months, table, n_perm=9999, seed=0, method="spearman"):
    """Correlation of x_i with y_i = table[(unit_i, month_i)] and a month-block
    permutation p value: month m's y values (for every unit) are replaced by
    month pi(m)'s, for random permutations pi of the months that table defines
    for every unit present. x stays in place. Returns {r, n, n_months, p_two,
    p_greater, p_less, n_perm, exact, method}."""
    x = np.asarray(x, dtype=float)
    units, months = list(units), list(months)
    unit_set = sorted(set(units))
    blocks = sorted(m for m in {mm for (_, mm) in table} if all((u, m) in table for u in unit_set))
    keep = [i for i in range(len(x)) if months[i] in blocks]
    x = x[keep]
    units = [units[i] for i in keep]
    months = [months[i] for i in keep]
    corr = S.spearman if method == "spearman" else S.pearson
    y = np.array([table[(u, m)] for u, m in zip(units, months)], dtype=float)
    out = {"r": None, "n": int(len(x)), "n_months": len(set(months)), "method": method}
    if len(x) < 3 or len(blocks) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return out
    r = corr(x, y)
    pos = {m: j for j, m in enumerate(blocks)}
    perms, exact = block_permutations(len(blocks), n_perm, seed)
    M = np.array([[table[(u, b)] for b in blocks] for u in unit_set])       # units x blocks
    ui = np.array([unit_set.index(u) for u in units])
    mi = np.array([pos[m] for m in months])
    Y = M[ui[None, :], perms[:, mi]]                                          # P x n
    if method == "spearman":
        xs = S.rankdata(x)
        Y = pd.DataFrame(Y).rank(axis=1, method="average").to_numpy()
    else:
        xs = x
    xc = xs - xs.mean()
    Yc = Y - Y.mean(axis=1, keepdims=True)
    den = np.sqrt((xc ** 2).sum() * (Yc ** 2).sum(axis=1))
    rs = np.where(den > 0, (Yc @ xc) / np.where(den > 0, den, 1.0), 0.0)
    out.update(r=float(r), **perm_pvalues(float(r), rs, exact))
    return out


def ci_contains_zero(ci):
    lo, hi = (ci or [None, None])[:2]
    if lo is None or hi is None:
        return None
    return bool(lo <= 0.0 <= hi)


class HarnessCache:
    """ConvictionHarness / LambdaHarness arithmetic with the per-date pieces
    that do not depend on the proposal (scores, rank order, the 126-day
    covariance, breadth) computed once per date. apply() performs exactly the
    floating-point operations of LambdaHarness.explain (and so, at lam=1 with
    exposure on, of ConvictionHarness.apply); research/tests/test_step0_b.py
    checks bitwise equality on every logged proposal of the fixture."""

    def __init__(self, universe):
        self.u = universe
        self.assets = list(universe.anon_universe)
        self._ctx = {}

    def context(self, date):
        ctx = self._ctx.get(date)
        if ctx is not None:
            return ctx
        u = self.u
        asof = H._asof(u, date)
        closes = {a: u.data_cache[a].loc[:asof]["Close"] for a in self.assets}
        scores = {a: H._score(closes[a]) for a in self.assets}
        ranked = sorted(self.assets, key=lambda a: scores.get(a, 0.0), reverse=True)
        returns = {a: closes[a].pct_change().dropna() for a in self.assets}
        ret_df = pd.DataFrame(returns).tail(126).fillna(0.0)
        cov = None
        if len(ret_df) >= 10:
            cov = ret_df.cov().values * 252.0
            cov = 0.75 * cov + 0.25 * np.diag(np.diag(cov))
        above = 0
        for a in self.assets:
            c = closes[a]
            cp = float(c.iloc[-1])
            sma200 = float(c.tail(200).mean()) if len(c) >= 200 else cp
            above += int(cp >= sma200)
        ctx = {"scores": scores, "ranked": ranked, "cov": cov, "breadth": above / len(self.assets)}
        self._ctx[date] = ctx
        return ctx

    def apply(self, alloc, date, lam=1.0, exposure=True, params=None):
        p = dict(H.ConvictionHarness.DEFAULT_PARAMS)
        if params:
            p.update({k: v for k, v in params.items() if k in p})
        ctx = self.context(date)
        lam = float(lam)
        assets = self.assets
        scores = ctx["scores"]
        adjusted = {a: float(alloc.get(a, 0.0)) for a in assets}
        for a in assets:
            if adjusted[a] > 0:
                adjusted[a] *= (1.0 + lam * scores[a])
        n = len(ctx["ranked"])
        slope = H.TILT_SPREAD * lam
        for i, a in enumerate(ctx["ranked"]):
            rank_pct = i / max(n - 1, 1)
            tilt = 1.0 + slope * (0.5 - rank_pct)
            adjusted[a] = max(0.0, adjusted[a] * tilt)
        if exposure:
            vec = np.array([adjusted[a] for a in assets], dtype=float)
            if vec.sum() > 0:
                w = vec / 100.0
                if ctx["cov"] is None or w.sum() <= 0:
                    vol = 0.15
                else:
                    vol = float(np.sqrt(max(float(w.T @ ctx["cov"] @ w), 1e-8)))
                if vol > p["max_vol"]:
                    vec = vec * (p["target_vol"] / vol)
                adjusted = {a: float(vec[i]) for i, a in enumerate(assets)}
            ratio = ctx["breadth"]
            multiplier = (
                1.15 if ratio >= 0.70 else
                1.07 if ratio >= 0.55 else
                1.00 if ratio >= 0.40 else
                0.60 if ratio >= 0.20 else
                p["breadth_min_multiplier"]
            )
            adjusted = {a: v * multiplier for a, v in adjusted.items()}
        cash = max(0.0, 100.0 - sum(adjusted.values()))
        combined = {**adjusted, "CASH": cash}
        clean = {k: max(0.0, v) for k, v in combined.items()}
        total = sum(clean.values())
        if total <= 0:
            return {a: 0.0 for a in assets} | {"CASH": 100.0}
        return {k: round(v / total * 100.0, 6) for k, v in clean.items()}


class Campaign:
    """Cells, loaded files, universes and per-period returns of a campaign,
    with caches. Anything missing is recorded in self.missing (never raised).

    Only usable cells enter an analysis (usable()): complete by the campaign
    driver's rule (cell.complete: ReAct results_raw.json and PROVENANCE; ace
    results.json and a manifest with status complete) and covering their
    window (logged decision dates = the engine's rebalance dates, daily file
    from the window's first to its last common trading day). Every skipped
    cell is named in self.missing."""

    def __init__(self, campaign_dir, runs=None, exclude_runs=(), cache_dir=None, info_lag=None):
        self.dir = os.path.abspath(campaign_dir)
        self.cache_dir = cache_dir or os.path.join(self.dir, "price_cache")
        self.missing = []
        all_runs = C.list_runs(self.dir) if os.path.isdir(self.dir) else []
        self.runs = [r for r in all_runs if (runs is None or r in runs) and r not in set(exclude_runs or ())]
        self.cells = []
        if self.runs:
            try:
                self.cells = C.list_cells(self.dir, runs=self.runs)
            except Exception as exc:  # e.g. a cell with two results files
                self.note(f"cell discovery failed: {exc}")
        else:
            self.note(f"no run directories in {self.dir}")
        self.run_info = {}
        for r in self.runs:
            try:
                self.run_info[r] = C.read_run(os.path.join(self.dir, r))
            except Exception as exc:
                self.note(f"{r}: cannot read run files: {exc}")
        self.info_lag = info_lag
        self._loaded, self._universes, self._harness, self._rets, self._rows = {}, {}, {}, {}, {}
        self._recovered, self._usable, self._files_ok, self._fallback = {}, {}, {}, set()

    def subset(self, runs):
        """A view of this campaign restricted to runs (in this campaign's
        order), sharing every cache and the missing list."""
        view = copy.copy(self)
        keep = set(runs)
        view.runs = [r for r in self.runs if r in keep]
        view.cells = [c for c in self.cells if c.run in keep]
        return view

    def note(self, text):
        if text not in self.missing:
            self.missing.append(text)

    def usable(self, cell, prices=True):
        """True when the cell may enter an analysis (see the class docstring),
        else False with a note. prices=False skips the check that needs the
        price snapshot (the daily file's first and last day against the
        common trading days), for analyses that read only the logs."""
        key = (cell.key, bool(prices))
        if key in self._usable:
            return self._usable[key]
        name = f"{cell.run}/{cell.universe}/{cell.sysdir}"
        why = self._file_check(cell)
        if why is None and prices:
            loaded = self.load(cell)
            daily = loaded.get("results") if cell.kind == "ace" else loaded.get("daily_nav")
            u = self.universe(cell)
            if u is not None and (cell.kind == "ace" or (cell.key not in self._fallback)):
                start, end = C.cell_window(cell, loaded)
                common = u.common_trading_days(start, end)
                first, last = daily[0].get("date"), daily[-1].get("date")
                if first != common[0] or last != common[-1]:
                    why = (f"daily file runs {first} to {last}, the window's common trading days run "
                           f"{common[0]} to {common[-1]}")
        if why:
            self.note(f"{name}: {why}; skipped")
        self._usable[key] = why is None
        return self._usable[key]

    def _file_check(self, cell):
        """The part of usable() that reads only the cell's own files (cached):
        None when it passes, else the reason."""
        cache = self._files_ok
        if cell.key in cache:
            return cache[cell.key]
        why = None
        try:
            miss = cell.missing()
        except Exception as exc:  # noqa: BLE001  e.g. a manifest cut short
            miss = [f"unreadable manifest ({type(exc).__name__}: {exc})"]
        if miss:
            why = "incomplete cell (" + "; ".join(miss) + ")"
        else:
            loaded = self.load(cell)
            if loaded is None:
                why = "files cannot be loaded"
            else:
                if cell.kind == "ace":
                    decs, daily = loaded.get("decisions") or [], loaded.get("results") or []
                else:
                    decs, daily = loaded.get("rebalances") or [], loaded.get("daily_nav") or []
                days = [str(d.get("date")) for d in daily]
                logged = [d.get("date") for d in decs]
                expected = rebalance_dates(days)
                if not decs or not daily:
                    why = "no logged decisions or no daily values"
                elif logged != expected:
                    why = (f"logged decisions ({len(logged)}, {logged[0]} to {logged[-1]}) differ from the rebalance "
                           f"dates of its own daily file ({len(expected)})")
        cache[cell.key] = why
        return why

    def window_of_run(self, run):
        """(start, end) of a run: RUN_CONFIG, else the first loadable ace cell's
        manifest, else 2024."""
        cfg = (self.run_info.get(run) or {}).get("run_config") or {}
        if cfg.get("start") and cfg.get("end"):
            return cfg["start"], cfg["end"]
        for c in self.cells:
            if c.run == run and c.kind == "ace" and self.load(c) is not None:
                return self.window(c)
        return "2024-01-01", "2024-12-31"

    def run_universe(self, run, universe, info_lag=0):
        """MarketUniverse of (run, universe) on the ace snapshot, built from the
        run's ASSET_ORDER line (no cell file needed; the first loadable ace
        manifest's tickers when ASSET_ORDER lacks the universe). The same
        object as camp.universe() of that run's ace cells. None, with a note,
        when tickers or price files are missing."""
        tickers = ((self.run_info.get(run) or {}).get("asset_order") or {}).get(universe)
        if not tickers:
            for c in self.cells:
                if c.run == run and c.universe == universe and c.kind == "ace":
                    man = (self.load(c) or {}).get("manifest") or {}
                    if man.get("tickers"):
                        tickers = man["tickers"]
                        break
        if not tickers:
            self.note(f"{run}/{universe}: no tickers (ASSET_ORDER or manifest)")
            return None
        start, end = self.window_of_run(run)
        key = (tuple(t.upper() for t in tickers), "ace", start, end, int(info_lag or 0))
        if key not in self._universes:
            try:
                frames = C.load_frames(self.cache_dir, tickers, "ace", start, end)
                self._universes[key] = C.make_universe(tickers, frames, info_lag=int(info_lag or 0))
            except FileNotFoundError as exc:
                self.note(f"{run}/{universe} (ace): {str(exc).splitlines()[0]}")
                self._universes[key] = None
        return self._universes[key]

    @property
    def universes(self):
        seen = []
        for c in self.cells:
            if c.universe not in seen:
                seen.append(c.universe)
        return seen

    def find(self, run, universe, sysdir):
        return C.find_cell(self.cells, run, universe, sysdir)

    def cells_of(self, sysdir):
        return [c for c in self.cells if c.sysdir == sysdir]

    def load(self, cell):
        if cell.key not in self._loaded:
            try:
                self._loaded[cell.key] = cell.load()
            except Exception as exc:
                self.note(f"{cell.run}/{cell.universe}/{cell.sysdir}: cannot load files: {exc}")
                self._loaded[cell.key] = None
        return self._loaded[cell.key]

    def window(self, cell):
        loaded = self.load(cell)
        return C.cell_window(cell, loaded) if loaded else ("2024-01-01", "2024-12-31")

    def universe(self, cell, info_lag=None):
        """MarketUniverse of a cell under its own price source and window
        (None, with a note, when price files are missing). ace cells are
        checked against their manifest's anon_map."""
        loaded = self.load(cell)
        if loaded is None:
            return None
        start, end = C.cell_window(cell, loaded)
        tickers = cell.tickers
        man = loaded.get("manifest") if cell.kind == "ace" else None
        if cell.kind == "ace":
            tickers = tickers or (man or {}).get("tickers")
            if info_lag is None:
                info_lag = self.info_lag
            if info_lag is None:
                info_lag = int((man or {}).get("info_lag") or ((man or {}).get("args") or {}).get("info_lag") or 0)
        elif tickers is None:
            tickers = (loaded.get("summary") or {}).get("universe")
        if not tickers:
            self.note(f"{cell.run}/{cell.universe}/{cell.sysdir}: no tickers (ASSET_ORDER or manifest)")
            return None
        key = (tuple(t.upper() for t in tickers), cell.price_source, start, end, int(info_lag or 0))
        if key not in self._universes:
            try:
                frames = C.load_frames(self.cache_dir, tickers, cell.price_source, start, end)
                self._universes[key] = C.make_universe(tickers, frames, info_lag=int(info_lag or 0))
            except FileNotFoundError as exc:
                self.note(f"{cell.run}/{cell.universe} ({cell.price_source}): {str(exc).splitlines()[0]}")
                self._universes[key] = None
                if cell.kind == "react":  # gates.md 0.2: fall back to the ace snapshot and say so
                    try:
                        frames = C.load_frames(self.cache_dir, tickers, "ace", start, end)
                        self._universes[key] = C.make_universe(tickers, frames, info_lag=0)
                        self.note(f"{cell.run}/{cell.universe} ({cell.price_source}): using the ace snapshot instead")
                        self._fallback.add(key)
                    except FileNotFoundError:
                        pass
        if key in self._fallback:
            self._fallback.add(cell.key)
        u = self._universes[key]
        if u is not None and man:
            try:
                C.check_anon_map(u, man)
            except ValueError as exc:
                self.note(f"{cell.run}/{cell.universe}/{cell.sysdir}: {exc}")
                return None
        return u

    def harness(self, universe):
        key = id(universe)
        if key not in self._harness:
            self._harness[key] = HarnessCache(universe)
        return self._harness[key]

    def returns(self, universe, d0, d1):
        key = (id(universe), d0, d1)
        if key not in self._rets:
            self._rets[key] = C.period_returns(universe, d0, d1)
        return self._rets[key]

    def rows(self, cell):
        """Per-decision rows of a cell (cached): see decision_rows."""
        if cell.key not in self._rows:
            if not self.usable(cell):
                self._rows[cell.key] = []
                return self._rows[cell.key]
            try:
                self._rows[cell.key] = decision_rows(self, cell)
            except Exception as exc:  # noqa: BLE001  a malformed cell must not stop the analysis
                self.note(f"{cell.run}/{cell.universe}/{cell.sysdir}: cannot build decision rows: "
                          f"{type(exc).__name__}: {exc}")
                self._rows[cell.key] = []
        return self._rows[cell.key]


def rebalance_dates(days):
    """engine_monthly's rebalance rule (campaign.decision_dates_from_days) on
    YYYY-MM-DD strings: every day whose month number differs from the previous
    day's. String slicing instead of pandas parsing (about 1000x faster)."""
    return [d for i, d in enumerate(days) if i > 0 and d[5:7] != days[i - 1][5:7]]


def equity_share(w, assets):
    return sum(float(w.get(a, 0.0)) for a in assets) / 100.0


def equity_return(w, rets):
    """Return of the equity sleeve: sum_a w_a r_a / sum_a w_a (0 when no equity)."""
    eq = sum(float(w.get(a, 0.0)) for a in rets)
    if eq <= 0:
        return 0.0
    return sum(float(w.get(a, 0.0)) * r for a, r in rets.items()) / eq


def net(target, pre, rets):
    return C.net_return(target, pre, rets, FEE)


def decision_rows(camp, cell):
    """One dict per decision of an ace or HARNESS/QWEN/REACT cell, at the
    cell's own state:
      run, universe, sysdir, kind, date, end (next decision or last trading
      day), month, k, pre (pre-trade weights), executed, p_final, p1, params
      (risk_params), rets (asset returns d0 -> end), r_exec (net), r_logged
      (NAV ratio from the cell's own files), rec (the decision record, ace).
    ReAct cells: pre comes from replaying the cell's weights on its own
    prices; executed is target_allocations normalised again as
    execute_rebalance does; p_final = p1 = None."""
    loaded = camp.load(cell)
    if loaded is None:
        return []
    u = camp.universe(cell)
    if u is None:
        return []
    assets = list(u.anon_universe)
    rows = []
    if cell.kind == "ace":
        decs, daily = loaded.get("decisions"), loaded.get("results")
        if not decs or not daily:
            camp.note(f"{cell.run}/{cell.universe}/{cell.sysdir}: decisions or results file missing")
            return []
        dates = [r["date"] for r in decs]
        last_day, last_value = daily[-1]["date"], float(daily[-1]["portfolio_value"])
        for k, rec in enumerate(decs):
            d0 = rec["date"]
            d1 = dates[k + 1] if k + 1 < len(dates) else last_day
            v1 = float(decs[k + 1]["portfolio_value"]) if k + 1 < len(dates) else last_value
            rets = camp.returns(u, d0, d1)
            pre, x = rec["pre_weights"], rec["executed"]
            rounds = rec.get("rounds") or []
            p_final = rec.get("pre_harness")
            p1 = rounds[0].get("allocations") if rounds and rounds[0].get("allocations") else p_final
            rows.append({"run": cell.run, "universe": cell.universe, "sysdir": cell.sysdir, "kind": "ace",
                         "date": d0, "end": d1, "month": month_of(d0), "k": k, "pre": pre, "executed": x,
                         "p_final": p_final, "p1": p1, "params": rec.get("risk_params"), "rets": rets,
                         "r_exec": net(x, pre, rets), "r_logged": v1 / float(rec["portfolio_value"]) - 1.0,
                         "rec": rec, "u": u})
        return rows
    rebs, daily = loaded.get("rebalances"), loaded.get("daily_nav")
    if not rebs or not daily:
        camp.note(f"{cell.run}/{cell.universe}/{cell.sysdir}: results_raw.json missing or empty")
        return []
    rep = C.replay_nav(cell, prices="cache", universe=u)
    sim = {d["date"]: d for d in rep["sim"]["decisions"]}
    anon = cell.anon_map()
    dates = [r["date"] for r in rebs]
    last_day, last_value = daily[-1]["date"], float(daily[-1]["portfolio_value"])
    for k, reb in enumerate(rebs):
        d0 = reb["date"]
        d1 = dates[k + 1] if k + 1 < len(dates) else last_day
        v1 = float(rebs[k + 1]["portfolio_value_before"]) if k + 1 < len(dates) else last_value
        rets = camp.returns(u, d0, d1)
        x = C.react_normalize(C.to_anon(reb["target_allocations"], anon), assets)
        pre = sim[d0]["pre_weights"] if d0 in sim else None
        if pre is None:
            camp.note(f"{cell.run}/{cell.universe}/{cell.sysdir}: replay has no state for {d0}")
            continue
        rows.append({"run": cell.run, "universe": cell.universe, "sysdir": cell.sysdir, "kind": "react",
                     "date": d0, "end": d1, "month": month_of(d0), "k": k, "pre": pre, "executed": x,
                     "p_final": None, "p1": None, "params": None, "rets": rets, "r_exec": net(x, pre, rets),
                     "r_logged": v1 / float(reb["portfolio_value_before"]) - 1.0, "rec": reb, "u": u,
                     "replay_ok": bool(rep["ok"])})
    return rows


def paired(rows_a, rows_b, value="r_exec"):
    """[(key, a_row, b_row)] matched on (run, universe, date)."""
    index = {(r["run"], r["universe"], r["date"]): r for r in rows_b}
    out = []
    for r in rows_a:
        key = (r["run"], r["universe"], r["date"])
        if key in index:
            out.append((key, r, index[key]))
    return out


def recover_react_proposal(camp, row):
    """Pre-overlay proposal behind a HARNESS decision: shape p proportional
    to x / f; level L (equity share of the proposal) from the harness output
    when it identifies it. Returns (proposal_pct, info{level, identified,
    reproduction_l1_pp}); cached per (run, universe, sysdir, date)."""
    key = (row["run"], row["universe"], row["sysdir"], row["date"])
    if key not in camp._recovered:
        camp._recovered[key] = _recover_react_proposal(row)
    return camp._recovered[key]


def _recover_react_proposal(row):
    u, d, x = row["u"], row["date"], row["executed"]
    assets = list(u.anon_universe)
    shape = H.pre_overlay_from_executed(u, x, d)
    eq = sum(shape[a] for a in assets)
    if eq <= 0:
        return {a: 0.0 for a in assets} | {"CASH": 100.0}, {"level": 0.0, "identified": True,
                                                            "reproduction_l1_pp": 0.0}

    def at_level(level):
        out = {a: shape[a] / eq * level for a in assets}
        out["CASH"] = max(0.0, 100.0 - level)
        return out

    def err(level):
        return C.l1_pp(H.react_apply(u, at_level(level), d), x)

    tol = 1e-3  # pp, L1; the script rounds every weight to 6 decimals
    e100 = err(100.0)
    _, info = H.LambdaHarness(u, 1.0, True).explain(at_level(100.0), d)
    f = H.overlay_factors(u, d, 1.0)
    fp = sum(f[a] * shape[a] / eq for a in assets)
    level_nb = None
    if fp > 0 and info["breadth_multiplier"] > 0:
        # vol targeting not binding: x = m * f * p, so sum x = m * L * sum f * shape / eq
        level_nb = min(100.0, eq / (info["breadth_multiplier"] * fp))
    e_nb = err(level_nb) if level_nb is not None else math.inf
    if e100 < tol:          # fully invested reproduces x (vol targeting binds or level is 100): not identified
        level, e, identified = 100.0, e100, abs((level_nb or 100.0) - 100.0) < 1e-9
    elif e_nb < tol:        # only the non-binding level reproduces x: identified
        level, e, identified = level_nb, e_nb, True
    else:                   # neither (e.g. equity clipped at 100): keep the closer one, flagged by its error
        level, e = (100.0, e100) if e100 <= e_nb else (level_nb, e_nb)
        identified = False
    return at_level(level), {"level": level, "identified": bool(identified), "reproduction_l1_pp": e}


# ===========================================================================
# 0.4 analysis
# ===========================================================================

def _ew(u):
    return C.equal_weight(u.anon_universe)


def ladder_rows(camp):
    """Per-decision ladder for every ace cell and HARNESS cell."""
    out, mismatches, fast_checks = [], [], []
    for cell in camp.cells:
        if cell.kind == "ace":
            rows = camp.rows(cell)
            for i, r in enumerate(rows):
                u, d, params = r["u"], r["date"], r["params"]
                hc = camp.harness(u)
                ew = _ew(u)
                h_ew = hc.apply(ew, d, params=params)
                rec = {k: r[k] for k in ("run", "universe", "sysdir", "date", "month")}
                rec["r_ew"] = net(ew, r["pre"], r["rets"])
                rec["r_h_ew"] = net(h_ew, r["pre"], r["rets"])
                rec["r_exec"] = r["r_exec"]
                rec["r_logged"] = r["r_logged"]
                if r["p_final"] is None:
                    camp.note(f"{cell.run}/{cell.universe}/{cell.sysdir} {d}: no pre_harness logged")
                    rec.update(r_h_p1=None, r_h_pfinal=None)
                    out.append(rec)
                    continue
                h_final = hc.apply(r["p_final"], d, params=params)
                h_p1 = hc.apply(r["p1"], d, params=params)
                if i == 0:  # the cached path must be the real ConvictionHarness, bit for bit
                    real = H.ConvictionHarness(u, params).apply(r["p_final"], d, r["rec"]["portfolio_value"])
                    fast_checks.append(real == h_final)
                rec["r_h_p1"] = net(h_p1, r["pre"], r["rets"])
                rec["r_h_pfinal"] = net(h_final, r["pre"], r["rets"])
                diff = rec["r_h_pfinal"] - r["r_exec"]
                wdiff = C.l1_pp(h_final, r["executed"])
                if abs(diff) > INTEGRITY_TOL:
                    mismatches.append({"cell": f"{cell.run}/{cell.universe}/{cell.sysdir}", "date": d,
                                       "r_h_pfinal_minus_exec": diff, "weights_l1_pp": wdiff})
                out.append(rec)
        elif cell.sysdir == "harness":
            for r in camp.rows(cell):
                u, d = r["u"], r["date"]
                ew = _ew(u)
                h_ew = H.react_apply(u, ew, d)
                prop, pinfo = recover_react_proposal(camp, r)
                shape = {a: prop[a] for a in u.anon_universe}
                tot = sum(shape.values())
                shape_l1 = C.l1_pp({a: v / tot * 100.0 for a, v in shape.items()} if tot > 0 else shape,
                                   {a: 100.0 / len(shape) for a in shape}, include_cash=False)
                rec = {k: r[k] for k in ("run", "universe", "sysdir", "date", "month")}
                rec.update(r_ew=net(ew, r["pre"], r["rets"]), r_h_ew=net(h_ew, r["pre"], r["rets"]),
                           r_exec=r["r_exec"], r_logged=r["r_logged"], r_h_p1=r["r_exec"], r_h_pfinal=r["r_exec"],
                           pre_overlay_level=pinfo["level"], pre_overlay_level_identified=pinfo["identified"],
                           pre_overlay_reproduction_l1_pp=pinfo["reproduction_l1_pp"],
                           pre_overlay_shape_l1_from_ew_pp=shape_l1,
                           n_held=int(sum(1 for a in u.anon_universe if r["executed"].get(a, 0.0) > 0)))
                out.append(rec)
    return out, mismatches, fast_checks


def increments_table(lrows, B, seed):
    """{sysdir: {universe|'pooled': {OVERLAY, SELECTION, DEBATE, r_exec, r_ew, r_h_ew}}} in pp/month."""
    df = pd.DataFrame([r for r in lrows if r.get("r_h_p1") is not None])
    out = {}
    if df.empty:
        return out
    df["OVERLAY"] = df["r_h_ew"] - df["r_ew"]
    df["SELECTION"] = df["r_h_p1"] - df["r_h_ew"]
    df["DEBATE"] = df["r_h_pfinal"] - df["r_h_p1"]
    order = list(C.SYSDIRS)
    for sysdir in sorted(df["sysdir"].unique(), key=order.index):
        sub = df[df["sysdir"] == sysdir]
        res = {}
        groups = [(u, sub[sub["universe"] == u]) for u in _uni_order(sub["universe"].unique())] + [("pooled", sub)]
        for name, g in groups:
            res[name] = {m: ci_mean(g[m].to_numpy(), g["month"].tolist(), B, seed, 100.0)
                         for m in ("OVERLAY", "SELECTION", "DEBATE")}
            for m in ("r_ew", "r_h_ew", "r_exec"):
                res[name][m] = float(g[m].mean() * 100.0)
        out[sysdir] = res
    return out


def _uni_order(unis):
    return sorted(unis, key=lambda u: (C.UNIVERSE_ORDER.index(u) if u in C.UNIVERSE_ORDER else 99, u))


def harness_gate(incr, n_expected=6):
    """HARNESS - H(EW) per universe: does the month-clustered 95% CI contain 0?"""
    h = incr.get("harness") or {}
    per = {u: v["SELECTION"] for u, v in h.items() if u != "pooled"}
    contains = {u: ci_contains_zero(v["ci95"]) for u, v in per.items()}
    n_contains = sum(1 for v in contains.values() if v)
    n = len(per)
    if n == 0:
        decision = "not applicable: no HARNESS cells with replayable prices"
    elif n_contains >= 4:
        decision = ("frame HARNESS as \"a rule-based strategy plus an LLM increment\"; value added over H(EW) "
                    "and BASE is the yardstick")
    elif n_contains + max(0, n_expected - n) < 4:
        decision = "keep the current framing: HARNESS - H(EW) excludes 0 in more than 2 universes"
    else:
        decision = (f"not applicable: only {n} of {n_expected} universes present ({n_contains} CIs contain 0); "
                    "the rule needs the full set")
    return {"harness_minus_h_ew_pp": {u: {"mean": v["mean"], "ci95": v["ci95"], "contains_0": contains[u]}
                                      for u, v in per.items()},
            "n_universes": n, "n_ci_contains_0": n_contains}, decision


def path_ladder(camp):
    """Per (run, universe): EW and H(EW) total returns on the ace snapshot of
    the run's ASSET_ORDER tickers (no cell file needed) and each usable
    cell's own total return. Percent."""
    out = {}
    for run in camp.runs:
        for uni in camp.universes:
            cells = [c for c in camp.cells if c.run == run and c.universe == uni]
            if not cells:
                continue
            entry = {"systems": {}}
            u = camp.run_universe(run, uni)
            if u is not None:
                start, end = camp.window_of_run(run)
                closes = C.close_matrix(u, start, end)
                ew = _ew(u)
                hc = camp.harness(u)
                for name, fn in (("EW", lambda d, s: ew), ("H(EW)", lambda d, s: hc.apply(ew, d))):
                    sim = C.simulate_nav(closes, fn, universe=u)  # u's info lag decides what a policy sees
                    entry[name] = (sim["nav"][-1] / sim["nav"][0] - 1.0) * 100.0
                entry["price_source"] = "ace"
            for c in cells:
                loaded = camp.load(c)
                if not loaded or not camp.usable(c):
                    continue
                if c.kind == "ace" and loaded.get("results"):
                    res = loaded["results"]
                    entry["systems"][c.sysdir] = (float(res[-1]["portfolio_value"]) /
                                                  float(res[0]["portfolio_value"]) - 1.0) * 100.0
                elif c.kind == "react" and loaded.get("daily_nav"):
                    nav = loaded["daily_nav"]
                    entry["systems"][c.sysdir] = (float(nav[-1]["portfolio_value"]) /
                                                  float(nav[0]["portfolio_value"]) - 1.0) * 100.0
            out[f"{run}/{uni}"] = entry
    return out


def sweep(camp):
    """Per-decision net returns of LambdaHarness(lam, exposure) applied to the
    final and round-1 proposals at each cell's own state. Returns a list of
    rows {run, universe, sysdir, date, month, proposal, lam, exposure, r}."""
    out, repro = [], []
    for cell in camp.cells:
        if cell.kind == "ace":
            rows = camp.rows(cell)
            props = [(r, {"final": r["p_final"], "p1": r["p1"]}) for r in rows if r["p_final"] is not None]
        elif cell.sysdir == "harness":
            props = []
            for r in camp.rows(cell):
                p, info = recover_react_proposal(camp, r)
                props.append((r, {"final": p, "p1": p}))
                repro.append(info["reproduction_l1_pp"])
        else:
            continue
        for r, ps in props:
            hc = camp.harness(r["u"])
            for kind, p in ps.items():
                for lam in LAMBDAS:
                    for exposure in (True, False):
                        w = hc.apply(p, r["date"], lam=lam, exposure=exposure, params=r["params"])
                        out.append({"run": r["run"], "universe": r["universe"], "sysdir": r["sysdir"],
                                    "date": r["date"], "month": r["month"], "proposal": kind, "lam": lam,
                                    "exposure": exposure, "r": net(w, r["pre"], r["rets"])})
    return out, repro


def sweep_tables(srows, B, seed):
    df = pd.DataFrame(srows)
    res = {"by_system": {}, "memory_minus_twin": {}, "pooled_memory_minus_twin": {}, "pooled_pairs": [],
           "pooled_logged_only": {}, "pooled_logged_only_pairs": [],
           "note": ("pooled = every memory system against its first twin present; memlog (a rerun of "
                    "HARNESS+MEMORY) is pooled only in a (run, universe) without memory data; HARNESS proposals are "
                    "rebuilt from its executed weights (exact up to the cash level, see harness_pre_overlay); "
                    "pooled_logged_only uses only twins whose proposals are logged (ace cells)")}
    if df.empty:
        return res, df
    order = list(C.SYSDIRS)
    for (sysdir, prop, exposure, lam), g in df.groupby(["sysdir", "proposal", "exposure", "lam"]):
        key = f"{prop}|exposure_{'on' if exposure else 'off'}"
        res["by_system"].setdefault(sysdir, {}).setdefault(key, {})[f"{lam:g}"] = {
            "mean_pp": float(g["r"].mean() * 100.0), "n": int(len(g))}
    res["by_system"] = dict(sorted(res["by_system"].items(), key=lambda kv: order.index(kv[0])))
    present = set(df["sysdir"])
    have = set(map(tuple, df[["sysdir", "run", "universe"]].drop_duplicates().to_numpy().tolist()))
    pooled, logged = {}, {}
    for m in MEMORY_SYSDIRS:
        if m not in present:
            continue
        first, first_logged = True, True
        for t in twins_for(m):
            if t not in present:
                continue
            pair = f"{m}-{t}"
            is_logged = C.SYSDIRS[t].kind == "ace"
            n_pooled = 0
            for (prop, exposure, lam), g in df[df["sysdir"].isin([m, t])].groupby(["proposal", "exposure", "lam"]):
                wide = g.pivot_table(index=["run", "universe", "date", "month"], columns="sysdir", values="r")
                wide = wide.dropna(subset=[m, t]).reset_index()
                if wide.empty:
                    continue
                d = (wide[m] - wide[t]).to_numpy()
                key = f"{prop}|exposure_{'on' if exposure else 'off'}"
                res["memory_minus_twin"].setdefault(pair, {}).setdefault(key, {})[f"{lam:g}"] = ci_mean(
                    d, wide["month"].tolist(), B, seed, 100.0)
                inpool = np.array([pooled_in(m, r, u, have) for r, u in zip(wide["run"], wide["universe"])], bool)
                part = pd.DataFrame({"d": d, "month": wide["month"]})[inpool]
                n_pooled = max(n_pooled, int(inpool.sum()))
                if first and len(part):
                    pooled.setdefault((key, lam), []).append(part)
                if first_logged and is_logged and len(part):
                    logged.setdefault((key, lam), []).append(part)
            if first and n_pooled:
                res["pooled_pairs"].append(pair)
            if first_logged and is_logged and n_pooled:
                res["pooled_logged_only_pairs"].append(pair)
            first = False
            first_logged = first_logged and not is_logged
    for target, store in (("pooled_memory_minus_twin", pooled), ("pooled_logged_only", logged)):
        for (key, lam), parts in store.items():
            allp = pd.concat(parts)
            res[target].setdefault(key, {})[f"{lam:g}"] = ci_mean(allp["d"].to_numpy(), allp["month"].tolist(), B,
                                                                  seed, 100.0)
    return res, df


def sweep_gate(st):
    """gates.md 0.4: underperform at a lambda = pooled mean of the memory
    systems' final proposals below their twins' through the same harness.
    Every lambda with exposure on and off -> harness not the cause; only at
    lambda = 1 -> substitution."""
    pooled = st.get("pooled_memory_minus_twin", {})
    means = {}
    for exp in ("on", "off"):
        cells = pooled.get(f"final|exposure_{exp}", {})
        for lam in LAMBDAS:
            v = cells.get(f"{lam:g}")
            if v is not None and v.get("mean") is not None:
                means[(f"{lam:g}", exp)] = v["mean"]
    if len(means) < 2 * len(LAMBDAS):
        return {"pooled_memory_minus_twin_pp": {}}, "not applicable: no memory system with a twin in the sweep"
    below = {k: m < 0 for k, m in means.items()}
    outcome = {"pairs": st.get("pooled_pairs"),
               "pooled_memory_minus_twin_pp": {f"lam={lam} exposure {exp}": m for (lam, exp), m in means.items()},
               "below_twin": {f"lam={lam} exposure {exp}": b for (lam, exp), b in below.items()}}
    lo = st.get("pooled_logged_only", {})
    lo_means = [v.get("mean") for exp in ("on", "off") for v in lo.get(f"final|exposure_{exp}", {}).values()]
    if lo_means and all(m is not None for m in lo_means):
        outcome["logged_only_pairs"] = st.get("pooled_logged_only_pairs")
        outcome["logged_only_below_at_every_setting"] = bool(all(m < 0 for m in lo_means))
    if all(below.values()):
        decision = ("memory proposals underperform their twins at every lambda with the exposure stages on and off: "
                    "the harness is not the cause of the memory gap")
    elif any(below[("1", e)] for e in ("on", "off")) and not any(v for (lam, _), v in below.items() if lam != "1"):
        decision = "memory proposals underperform their twins only at lambda = 1: report \"substitution\" as a finding"
    else:
        where = [f"lam={lam} exposure {exp}" for (lam, exp), v in below.items() if v]
        decision = ("neither pattern holds (memory below its twins at " + (", ".join(where) or "no setting")
                    + "): report the sweep as measured")
    return outcome, decision


def analyse(camp, boot=9999, seed=0):
    """The 0.4 analysis on camp: {outcome, decisions, decision, results}."""
    lrows, mismatches, fast = ladder_rows(camp)
    incr = increments_table(lrows, boot, seed)
    hg_outcome, hg_decision = harness_gate(incr)
    paths = path_ladder(camp)
    srows, repro = sweep(camp)
    st, _ = sweep_tables(srows, boot, seed)
    sg_outcome, sg_decision = sweep_gate(st)

    ace = [r for r in lrows if r["sysdir"] != "harness" and r.get("r_h_pfinal") is not None]
    nav_err = [abs(r["r_exec"] - r["r_logged"]) for r in lrows]
    harness_rows = [r for r in lrows if r["sysdir"] == "harness"]
    checked = len(ace) > 0
    integrity = {
        "n_ace_decisions": len(ace), "n_mismatches": len(mismatches), "tolerance": INTEGRITY_TOL,
        "max_abs_diff": max((abs(r["r_h_pfinal"] - r["r_exec"]) for r in ace), default=None),
        "mismatches": mismatches, "cached_harness_equals_ConvictionHarness": (bool(fast) and all(fast)) if checked
        else None,
        "max_abs_r_exec_minus_logged_nav_ratio": max(nav_err, default=None),
        # None (not checked) when no ace decision could be replayed: 0 of 0 is not a pass
        "passed": (len(mismatches) == 0 and bool(fast) and all(fast)) if checked else None,
    }
    if not checked:
        integ_decision = "not checked: no ace decisions could be replayed"
    elif integrity["passed"]:
        integ_decision = "H(p_final) equals the executed return in every ace decision"
    else:
        integ_decision = ("FAILED: H(p_final) differs from the executed return in some ace decisions"
                          + ("" if all(fast) else " and the cached harness differs from ConvictionHarness")
                          + "; see results.integrity")
    integ_counts = f" ({len(ace) - len(mismatches)} of {len(ace)})" if checked else ""
    react_replay = {}
    for cell in camp.cells:
        if cell.sysdir == "harness" and camp.rows(cell):
            react_replay[f"{cell.run}/{cell.universe}"] = bool(camp.rows(cell)[0].get("replay_ok"))
    integrity["harness_replay_reproduces_nav"] = {"n_cells": len(react_replay),
                                                  "n_ok": sum(react_replay.values()),
                                                  "not_ok": sorted(k for k, v in react_replay.items() if not v)}
    pre_overlay = {}
    if harness_rows:
        hr = pd.DataFrame(harness_rows)
        pre_overlay = {"n": int(len(hr)), "level_identified_share": float(hr["pre_overlay_level_identified"].mean()),
                       "max_reproduction_l1_pp": float(hr["pre_overlay_reproduction_l1_pp"].max()),
                       "near_ew_share_0.5pp": float((hr["pre_overlay_shape_l1_from_ew_pp"] < 0.5).mean()),
                       "mean_shape_l1_from_ew_pp": float(hr["pre_overlay_shape_l1_from_ew_pp"].mean()),
                       "mean_n_held": float(hr["n_held"].mean()),
                       "price_source": "yesharnessgpt",
                       "per_decision": hr[["run", "universe", "date", "pre_overlay_level",
                                           "pre_overlay_level_identified", "pre_overlay_shape_l1_from_ew_pp",
                                           "n_held"]].to_dict("records")}
    outcome = {"framing": hg_outcome, "sweep": sg_outcome, "integrity_H_pfinal_equals_exec": integrity["passed"]}
    decisions = {"framing": hg_decision, "sweep": sg_decision, "integrity": integ_decision,
                 "live_harness": "live runs keep the harness unchanged (the rule applies either way)"}
    decision = (f"Framing: {hg_decision}. Sweep: {sg_decision}. Live runs keep the harness unchanged. "
                f"Integrity: {integ_decision}{integ_counts}.")
    results = {"units": "pp per month (decision to next decision), net of 15 bps on turnover from pre_weights",
               "price_sources": {"ace cells, EW, H(EW)": "ace", "HARNESS cells and H_R(EW)": "yesharnessgpt"},
               "runs": list(camp.runs), "decisions": decisions, "integrity": integrity, "increments": incr,
               "path_ladder_pct": paths, "harness_pre_overlay": pre_overlay, "sweep": st,
               "sweep_harness_reproduction_max_l1_pp": max(repro, default=None),
               "lambdas": list(LAMBDAS), "boot": boot, "seed": seed}
    return {"outcome": outcome, "decisions": decisions, "decision": decision, "results": results}


def run(campaign, out, boot=9999, seed=0, exclude_runs=None, integrity=None):
    """0.4 on campaign; runs chosen by select_runs (gates.md 0.1). With
    exclude_runs the check id gets the suffix _excl_<runs>."""
    cid = CHECK_ID + variant_suffix(exclude_runs)
    base = Campaign(campaign)
    sel = select_runs(base, out, exclude_runs, integrity)
    prim = analyse(base.subset(sel["primary"]), boot, seed)
    alt = analyse(base.subset(sel["alongside"]), boot, seed) if sel["alongside"] else None
    outcome, decision, results = combine_variants(prim, alt, sel, drop=("harness_pre_overlay", "path_ladder_pct"))
    results.update(missing=base.missing, campaign=base.dir,
                   generated_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    gate = {"rule": gate_rule(cid), "outcome": outcome, "decision": decision}
    write_check(out, cid, TITLE + (f" (excluding {', '.join(sorted(exclude_runs))})" if exclude_runs else ""),
                outcome, decision, results, _markdown(gate, results, sel))
    return {"check": cid, "gate": gate, "results": results}


def fit_budget(sections, budget):
    """Join markdown sections [(priority, lines)] in order, dropping the
    lowest-priority sections (highest number) until at most budget lines
    remain, and say which were left out (they stay in the JSON)."""
    keep = list(sections)
    dropped = []
    while sum(len(s[1]) for s in keep) > budget and any(p > 0 for p, _ in keep):
        worst = max(range(len(keep)), key=lambda i: (keep[i][0], i))
        dropped.append(next((ln for ln in keep[worst][1] if ln.strip()), "").lstrip("# ").strip())
        keep.pop(worst)
    out = [ln for _, lines in keep for ln in lines]
    if dropped:
        out += ["", "Left out of this summary for length (in the JSON): " + "; ".join(dropped) + "."]
    return out


def _markdown(gate, res, sel):
    integ = res["integrity"]
    head = ["Units: pp per month, net of 15 bps on turnover, at each cell's own state. 95% CIs are "
            "month-clustered wild bootstrap intervals.", runs_md(sel, gate["outcome"]),
            f"Integrity: {res['decisions']['integrity']} ({integ['n_ace_decisions'] - integ['n_mismatches']} of "
            f"{integ['n_ace_decisions']}; tolerance 1e-9; max diff "
            f"{fmt(integ['max_abs_diff'], 12)}; cached harness = ConvictionHarness: "
            f"{integ['cached_harness_equals_ConvictionHarness']})."]
    if res["missing"]:
        head.append(f"Missing pieces ({len(res['missing'])}): " + "; ".join(res["missing"][:5])
                    + (" ..." if len(res["missing"]) > 5 else ""))
    fr = gate["outcome"]["framing"]
    framing = ["", f"## HARNESS - H(EW) at HARNESS's state (gate; {fr['n_ci_contains_0']} of {fr['n_universes']} "
                   "CIs contain 0)"]
    framing += md_table(["universe", "mean", "95% CI", "contains 0"],
                        [[u, fmt(v["mean"]), f"[{fmt(v['ci95'][0])}, {fmt(v['ci95'][1])}]", v["contains_0"]]
                         for u, v in fr["harness_minus_h_ew_pp"].items()])
    incr = ["", "## Increments, pooled over universes and runs"]
    rows = []
    for sysdir, v in res["increments"].items():
        p = v["pooled"]
        cells = [f"{fmt(p[m]['mean'])} [{fmt(p[m]['ci95'][0])}, {fmt(p[m]['ci95'][1])}]"
                 for m in ("OVERLAY", "SELECTION", "DEBATE")]
        if sysdir in NO_DEBATE:  # one Solver proposal per decision: p_final = p1, DEBATE = 0 by construction
            cells[2] = "0 (no debate)"
        rows.append([C.SYSDIRS[sysdir].label] + cells + [p["OVERLAY"]["n"]])
    incr += md_table(["system", "OVERLAY", "SELECTION", "DEBATE", "n"], rows)
    sweep = ["", "## Sweep: memory minus twin, final proposals, exposure on (path level, own states)"]
    lam_keys = [f"{x:g}" for x in LAMBDAS]
    rows = []
    for pair, v in res["sweep"]["memory_minus_twin"].items():
        cells = v.get("final|exposure_on", {})
        rows.append([pair] + [fmt(cells.get(k, {}).get("mean")) for k in lam_keys])
    pooled = res["sweep"]["pooled_memory_minus_twin"].get("final|exposure_on", {})
    rows.append(["pooled (first twin)"] + [fmt(pooled.get(k, {}).get("mean")) for k in lam_keys])
    off = res["sweep"]["pooled_memory_minus_twin"].get("final|exposure_off", {})
    rows.append(["pooled, exposure off"] + [fmt(off.get(k, {}).get("mean")) for k in lam_keys])
    sweep += md_table(["pair"] + [f"lam={k}" for k in lam_keys], rows)
    sw = gate["outcome"]["sweep"]
    sweep.append(f"Gate pools {', '.join(sw.get('pairs') or []) or '-'}; with logged twins only "
                 f"({', '.join(sw.get('logged_only_pairs') or []) or '-'}) memory is below at every setting: "
                 f"{sw.get('logged_only_below_at_every_setting', '-')}.")
    path = ["", "## Path level: total return %, mean over runs (EW, H(EW) on the ace snapshot)"]
    by_uni = {}
    for key, e in res["path_ladder_pct"].items():
        uni = key.split("/", 1)[1]
        by_uni.setdefault(uni, []).append(e)
    sysdirs = [s for s in C.SYSDIRS if any(s in e["systems"] for es in by_uni.values() for e in es)]
    rows = []
    for uni, es in by_uni.items():
        def m(get):
            vals = [get(e) for e in es if get(e) is not None]
            return fmt(np.mean(vals), 1) if vals else "-"
        rows.append([uni, m(lambda e: e.get("EW")), m(lambda e: e.get("H(EW)"))]
                    + [m(lambda e, s=s: e["systems"].get(s)) for s in sysdirs])
    path += md_table(["universe", "EW", "H(EW)"] + [C.SYSDIRS[s].label for s in sysdirs], rows)
    po = res.get("harness_pre_overlay") or {}
    pre = []
    if po:
        pre = ["", f"HARNESS pre-overlay reconstruction: {po['n']} decisions, cash level identified in "
                   f"{fmt(po['level_identified_share'] * 100, 0)}%, shape within 0.5pp of EW in "
                   f"{fmt(po['near_ew_share_0.5pp'] * 100, 0)}%, max reproduction error "
                   f"{fmt(po['max_reproduction_l1_pp'], 6)} pp."]
    return fit_budget([(0, head), (0, framing), (2, incr), (1, sweep), (3, path), (4, pre)], 56)


def main(argv=None):
    ap = argparse.ArgumentParser(description=TITLE)
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=9999)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude_runs", nargs="*", default=[],
                    help="leave these runs out (check id gets _excl_<runs>); without it the runs follow 0.1's verdicts")
    ap.add_argument("--integrity", default=None, help="0.1_integrity.json to read (default: OUT/0.1_integrity.json)")
    args = ap.parse_args(argv)
    res = run(args.campaign, args.out, boot=args.boot, seed=args.seed, exclude_runs=tuple(args.exclude_runs),
              integrity=args.integrity)
    print(f"[{res['check']}] {res['gate']['decision']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
