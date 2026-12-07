"""Step 0.6: decision-level pairs, regime features, noise components, position bias.

    python3 -m research.step0.regime_evidence --campaign C --out OUT
        [--exclude_runs run1] [--info_lag 1] [--boot 9999] [--perm 9999] [--seed 0]

Writes OUT/<id>.json and OUT/<id>.md with id 0.6_regimes, plus _excl_<runs>
when runs are excluded and _lag<k> for an information lag (for example
0.6_regimes_excl_run1, 0.6_regimes_lag1), the names the Step 0 driver uses.

Features per (universe, decision date t), from the universe's closes on its
common trading days (ace snapshot), through t (lag 0) or through the
info_lag-th previous common trading day (lag 1). With P the closes, tau the
index of that as-of day and r_a = daily return of asset a:
  DISP      cross-sectional SD (ddof 1) of the trailing 21-day returns
            P[tau]/P[tau-21] - 1, in pp.
  PERSIST3  mean of the last 3 cross-sectional Spearman correlations between
            consecutive non-overlapping 21-day returns: with
            R_k = P[tau-21(k-1)]/P[tau-21k] - 1 (k = 1..4), the mean of
            rho(R_2, R_1), rho(R_3, R_2), rho(R_4, R_3).
  CORR63    mean pairwise Pearson correlation of daily returns over the last 63
            returns (off-diagonal mean).
  UVOL21    annualised SD (ddof 1, x sqrt(252)) of the equal-weight index's daily
            returns (mean over assets of r_a) over the last 21 returns, in %.
  VOLSHOCK  UVOL21 / the same SD over the last 252 returns (all available if
            fewer).
  TREND     EW index level / its mean over the last 200 days (all available if
            fewer) - 1, in %; the index starts at 1 on the first day.
  BREADTH   share of assets whose close is above their mean close over the last
            200 days (all available if fewer).
A feature needing more history than exists is missing (None).

Universe profiles: mean of each feature over the formation window, the
month-start dates before the campaign start (2023 in the 2024 snapshot).

Decision-level pairs: d = r(a) - r(b) in pp per (run, universe, month), one-month
net returns at each system's own state (PATH LEVEL), for every memory system
vs each twin present and for the placebo pair HARNESS+DEBATER vs DEBATER+STOP.
"memory pooled" stacks every memory system against its first twin present
(memlog, a rerun of HARNESS+MEMORY, only in a (run, universe) without memory
data). The features come from each run's ASSET_ORDER tickers and the ace price
files (no cell file is needed), so one unreadable cell does not remove its
universe; incomplete or truncated cells are skipped and named (ladder.Campaign).

One feature at a time: d = b0 + b1 z + e, z the feature standardised over the
regression sample, month-clustered CR1 se, wild cluster bootstrap p (WCR, Webb,
--boot draws) and a month-block permutation p (--perm permutations of the
months of the feature table, statistic the CR1 t). Placebo rejection rate = share
of features whose placebo-pair slope has wild bootstrap p < 0.05. These slopes
are exploratory: p values are unadjusted, the number of tests is reported and
Benjamini-Hochberg q values within each pair are added; only the PERSIST3 sign
check is confirmatory.

Noise components: for each pair, the balanced crossed random-effects model
d = mu + month + universe + run + run:universe + e by the method of moments
(ANOVA mean squares, negative estimates set to 0) on the complete
run x universe x month grid. The MDE for the held-out design (8 universes x 3
staggered streams, research/step0/power.py) uses the H1-analog pair (HARNESS+MEMORY
vs its first twin present) with sigma_stream^2 = sigma_run^2 + sigma_run:universe^2,
since every Study 4 (universe, stream) has its own label order. The gate for it
is in power.json (gates.md heading "power").

Position bias (needs the canonical-order run, label seed 0): for every system,
universe, decision and ticker, dev = weight in the canonical run - mean weight of
the same ticker in the other runs (pp), regressed on the ticker's canonical
label position (0 for ASSET_A, 1 for the last label); month-clustered wild
bootstrap. Primary: executed weights of every harness-based LLM system (ace
systems and HARNESS); also pre-harness weights (ace systems) and by system.
"""
import argparse
import datetime
import math
import sys

import numpy as np
import pandas as pd

from research.common import campaign as C
from research.common import stats as S
from research.step0 import ladder as L
from research.step0 import power as P

CHECK_ID = "0.6_regimes"
TITLE = "Decision-level pairs, regime features, noise components, position bias"
FEATURES = ("DISP", "PERSIST3", "CORR63", "UVOL21", "VOLSHOCK", "TREND", "BREADTH")
MODERATOR = "PERSIST3"
PLACEBO = ("debater", "debater_stop")
POSITION_SYSDIRS = ("harness", "memory", "debater", "dual", "adap", "remo", "autogov", "debater_stop", "base",
                    "memlog")


def check_id(exclude_runs=(), info_lag=0):
    cid = CHECK_ID
    if exclude_runs:
        cid += "_excl_" + "_".join(sorted(exclude_runs))
    if info_lag:
        cid += f"_lag{int(info_lag)}"
    return cid


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def bh_qvalues(ps):
    """Benjamini-Hochberg q values (step-up, monotone), in the input order."""
    m = len(ps)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: ps[i])
    q = [0.0] * m
    prev = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        prev = min(prev, ps[i] * m / rank)
        q[i] = min(1.0, prev)
    return q


def _spearman(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return S.spearman(a, b)


def features_at(P_, tau):
    """Feature dict at row tau of the close matrix P_ (days x assets)."""
    out = dict.fromkeys(FEATURES)
    n_assets = P_.shape[1]
    if tau >= 21:
        r21 = P_[tau] / P_[tau - 21] - 1.0
        out["DISP"] = float(np.std(r21, ddof=1) * 100.0) if n_assets > 1 else None
    if tau >= 84:
        R = [P_[tau - 21 * (k - 1)] / P_[tau - 21 * k] - 1.0 for k in range(1, 5)]
        rhos = [_spearman(R[k + 1], R[k]) for k in range(3)]
        if all(r is not None for r in rhos):
            out["PERSIST3"] = float(np.mean(rhos))
    D = P_[1:tau + 1] / P_[:tau] - 1.0 if tau >= 1 else np.empty((0, n_assets))
    if tau >= 63 and n_assets > 1:
        c = np.corrcoef(D[-63:].T)
        iu = np.triu_indices(n_assets, 1)
        vals = c[iu]
        out["CORR63"] = float(np.nanmean(vals)) if np.isfinite(vals).any() else None
    e = D.mean(axis=1) if len(D) else D
    if len(e) >= 21:
        uvol = float(np.std(e[-21:], ddof=1) * math.sqrt(252) * 100.0)
        out["UVOL21"] = uvol
        long = float(np.std(e[-252:], ddof=1) * math.sqrt(252) * 100.0)
        out["VOLSHOCK"] = uvol / long if long > 0 else None
    level = np.concatenate([[1.0], np.cumprod(1.0 + e)]) if len(e) else np.array([1.0])
    window = level[max(0, tau - 199):tau + 1]
    out["TREND"] = float((level[tau] / window.mean() - 1.0) * 100.0)
    sma = P_[max(0, tau - 199):tau + 1].mean(axis=0)
    out["BREADTH"] = float(np.mean(P_[tau] > sma))
    return out


class FeatureTable:
    """Features per (universe, date) on the ace snapshot, cached. The close
    matrix comes from a run's ASSET_ORDER tickers and the ace price files
    (Campaign.run_universe), so no cell file is needed: one unreadable cell
    does not remove its universe. The features do not depend on the label
    order, so the first run whose prices load is used."""

    def __init__(self, camp, info_lag=0):
        self.camp, self.info_lag = camp, int(info_lag or 0)
        self._mat, self._feat = {}, {}

    def _matrix(self, uni):
        if uni not in self._mat:
            self._mat[uni] = None
            for run in self.camp.runs:
                u = self.camp.run_universe(run, uni, info_lag=0)
                if u is not None:
                    days = u.common_trading_days()
                    mat = C.close_matrix(u, days=days)
                    self._mat[uni] = (days, mat.to_numpy(dtype=float), self.camp.window_of_run(run))
                    break
            if self._mat[uni] is None:
                self.camp.note(f"{uni}: no run with ace prices for its tickers; no features")
        return self._mat[uni]

    def decision_dates(self, uni):
        """The engine's rebalance dates of the campaign window for this universe."""
        m = self._matrix(uni)
        if m is None:
            return []
        days, _, (start, end) = m
        return C.decision_dates_from_days([d for d in days if start <= d <= end])

    def at(self, uni, date):
        key = (uni, date)
        if key not in self._feat:
            m = self._matrix(uni)
            if m is None:
                self._feat[key] = None
            else:
                days, arr, _ = m
                import bisect
                pos = bisect.bisect_left(days, date)
                if pos >= len(days) or days[pos] != date:
                    pos -= 1  # date not a common day: the last common day before it
                tau = pos - self.info_lag
                self._feat[key] = features_at(arr, tau) if tau >= 0 else dict.fromkeys(FEATURES)
        return self._feat[key]

    def formation_dates(self, uni):
        m = self._matrix(uni)
        if m is None:
            return []
        days, _, (start, _) = m
        return [d for d in C.decision_dates_from_days(days) if d < start]


# ---------------------------------------------------------------------------
# Pairs
# ---------------------------------------------------------------------------

def pair_list(camp):
    present = {c.sysdir for c in camp.cells}
    pairs = []
    for m in L.MEMORY_SYSDIRS:
        if m not in present:
            continue
        for t in L.twins_for(m):
            if t in present:
                pairs.append((f"{m}-{t}", m, t, "twin"))
    if all(s in present for s in PLACEBO):
        pairs.append(("-".join(PLACEBO), PLACEBO[0], PLACEBO[1], "placebo"))
    return pairs


def pair_frame(camp, a, b):
    recs = []
    for ca in camp.cells_of(a):
        cb = camp.find(ca.run, ca.universe, b)
        if cb is None:
            continue
        for _, x, y in L.paired(camp.rows(ca), camp.rows(cb)):
            recs.append({"run": x["run"], "universe": x["universe"], "date": x["date"], "month": x["month"],
                         "d": (x["r_exec"] - y["r_exec"]) * 100.0})
    return pd.DataFrame(recs, columns=["run", "universe", "date", "month", "d"])


def all_pairs(camp):
    out, pooled = {}, []
    firsts = set()
    for name, a, b, kind in pair_list(camp):
        df = pair_frame(camp, a, b)
        if df.empty:
            continue
        out[name] = {"kind": kind, "a": a, "b": b, "df": df}
        if kind == "twin" and a not in firsts:
            firsts.add(a)
            pooled.append(df.assign(pair=name))
    if pooled:
        df = pd.concat(pooled, ignore_index=True)
        # memlog (a rerun of HARNESS+MEMORY) enters only in a (run, universe) without memory data
        df["a"] = df["pair"].str.split("-").str[0]
        have = set(map(tuple, df[["a", "run", "universe"]].drop_duplicates().to_numpy().tolist()))
        df = df[[L.pooled_in(a, r, u, have) for a, r, u in zip(df["a"], df["run"], df["universe"])]]
        out["memory pooled"] = {"kind": "twin_pooled", "a": None, "b": None,
                                "df": df.drop(columns="a").reset_index(drop=True)}
    return out


# ---------------------------------------------------------------------------
# Regressions
# ---------------------------------------------------------------------------

def _cr1_t_perm(y, Xperm, codes, G):
    """CR1 t of the slope of y on [1, x] for every row of Xperm (P x n)."""
    n = len(y)
    xm = Xperm.mean(axis=1, keepdims=True)
    xc = Xperm - xm
    sxx = (xc ** 2).sum(axis=1)
    b = (xc @ (y - y.mean())) / np.where(sxx > 0, sxx, 1.0)
    a = y.mean() - b * xm[:, 0]
    e = y[None, :] - a[:, None] - b[:, None] * Xperm
    h = xc / np.where(sxx > 0, sxx, 1.0)[:, None]
    D = np.zeros((n, G))
    D[np.arange(n), codes] = 1.0
    scores = (h * e) @ D
    c = G / (G - 1) * (n - 1) / (n - 2)
    se = np.sqrt(c * (scores ** 2).sum(axis=1))
    return np.where(se > 0, b / np.where(se > 0, se, 1.0), 0.0)


def slope_test(df, feat_table, feature, B, n_perm, seed):
    """Regression of d on the standardised feature, with WCR and month-block permutation p."""
    x = np.array([(feat_table.at(u, d) or {}).get(feature) for u, d in zip(df["universe"], df["date"])],
                 dtype=float)
    keep = np.isfinite(x) & np.isfinite(df["d"].to_numpy(dtype=float))
    sub = df[keep]
    x = x[keep]
    out = {"feature": feature, "n": int(keep.sum()), "n_missing_feature": int((~keep).sum())}
    if out["n"] < 5 or np.ptp(x) == 0 or sub["month"].nunique() < 3:
        return out
    z = (x - x.mean()) / x.std(ddof=0)
    X = pd.DataFrame({"const": 1.0, "z": z})
    y = sub["d"].to_numpy(dtype=float)
    clusters = sub["month"].tolist()
    r = S.wild_cluster_bootstrap_coef(y, X, clusters, "z", B=B, seed=seed)
    out.update(slope_pp_per_sd=r["coef"], se=r["se"], t=r["t"], p_wcb=r["p_two"], ci95=list(r["ci95"]),
               n_clusters=r["n_clusters"])
    # month-block permutation of the feature table within universes
    months = sorted(sub["month"].unique())
    unis = sorted(sub["universe"].unique())
    table = {}
    for u in unis:
        for m, d in sub[sub["universe"] == u][["month", "date"]].drop_duplicates().itertuples(index=False):
            f = (feat_table.at(u, d) or {}).get(feature)
            if f is not None:
                table[(u, m)] = f
    blocks = [m for m in months if all((u, m) in table for u in unis)]
    rows = sub["month"].isin(blocks).to_numpy()
    if len(blocks) >= 3 and rows.sum() >= 5:
        ys = y[rows]
        us = sub["universe"].to_numpy()[rows]
        ms = sub["month"].to_numpy()[rows]
        pos = {m: i for i, m in enumerate(blocks)}
        M = np.array([[table[(u, m)] for m in blocks] for u in unis])
        ui = np.array([unis.index(u) for u in us])
        mi = np.array([pos[m] for m in ms])
        perms, exact = L.block_permutations(len(blocks), n_perm, seed)
        Xp = M[ui[None, :], perms[:, mi]]
        codes, G = S.cluster_codes(list(ms))
        t_obs = float(_cr1_t_perm(ys, M[ui, mi][None, :], codes, G)[0])
        tp = _cr1_t_perm(ys, Xp, codes, G)
        pp = L.perm_pvalues(t_obs, tp, exact)
        out.update(p_perm=pp["p_two"], perm_t=t_obs, n_perm=pp["n_perm"], perm_exact=pp["exact"],
                   perm_months=len(blocks))
    return out


# ---------------------------------------------------------------------------
# Noise components
# ---------------------------------------------------------------------------

def variance_components(df):
    """Method-of-moments components (pp^2 and pp) of d over the complete
    run x universe x month grid."""
    if df.empty:
        return {"n": 0}
    piv = df.pivot_table(index=["run", "universe"], columns="month", values="d", aggfunc="mean")
    piv = piv.dropna(axis=1, how="any") if piv.shape[0] else piv
    runs = sorted({r for r, _ in piv.index})
    unis = sorted({u for _, u in piv.index})
    # keep universes present in every run
    unis = [u for u in unis if all((r, u) in piv.index for r in runs)]
    months = list(piv.columns)
    nr, nu, nm = len(runs), len(unis), len(months)
    out = {"n_runs": nr, "n_universes": nu, "n_months": nm, "n": nr * nu * nm,
           "n_dropped": int(len(df) - nr * nu * nm)}
    if nm < 2 or nr * nu < 1:
        return out
    Y = np.array([[piv.loc[(r, u)].to_numpy(dtype=float) for u in unis] for r in runs])  # r x u x m
    gm = Y.mean()
    m_mean = Y.mean(axis=(0, 1))
    u_mean = Y.mean(axis=(0, 2))
    r_mean = Y.mean(axis=(1, 2))
    ru_mean = Y.mean(axis=2)
    ss_t = ((Y - gm) ** 2).sum()
    ss_m = nr * nu * ((m_mean - gm) ** 2).sum()
    ss_u = nr * nm * ((u_mean - gm) ** 2).sum()
    ss_r = nu * nm * ((r_mean - gm) ** 2).sum()
    ss_ru = nm * ((ru_mean - r_mean[:, None] - u_mean[None, :] + gm) ** 2).sum()
    df_m, df_u, df_r = nm - 1, nu - 1, nr - 1
    df_ru = (nr - 1) * (nu - 1)
    ss_e = ss_t - ss_m - ss_u - ss_r - ss_ru
    df_e = nr * nu * nm - 1 - df_m - df_u - df_r - df_ru
    ms = {k: (ss / d if d > 0 else None) for k, ss, d in
          (("month", ss_m, df_m), ("universe", ss_u, df_u), ("run", ss_r, df_r), ("run_universe", ss_ru, df_ru),
           ("residual", ss_e, df_e))}
    mse = ms["residual"]
    if mse is None:
        return out
    ms_ru = ms["run_universe"] if ms["run_universe"] is not None else mse
    v = {"residual": mse,
         "month": max(0.0, (ms["month"] - mse) / (nr * nu)) if ms["month"] is not None else 0.0,
         "run_universe": max(0.0, (ms_ru - mse) / nm) if ms["run_universe"] is not None else 0.0,
         "universe": max(0.0, (ms["universe"] - ms_ru) / (nr * nm)) if ms["universe"] is not None else 0.0,
         "run": max(0.0, (ms["run"] - ms_ru) / (nu * nm)) if ms["run"] is not None else 0.0}
    out.update(mean_pp=float(gm), sd_total_pp=float(Y.std(ddof=1)), mean_squares=ms,
               variance_pp2=v, sd_pp={k: math.sqrt(x) for k, x in v.items()},
               df={"month": df_m, "universe": df_u, "run": df_r, "run_universe": df_ru, "residual": df_e})
    return out


# ---------------------------------------------------------------------------
# Position bias
# ---------------------------------------------------------------------------

def canonical_run(camp):
    for r in camp.runs:
        info = camp.run_info.get(r) or {}
        if info.get("label_seed") == 0:
            return r
    return None


def position_bias(camp, B, seed):
    canon = canonical_run(camp)
    if canon is None:
        return {"note": "no canonical-order run (label seed 0) among the runs analysed"}, None
    others = [r for r in camp.runs if r != canon]
    if not others:
        return {"canonical_run": canon, "note": "no shuffled runs to compare with"}, None
    recs = []
    for sysdir in POSITION_SYSDIRS:
        for c1 in camp.cells_of(sysdir):
            if c1.run != canon:
                continue
            rows1 = camp.rows(c1)
            if not rows1:
                continue
            u1 = rows1[0]["u"]
            tick = list(u1.raw_universe)
            n = len(tick)
            other_rows = []
            for r in others:
                co = camp.find(r, c1.universe, sysdir)
                if co is not None and camp.rows(co):
                    other_rows.append({x["date"]: x for x in camp.rows(co)})
            if not other_rows:
                continue
            for x in rows1:
                peers = [o[x["date"]] for o in other_rows if x["date"] in o]
                if not peers:
                    continue
                for kind in ("executed", "p_final"):
                    w1 = x[kind]
                    if w1 is None or any(p[kind] is None for p in peers):
                        continue
                    w1t = {u1.reverse_map[a]: float(v) for a, v in w1.items() if a in u1.reverse_map}
                    wps = []
                    for p in peers:
                        up = p["u"]
                        wps.append({up.reverse_map[a]: float(v) for a, v in p[kind].items() if a in up.reverse_map})
                    for i, t in enumerate(tick):
                        w23 = float(np.mean([wp.get(t, 0.0) for wp in wps]))
                        dev = w1t.get(t, 0.0) - w23
                        recs.append({"sysdir": sysdir, "universe": c1.universe, "month": x["month"],
                                     "kind": kind, "ticker": t, "index": i, "pos": i / max(n - 1, 1),
                                     "dev_pp": dev, "dev_rel": dev / (100.0 / n), "n_assets": n})
    if not recs:
        return {"canonical_run": canon, "note": "no matching cells across runs"}, None
    df = pd.DataFrame(recs)

    def fit(sub, col="dev_pp"):
        sub = sub[np.isfinite(sub[col].to_numpy(dtype=float))]  # the statistics refuse non-finite values
        if len(sub) < 5 or sub["month"].nunique() < 3 or sub["pos"].nunique() < 2:
            return {"n": int(len(sub))}
        X = pd.DataFrame({"const": 1.0, "pos": sub["pos"].to_numpy()})
        r = S.wild_cluster_bootstrap_coef(sub[col].to_numpy(), X, sub["month"].tolist(), "pos", B=B, seed=seed)
        return {"slope": r["coef"], "se": r["se"], "t": r["t"], "p": r["p_two"], "ci95": list(r["ci95"]),
                "n": r["n"], "n_clusters": r["n_clusters"]}

    ex = df[df["kind"] == "executed"]
    pre = df[(df["kind"] == "p_final")]
    out = {"canonical_run": canon, "compared_runs": others,
           "primary_executed_pp": fit(ex), "primary_executed_relative_to_ew": fit(ex, "dev_rel"),
           "pre_harness_pp": fit(pre), "by_system_executed_pp": {s: fit(g) for s, g in ex.groupby("sysdir")},
           "by_universe_executed_pp": {u: fit(g) for u, g in ex.groupby("universe")}}
    lead = ex.groupby(["universe", "ticker", "index"])["dev_pp"].mean().reset_index()
    lead = lead.sort_values("dev_pp", ascending=False)
    out["top_tickers"] = lead.head(5).to_dict("records")
    nv = lead[lead["ticker"] == "NVDA"]
    out["NVDA"] = ({r["universe"]: {"canonical_index": int(r["index"]), "label": f"ASSET_{_label(int(r['index']))}",
                                    "mean_dev_pp": float(r["dev_pp"])} for r in nv.to_dict("records")}
                   if len(nv) else "NVDA is in no universe analysed")
    return out, ex


def _label(i):
    from ace_harness.market import anon_label
    return anon_label(i)


# ---------------------------------------------------------------------------

def run(campaign, out, exclude_runs=(), info_lag=0, boot=9999, n_perm=9999, seed=0):
    cid = check_id(exclude_runs, info_lag)
    camp = L.Campaign(campaign, exclude_runs=exclude_runs)
    feats = FeatureTable(camp, info_lag)
    pairs = all_pairs(camp)

    # features and profiles
    feature_rows, profiles = [], {}
    for uni in camp.universes:
        dates = sorted(set(feats.decision_dates(uni)) | {r["date"] for c in camp.cells if c.universe == uni
                                                          and c.kind == "ace" for r in camp.rows(c)})
        for d in dates:
            f = feats.at(uni, d)
            if f is not None:
                feature_rows.append({"universe": uni, "date": d, **f})
        form = feats.formation_dates(uni)
        vals = [feats.at(uni, d) for d in form]
        vals = [v for v in vals if v is not None]
        profiles[uni] = {"n_dates": len(form),
                         **{k: (float(np.mean([v[k] for v in vals if v[k] is not None]))
                                if any(v[k] is not None for v in vals) else None) for k in FEATURES}}
    prof_df = pd.DataFrame(profiles).T
    if len(prof_df) > 1:
        z = (prof_df[list(FEATURES)].astype(float) - prof_df[list(FEATURES)].astype(float).mean()) / \
            prof_df[list(FEATURES)].astype(float).std(ddof=0).replace(0, np.nan)
        for uni in profiles:
            profiles[uni]["z"] = {k: (None if pd.isna(z.loc[uni, k]) else float(z.loc[uni, k])) for k in FEATURES}

    # pairs: summaries, regressions, components
    pair_res, comps = {}, {}
    for name, p in pairs.items():
        df = p["df"]
        bad = ~np.isfinite(df["d"].to_numpy(dtype=float))
        if bad.any():  # a missing price gives NaN; research.common.stats refuses it, so drop and count
            df = p["df"] = df[~bad]
        pair_res[name] = {"kind": p["kind"], "n": int(len(df)), "n_dropped_nonfinite": int(bad.sum()),
                          "mean": L.ci_mean(df["d"].to_numpy(), df["month"].tolist(), boot, seed),
                          "sign_flip": S.sign_flip_permutation(df["d"].to_numpy(), df["month"].tolist(),
                                                               n_perm=n_perm, seed=seed),
                          "slopes": {f: slope_test(df, feats, f, boot, n_perm, seed) for f in FEATURES}}
        if p["kind"] == "twin_pooled":
            comps[name] = {"note": "not computed for stacked pairs (several pairs share a run x universe x month cell)"}
        else:
            comps[name] = variance_components(df)

    # multiplicity: every one-feature slope is exploratory except the PERSIST3 sign check
    for name, pr in pair_res.items():
        for key in ("p_wcb", "p_perm"):
            feats_p = [(k, v.get(key)) for k, v in pr["slopes"].items() if v.get(key) is not None]
            q = bh_qvalues([p for _, p in feats_p])
            for (k, _), qv in zip(feats_p, q):
                pr["slopes"][k]["q_bh_" + key[2:]] = qv
    n_tests = sum(1 for pr in pair_res.values() for v in pr["slopes"].values() if v.get("p_wcb") is not None)

    # placebo calibration
    placebo_name = "-".join(PLACEBO)
    plc = pair_res.get(placebo_name)
    if plc:
        ps = [s.get("p_wcb") for s in plc["slopes"].values() if s.get("p_wcb") is not None]
        rate = float(np.mean([p < 0.05 for p in ps])) if ps else None
    else:
        ps, rate = [], None
    if rate is None:
        plc_dec = "not applicable: no placebo pair (HARNESS+DEBATER and DEBATER+STOP) with features"
        primary_method = "wild cluster bootstrap"
    elif rate > 0.10:
        plc_dec = f"placebo rejection rate {rate:.0%} > 10%: switch primary inference to month-block permutation"
        primary_method = "month-block permutation"
    else:
        plc_dec = f"placebo rejection rate {rate:.0%} <= 10%: keep the wild cluster bootstrap as primary inference"
        primary_method = "wild cluster bootstrap"
    pkey = "p_perm" if primary_method == "month-block permutation" else "p_wcb"

    # PERSIST3 sign check on the H1-analog pair (HARNESS+MEMORY vs its first twin; its logged rerun otherwise)
    h1 = next((n for n in pair_res if n.startswith("memory-")), None) or \
        next((n for n in pair_res if n.startswith("memlog-")), None)
    sign_out = {"pair": h1, "moderator": MODERATOR, "registered_sign": "+"}
    if h1 and pair_res[h1]["slopes"][MODERATOR].get("t") is not None:
        s = pair_res[h1]["slopes"][MODERATOR]
        p_plc = (plc["slopes"][MODERATOR].get(pkey) if plc else None)
        sign_out.update(slope=s["slope_pp_per_sd"], t=s["t"], placebo_p=p_plc, placebo_p_method=pkey)
        opposite = s["slope_pp_per_sd"] < 0 and abs(s["t"]) > 2
        placebo_null = p_plc is not None and p_plc >= 0.05
        if opposite and placebo_null:
            sign_dec = "2024 shows the opposite sign with abs(t) > 2 and the placebo pair is null: the PERSIST3 sign " \
                       "changes to (-); disclose the change"
            sign_out["sign"] = "-"
        else:
            sign_dec = "the PERSIST3 sign stays (+)" + (" (opposite sign with abs(t) > 2, but the placebo pair is not "
                                                       "null)" if opposite else "")
            sign_out["sign"] = "+"
    else:
        sign_dec = "not applicable: no HARNESS+MEMORY pair with PERSIST3 values; the sign stays (+)"
        sign_out["sign"] = "+"

    # MDE (decided in power.json)
    mde = {"note": "the gate for this MDE is in power.json (gates.md heading 'power')"}
    if h1 and comps.get(h1, {}).get("sd_pp"):
        sd = comps[h1]["sd_pp"]
        stream = math.sqrt(sd["run"] ** 2 + sd["run_universe"] ** 2)
        mde.update(pair=h1, inputs={"sigma_month": sd["month"], "sigma_e": sd["residual"], "sigma_stream": stream,
                                    "sigma_universe": sd["universe"]})
        mde["month_and_residual"] = P.heldout_mde(sd["month"], sd["residual"])
        mde["with_stream_and_universe"] = P.heldout_mde(sd["month"], sd["residual"], stream, sd["universe"])
        mde["mde_pp"] = mde["month_and_residual"]["mde"]

    # position bias
    pb, _ = position_bias(camp, boot, seed)
    prim = pb.get("primary_executed_pp") or {}
    if prim.get("slope") is None:
        pb_dec = "not applicable: " + pb.get("note", "position-bias test could not be run")
    elif prim["slope"] < 0 and prim["p"] < 0.05:
        pb_dec = "canonical order favours early labels (test rejects at 5%): disclose it as the run-1 effect"
    else:
        pb_dec = "the position-bias test does not reject at 5% in the direction of early labels: no disclosure needed"

    outcome = {"placebo_rejection_rate": rate, "placebo_p_values": ps, "primary_inference": primary_method,
               "persist3": sign_out,
               "position_bias": {k: prim.get(k) for k in ("slope", "t", "p", "ci95", "n")} if prim else None,
               "variant": {"exclude_runs": list(exclude_runs), "info_lag": int(info_lag)}}
    decision = f"Placebo: {plc_dec}. PERSIST3: {sign_dec}. Position bias: {pb_dec}."
    results = {"units": "pp per month (pairs, slopes per SD of the feature); features as documented",
               "variant": {"exclude_runs": list(exclude_runs), "info_lag": int(info_lag), "runs": camp.runs},
               "decisions": {"placebo": plc_dec, "persist3": sign_dec, "position_bias": pb_dec},
               "multiplicity": {"n_slope_tests": n_tests, "status": "exploratory, unadjusted p values; q_bh_* are "
                                "Benjamini-Hochberg q values within each pair over its features. Only the PERSIST3 "
                                "sign check is confirmatory (gates.md 0.6)."},
               "features": feature_rows, "profiles": profiles, "pairs": pair_res, "noise_components": comps,
               "mde": mde, "position_bias": pb, "boot": boot, "n_perm": n_perm, "seed": seed,
               "missing": camp.missing, "campaign": camp.dir,
               "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    gate = {"rule": L.gate_rule(cid), "outcome": outcome, "decision": decision}
    L.write_check(out, cid, TITLE + _variant_label(exclude_runs, info_lag), outcome, decision, results,
                  _markdown(gate, results, primary_method))
    return {"check": cid, "gate": gate, "results": results}


def _variant_label(exclude_runs, info_lag):
    parts = []
    if exclude_runs:
        parts.append("excluding " + ", ".join(exclude_runs))
    if info_lag:
        parts.append(f"features at info lag {info_lag}")
    return f" ({'; '.join(parts)})" if parts else ""


def _markdown(gate, res, primary_method):
    f = L.fmt
    out = [f"Runs: {', '.join(res['variant']['runs'])}; features through "
           + ("t" if not res["variant"]["info_lag"] else f"t minus {res['variant']['info_lag']} trading day(s)")
           + f". Pairs are path level (each system at its own states). Primary inference: {primary_method}."]
    if res["missing"]:
        out.append(f"Missing ({len(res['missing'])}): " + "; ".join(res["missing"][:4])
                   + (" ..." if len(res["missing"]) > 4 else ""))
    out += ["", "## Universe profiles (2023 formation window, means)"]
    out += L.md_table(["universe", "n"] + list(FEATURES),
                      [[u, p["n_dates"]] + [f(p[k], 2) for k in FEATURES] for u, p in res["profiles"].items()])
    out += ["", f"## Pairs: mean d (pp/month) and one-feature slopes (pp per SD; exploratory, unadjusted: "
                f"* p < 0.05 by the primary method, {res['multiplicity']['n_slope_tests']} slope tests; BH q values in "
                "the JSON; only the PERSIST3 sign check is confirmatory)"]
    pkey = "p_perm" if primary_method == "month-block permutation" else "p_wcb"
    rows = []
    for name, p in res["pairs"].items():
        m = p["mean"]
        cells = []
        for k in FEATURES:
            s = p["slopes"][k]
            if s.get("slope_pp_per_sd") is None:
                cells.append("-")
            else:
                cells.append(f(s["slope_pp_per_sd"]) + ("*" if (s.get(pkey) or 1) < 0.05 else ""))
        rows.append([name, p["n"], f"{f(m['mean'])} [{f(m['ci95'][0])}, {f(m['ci95'][1])}]"] + cells)
    out += L.md_table(["pair", "n", "mean [CI]"] + list(FEATURES), rows)
    out += ["", "## Noise components (SD, pp/month; method of moments)"]
    rows = []
    for name, c in res["noise_components"].items():
        sd = c.get("sd_pp") or {}
        if c.get("note") and not sd:  # e.g. stacked pairs: say why instead of a row of dashes
            rows.append([name, "-", c["note"], "", "", "", "", ""])
            continue
        rows.append([name, c.get("n", 0), f(sd.get("month")), f(sd.get("universe")), f(sd.get("run")),
                     f(sd.get("run_universe")), f(sd.get("residual")), f(c.get("sd_total_pp"))])
    out += L.md_table(["pair", "n", "month", "universe", "run", "run:universe", "residual", "total"], rows)
    m = res["mde"]
    if m.get("mde_pp") is not None:
        out.append(f"MDE for H1 with {m['pair']}'s path-level components (8 universes, 408 decisions): "
                   f"{f(m['mde_pp'], 3)} pp/month; with stream and universe terms "
                   f"{f(m['with_stream_and_universe']['mde'], 3)}. The gate is applied in power.json.")
    pb = res["position_bias"]
    out += ["", f"## Position bias (canonical run {pb.get('canonical_run', '-')})"]
    if pb.get("primary_executed_pp", {}).get("slope") is not None:
        rows = [["executed, all harness-based systems (pp)", pb["primary_executed_pp"]],
                ["executed, relative to EW weight", pb["primary_executed_relative_to_ew"]],
                ["pre-harness, ace systems (pp)", pb["pre_harness_pp"]]]
        out += L.md_table(["weights", "slope (first to last label)", "95% CI", "p", "n"],
                          [[k, f(v.get("slope")), f"[{f((v.get('ci95') or [None])[0])}, "
                                                  f"{f((v.get('ci95') or [None, None])[1])}]", f(v.get("p"), 3),
                            v.get("n")] for k, v in rows])
        out.append(f"NVDA: {pb.get('NVDA')}")
    else:
        out.append(pb.get("note", "not run"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=TITLE)
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude_runs", nargs="*", default=[])
    ap.add_argument("--info_lag", type=int, default=0)
    ap.add_argument("--boot", type=int, default=9999)
    ap.add_argument("--perm", type=int, default=9999)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    res = run(args.campaign, args.out, tuple(args.exclude_runs), args.info_lag, args.boot, args.perm, args.seed)
    print(f"[{res['check']}] {res['gate']['decision']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
