"""Power, non-inferiority dilution and evidence budget for the held-out design.

    python3 -m research.step0.power --out OUT [--from DIR] [--campaign C]

Writes OUT/power.json and OUT/power.md. --from (default OUT) is where the
0.6_regimes*.json and 0.7_same_state_noise.json outputs are read; --campaign is
accepted for the Step 0 driver and not used.

Inputs of the primary H1 scenario (same_state_components): both from 0.7's
same-state d12, sigma_e = its pooled within-month SD and sigma_month^2 = the
variance of its month means minus the sampling part mean_m(sigma_e^2 / n_m).
The fallbacks are reported as scenarios, not as bounds: sigma_shadow with 0.6's
month term puts d12's month variance into sigma_e (where it averages out over
decisions) and adds 0.6's month term, so its MDE can lie above or below the
primary one; 0.6's path-level components include the noise of states that have
diverged. gates.md 'power' records this composition.

Model of a same-state paired difference d (pp/month) for decision i in
calendar month m, universe u and stream s (a stream is one (universe, start)
path with its own label order):
    d_i = delta + a_m + b_u + c_s + e_i,
    a ~ (0, sigma_month^2), b ~ (0, sigma_universe^2), c ~ (0, sigma_stream^2),
    e ~ (0, sigma_e^2), all independent.
The mean over N decisions has
    Var = (sigma_month^2 * sum_m n_m^2 + sigma_universe^2 * sum_u n_u^2
           + sigma_stream^2 * sum_s n_s^2 + sigma_e^2 * N) / N^2,
which is what a month-clustered standard error estimates when only the month
term is present (paired_mean_se). The MDE of a one-sided level-alpha test with
power 1 - beta is (q_{1-alpha} + q_{1-beta}) * SE, with normal quantiles (or
Student t with df degrees of freedom).

Study 4 design (plan section 5.5): 8 universes x 3 staggered streams with
first decisions Feb 2025, Jun 2025 and Oct 2025, all ending Oct 2026: 21 + 17 +
13 = 51 decisions per universe, 408 per arm, 21 month clusters. The 0.7 rule's
2 extra streams start their decisions in Apr 2025 and Aug 2025 (19 and 15).

Non-inferiority dilution (H4): SAGE equals BASE when no lesson is active, so
VG_i = A_i (delta_active + a_m + e_i) with A_i ~ Bernoulli(p):
    E[VG] = p delta_active,
    Var(VG_i) = p (sigma_month^2 + sigma_e^2 + delta_active^2) - p^2 delta_active^2,
    Cov(VG_i, VG_j | same month) = p^2 sigma_month^2,
and the claim passes when mean - q_{1-alpha} SE > margin (-0.20 pp/month):
    P(pass) = Phi((p delta_active - margin) / SE - q_{1-alpha}).

Evidence budget: a rule's monthly cross-sectional rank IC in one universe is
IC_m + noise, IC_m ~ (ic_mean, ic_sd^2) shared by the universes in a month (or
independent per universe with shared=False), noise variance 1/(n_names - 1)
(the null variance of Spearman's rho). The universe-averaged IC over T months
has t = ic_mean sqrt(T) / sqrt(v), v = ic_sd^2 [/U] + 1 / ((n_names - 1) U), so
T(t) = t^2 v / ic_mean^2.

The formulas are checked against Monte Carlo simulation in
research/tests/test_step0_b.py.
"""
import argparse
import glob
import json
import math
import os
import statistics
import sys

PLAN_DEFAULTS = {"sigma_e": 1.2, "sigma_month": 0.3}  # plan section 5.7
MDE_THRESHOLD = 0.30           # pp/month, gates.md "power"
NI_MARGIN = -0.20              # pp/month, H4
STUDY4_STREAMS = (0, 4, 8)     # first decision month index; month 0 = Feb 2025, month 20 = Oct 2026
EXTRA_STREAMS = (2, 6)         # Apr 2025 and Aug 2025 (0.7 rule)
STUDY4_MONTHS = 21
PRIMARY_RATIONALE = (
    "H1 is a same-state paired estimand (plan section 5.5). Primary: both components from 0.7's same-state d12, "
    "sigma_e = the pooled within-month SD and sigma_month^2 = the between-month variance of the month means minus "
    "its sampling part (mean of sigma_e^2 / n_m). Without that split: sigma_e = sigma_shadow and 0.6's month "
    "component (d12's month variance then sits in sigma_e, where it averages out, so this is not a bound: its MDE "
    "can be above or below the primary one). Without 0.7: 0.6's path-level components of the H1-analog pair "
    "(path-level noise also contains the noise of states that have diverged).")
COMPOSITION_NOTE = (
    "gates.md 'power' defines how the measured noise of 0.6 and 0.7 combine (definitions added 2026-12-05, before "
    "any Step 0 output on campaign_2024); this code applies them as described in primary_rationale. Every scenario "
    "is reported.")
CHECK_ID = "power"
TITLE = "Power and MDE for the held-out design, non-inferiority dilution, evidence budget"


# ---------------------------------------------------------------------------
# Quantiles
# ---------------------------------------------------------------------------

def _betacf(a, b, x):
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = tiny if abs(d) < tiny else d
    d = 1.0 / d
    h = d
    for m in range(1, 10000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def betainc(a, b, x):
    """Regularised incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1.0 - x) / b


def t_cdf(t, df):
    x = df / (df + t * t)
    tail = 0.5 * betainc(df / 2.0, 0.5, x)
    return 1.0 - tail if t > 0 else tail


def quantile(p, df=None):
    """Normal quantile (df=None) or Student t quantile with df degrees of freedom."""
    if df is None:
        return statistics.NormalDist().inv_cdf(p)
    lo, hi = -1e3, 1e3
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def norm_cdf(x):
    return statistics.NormalDist().cdf(x)


# ---------------------------------------------------------------------------
# Designs and the SE of a paired mean
# ---------------------------------------------------------------------------

def study4_design(n_universes=8, streams=STUDY4_STREAMS, n_months=STUDY4_MONTHS):
    """[(month, universe, stream)] for every decision of one arm: each
    (universe, stream) decides every month from its first month to the last."""
    out = []
    for u in range(n_universes):
        for s, first in enumerate(streams):
            for m in range(first, n_months):
                out.append((m, u, (u, s)))
    return out


def _counts(keys):
    c = {}
    for k in keys:
        c[k] = c.get(k, 0) + 1
    return c


def design_summary(design):
    months = _counts(d[0] for d in design)
    unis = _counts(d[1] for d in design)
    streams = _counts(d[2] for d in design)
    return {"N": len(design), "n_months": len(months), "n_universes": len(unis), "n_streams": len(streams),
            "sum_nm2": sum(v * v for v in months.values()), "sum_nu2": sum(v * v for v in unis.values()),
            "sum_ns2": sum(v * v for v in streams.values())}


def paired_mean_se(design, sigma_month, sigma_e, sigma_universe=0.0, sigma_stream=0.0):
    """SE of the mean of d over the design (list of (month, universe, stream))."""
    s = design_summary(design)
    N = s["N"]
    var = (sigma_month ** 2 * s["sum_nm2"] + sigma_universe ** 2 * s["sum_nu2"]
           + sigma_stream ** 2 * s["sum_ns2"] + sigma_e ** 2 * N) / N ** 2
    return math.sqrt(var)


def mde(se, alpha=0.05, power=0.80, sided=1, df=None):
    """Minimum detectable effect (absolute value) of a level-alpha test."""
    return (quantile(1.0 - alpha / sided, df) + quantile(power, df)) * se


def power_at(effect, se, alpha=0.05, sided=1, df=None):
    """Power of the one-sided (in the direction of effect) level-alpha test;
    normal approximation (df is used for the critical value only)."""
    if se <= 0:
        return 1.0 if effect != 0 else alpha
    return norm_cdf(abs(effect) / se - quantile(1.0 - alpha / sided, df))


def heldout_mde(sigma_month, sigma_e, sigma_stream=0.0, sigma_universe=0.0, n_universes=8,
                streams=STUDY4_STREAMS, alpha=0.05, power=0.80, df=None):
    design = study4_design(n_universes, streams)
    se = paired_mean_se(design, sigma_month, sigma_e, sigma_universe, sigma_stream)
    s = design_summary(design)
    return {"se": se, "mde": mde(se, alpha, power, 1, df), "N": s["N"], "n_months": s["n_months"],
            "n_universes": n_universes, "streams": list(streams), "alpha": alpha, "power": power,
            "power_at_2024_effect_-0.45": power_at(-0.45, se, alpha), "power_at_half_-0.225": power_at(-0.225, se, alpha),
            "inputs": {"sigma_month": sigma_month, "sigma_e": sigma_e, "sigma_stream": sigma_stream,
                       "sigma_universe": sigma_universe}}


# ---------------------------------------------------------------------------
# Non-inferiority dilution and the evidence budget
# ---------------------------------------------------------------------------

def noninferiority(activation, active_effect, sigma_e, sigma_month, design=None, margin=NI_MARGIN, alpha=0.05):
    """{mean, se, p_pass}: the H4 claim (one-sided lower bound > margin) when a
    share `activation` of decisions is active with effect active_effect."""
    design = design or study4_design()
    s = design_summary(design)
    N, p, dlt = s["N"], float(activation), float(active_effect)
    var_i = p * (sigma_month ** 2 + sigma_e ** 2 + dlt ** 2) - (p * dlt) ** 2
    cov_sum = p * p * sigma_month ** 2 * (s["sum_nm2"] - N)
    se = math.sqrt(max(N * var_i + cov_sum, 0.0)) / N
    mean = p * dlt
    p_pass = norm_cdf((mean - margin) / se - quantile(1.0 - alpha)) if se > 0 else float(mean > margin)
    return {"activation": p, "active_effect": dlt, "mean": mean, "se": se, "p_pass": p_pass, "margin": margin}


def evidence_budget(ic_mean, ic_sd, n_names, n_universes, t_target=3.0, shared=True):
    """{months, months_ceil, per_month_sd}: months of pooled evidence a rule
    with this IC needs to reach t = t_target."""
    if ic_mean == 0:
        return {"months": None, "months_ceil": None, "per_month_sd": None}
    samp = 1.0 / (n_names - 1)
    v = (ic_sd ** 2 if shared else ic_sd ** 2 / n_universes) + samp / n_universes
    months = t_target ** 2 * v / ic_mean ** 2
    return {"months": months, "months_ceil": int(math.ceil(months - 1e-12)), "per_month_sd": math.sqrt(v)}


def t_after(months, ic_mean, ic_sd, n_names, n_universes, shared=True):
    samp = 1.0 / (n_names - 1)
    v = (ic_sd ** 2 if shared else ic_sd ** 2 / n_universes) + samp / n_universes
    return ic_mean * math.sqrt(months) / math.sqrt(v)


# ---------------------------------------------------------------------------
# Reading measured components
# ---------------------------------------------------------------------------

def _load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _find_key(obj, key):
    if isinstance(obj, dict):
        if key in obj and isinstance(obj[key], (int, float)) and not isinstance(obj[key], bool):
            return float(obj[key])
        for v in obj.values():
            r = _find_key(v, key)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = _find_key(v, key)
            if r is not None:
                return r
    return None


def primary_regime_file(src):
    """The 0.6 output gates.md names primary: all runs, or the run-1-excluded
    variant when 0.1_integrity excluded run 1. Returns (path or None, note)."""
    integ = _load(os.path.join(src, "0.1_integrity.json"))
    excluded, unverifiable = [], []
    if integ:
        for run, v in ((integ.get("gate") or {}).get("outcome") or {}).items():
            if isinstance(v, dict) and v.get("verdict") == "exclude":
                excluded.append(run)
            elif isinstance(v, dict) and v.get("verdict") == "unverifiable":
                unverifiable.append(run)
    if "run1" in unverifiable and "run1" not in excluded:
        # report.UNDETERMINED_PRIMARY: gates.md 0.6 picks the variant from 0.1's verdict on run1
        note = ("0.1 could not apply its rule to run1 (read by hand): primary 0.6 variant undetermined; "
                "all runs used provisionally")
        path = os.path.join(src, "0.6_regimes.json")
        return (path if os.path.exists(path) else None), note
    if excluded:
        cands = [os.path.join(src, "0.6_regimes_excl_" + "_".join(sorted(excluded)) + ".json")]
        cands += sorted(glob.glob(os.path.join(src, "0.6_regimes_excl_*.json")))
        for c in cands:
            if os.path.exists(c):
                return c, f"0.1 excluded {', '.join(excluded)}: primary 0.6 variant {os.path.basename(c)}"
        note = f"0.1 excluded {', '.join(excluded)} but no run-excluded 0.6 output exists; using all runs"
    elif integ:
        note = "0.1 keeps every run: primary 0.6 variant is all runs"
    else:
        note = "0.1_integrity output missing: primary 0.6 variant taken as all runs"
    path = os.path.join(src, "0.6_regimes.json")
    return (path if os.path.exists(path) else None), note


def same_state_components(month_clustered):
    """(sigma_month, sigma_e, info) of the same-state d12 from 0.7's month
    split (results.month_clustered: sd_between_months, sd_within_months,
    month_n), by the one-way method of moments for unbalanced months:
        sigma_e^2     = pooled within-month variance,
        sigma_month^2 = max(0, var(month means) - mean_m(sigma_e^2 / n_m)).
    None when the split is missing."""
    mc = month_clustered or {}
    between, within, n_m = mc.get("sd_between_months"), mc.get("sd_within_months"), mc.get("month_n") or {}
    counts = [int(v) for v in (n_m.values() if isinstance(n_m, dict) else n_m) if v]
    if between is None or within is None or not counts:
        return None
    noise = sum(within ** 2 / n for n in counts) / len(counts)
    var_month = max(0.0, between ** 2 - noise)
    return math.sqrt(var_month), float(within), {"sd_between_months": between, "sd_within_months": within,
                                                 "n_months": len(counts), "mean_n_per_month": sum(counts) / len(counts),
                                                 "sampling_part_of_between_var": noise,
                                                 "var_month_untruncated": between ** 2 - noise}


def measured_inputs(src):
    """Components from 0.6 (path-level variance components of the H1-analog
    pair) and 0.7 (sigma_shadow, the same-state per-decision SD, and its
    between/within-month split)."""
    out = {"notes": []}
    path, note = primary_regime_file(src)
    out["notes"].append(note)
    reg = _load(path) if path else None
    if reg:
        m = (reg.get("results") or {}).get("mde") or {}
        inp = m.get("inputs") or {}
        out["regime_file"] = os.path.basename(path)
        out["regime_pair"] = m.get("pair")
        out["regime"] = {k: inp.get(k) for k in ("sigma_month", "sigma_e", "sigma_stream", "sigma_universe")}
    else:
        out["notes"].append("0.6_regimes output missing")
    ss = _load(os.path.join(src, "0.7_same_state_noise.json"))
    sig = None
    if ss:
        sig = _find_key(ss.get("gate") or {}, "sigma_shadow_pp")
        if sig is None:
            sig = _find_key(ss, "sigma_shadow")
    if sig is not None:
        out["sigma_shadow"] = sig
    else:
        out["notes"].append("0.7_same_state_noise output (sigma_shadow) missing")
    split = same_state_components(((ss or {}).get("results") or {}).get("month_clustered"))
    if split is not None:
        out["same_state"] = {"sigma_month": split[0], "sigma_e": split[1], **split[2]}
    elif ss:
        out["notes"].append("0.7 output has no between/within-month split (results.month_clustered)")
    return out


def run(out, src=None, alpha=0.05, power=0.80):
    src = src or out
    meas = measured_inputs(src)
    reg = meas.get("regime") or {}
    sig_shadow = meas.get("sigma_shadow")
    scen = {"plan_defaults": heldout_mde(PLAN_DEFAULTS["sigma_month"], PLAN_DEFAULTS["sigma_e"], alpha=alpha,
                                         power=power)}
    primary, primary_name = None, None
    if reg.get("sigma_e") is not None and reg.get("sigma_month") is not None:
        scen["0.6_path_level"] = heldout_mde(reg["sigma_month"], reg["sigma_e"], alpha=alpha, power=power)
        scen["0.6_path_level_with_stream_and_universe"] = heldout_mde(
            reg["sigma_month"], reg["sigma_e"], reg.get("sigma_stream") or 0.0, reg.get("sigma_universe") or 0.0,
            alpha=alpha, power=power)
        primary, primary_name = scen["0.6_path_level"], "0.6_path_level"
    if sig_shadow is not None:
        # sigma_shadow is the SD of d12 pooled over all states, so it already holds d12's month variance, but in
        # sigma_e, where it averages out; 0.6's month term is added on top. Not a bound in either direction
        # (reported; primary only when 0.7 has no between/within-month split)
        sm = reg.get("sigma_month")
        sm_note = "0.6 month component" if sm is not None else "plan default 0.3 (0.6 missing)"
        sm = sm if sm is not None else PLAN_DEFAULTS["sigma_month"]
        name = "0.7_sigma_shadow_plus_0.6_month"
        scen[name] = heldout_mde(sm, sig_shadow, alpha=alpha, power=power)
        scen[name]["sigma_month_source"] = sm_note
        scen[name]["note"] = ("sigma_e = sigma_shadow, which already contains d12's month variance (there it "
                              "averages out), plus 0.6's month term: not a bound in either direction")
        primary, primary_name = scen[name], name
    ss = meas.get("same_state")
    if ss is not None:
        scen["0.7_same_state"] = heldout_mde(ss["sigma_month"], ss["sigma_e"], alpha=alpha, power=power)
        scen["0.7_same_state"]["sigma_month_source"] = "0.7 between-month variance minus its sampling part"
        scen["0.7_same_state_t_df20"] = heldout_mde(ss["sigma_month"], ss["sigma_e"], alpha=alpha, power=power,
                                                    df=STUDY4_MONTHS - 1)
        primary, primary_name = scen["0.7_same_state"], "0.7_same_state"
    base = primary or scen["plan_defaults"]
    sm, se_ = base["inputs"]["sigma_month"], base["inputs"]["sigma_e"]
    scen["primary_with_10_universes"] = heldout_mde(sm, se_, n_universes=10, alpha=alpha, power=power)
    scen["primary_with_5_streams"] = heldout_mde(sm, se_, streams=tuple(sorted(STUDY4_STREAMS + EXTRA_STREAMS)),
                                                 alpha=alpha, power=power)
    ni = [noninferiority(p, d, se_, sm) for p in (0.05, 0.10, 0.15, 0.25, 0.50, 1.00)
          for d in (-1.0, -0.5, -0.25, 0.0, 0.25)]
    budget = [{"ic_mean": ic, "ic_sd": sd, "n_names": n, "n_universes": U,
               **evidence_budget(ic, sd, n, U)} for ic in (0.02, 0.05, 0.10, 0.20) for sd in (0.0, 0.10)
              for n in (12, 15) for U in (4, 8)]
    if primary is None:
        outcome = {"mde_pp": None, "inputs": None, "threshold_pp": MDE_THRESHOLD}
        decision = "not applicable: no measured noise (0.6_regimes and 0.7_same_state_noise outputs missing)"
    else:
        m10 = scen["primary_with_10_universes"]["mde"]
        outcome = {"mde_pp": primary["mde"], "se_pp": primary["se"], "scenario": primary_name,
                   "inputs": primary["inputs"], "N": primary["N"], "n_months": primary["n_months"],
                   "threshold_pp": MDE_THRESHOLD, "mde_pp_at_10_universes": m10,
                   "mde_pp_other_scenarios": {k: v["mde"] for k, v in scen.items()
                                              if k not in (primary_name, "primary_with_10_universes")},
                   "composition": COMPOSITION_NOTE}
        undetermined = [n for n in meas.get("notes", []) if "primary 0.6 variant undetermined" in n]
        if undetermined and primary_name != "0.7_same_state":
            outcome["regime_variant"] = undetermined[0]
        if primary["mde"] > MDE_THRESHOLD:
            decision = (f"MDE {primary['mde']:.3f} pp/month > 0.30: add the next 2 baskets in maximin order "
                        f"(decided before any held-out call; with 10 universes the MDE is {m10:.3f})")
        else:
            decision = f"MDE {primary['mde']:.3f} pp/month <= 0.30: keep 8 universes"
        if outcome.get("regime_variant"):
            decision += (" (provisional: the MDE uses 0.6 noise components, and " + outcome["regime_variant"]
                         + ")")
    results = {"units": "pp per month", "measured": meas, "scenarios": scen, "primary_scenario": primary_name,
               "primary_rationale": PRIMARY_RATIONALE, "composition": COMPOSITION_NOTE,
               "design": design_summary(study4_design()), "noninferiority": ni, "evidence_budget": budget,
               "alpha": alpha, "power": power, "source_dir": os.path.abspath(src)}
    from research.step0 import report
    report.write_check(out, CHECK_ID, TITLE, outcome, decision, results, _markdown(results))
    return {"check": CHECK_ID, "gate": {"outcome": outcome, "decision": decision}, "results": results}


def _f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def _markdown(res):
    from research.step0.report import md_table
    sc = res["scenarios"]
    prim = res["primary_scenario"]
    L = ["Same-state paired mean, month clusters, one-sided alpha 0.05, power 0.80 (normal quantiles unless "
         "noted). Units pp/month.", "", f"Measured inputs: {'; '.join(res['measured']['notes'])}.",
         f"Primary scenario: {prim or 'none'}"
         + (f" (MDE {_f(sc[prim]['mde'])}; with 10 universes {_f(sc['primary_with_10_universes']['mde'])}, with 5 "
            f"streams {_f(sc['primary_with_5_streams']['mde'])})" if prim else "") + ".",
         f"Composition: {res['composition']}", "",
         "## MDE for H1 (408 decisions per arm, 21 months, 8 universes unless noted)"]
    rows = []
    for name, s in res["scenarios"].items():
        i = s["inputs"]
        rows.append([name, _f(i["sigma_e"], 2), _f(i["sigma_month"], 2), _f(i["sigma_stream"], 2),
                     _f(i["sigma_universe"], 2), s["N"], _f(s["se"]), _f(s["mde"]),
                     _f(s["power_at_2024_effect_-0.45"], 2), _f(s["power_at_half_-0.225"], 2)])
    L += md_table(["scenario", "sigma_e", "sigma_month", "sigma_stream", "sigma_univ", "N", "SE", "MDE",
                   "power at -0.45", "power at -0.225"], rows)
    L += ["", "## H4 non-inferiority (margin -0.20): probability the claim passes",
          "Rows: activation rate; columns: effect when active (pp/month)."]
    effs = sorted({r["active_effect"] for r in res["noninferiority"]})
    acts = sorted({r["activation"] for r in res["noninferiority"]})
    tab = {(r["activation"], r["active_effect"]): r["p_pass"] for r in res["noninferiority"]}
    L += md_table(["activation"] + [f"{e:+.2f}" for e in effs],
                  [[f"{a:.2f}"] + [_f(tab[(a, e)], 2) for e in effs] for a in acts])
    L += ["", "## Evidence budget: months for t = 3 (IC shared across universes in a month)"]
    rows = [[b["ic_mean"], b["ic_sd"], b["n_names"], b["n_universes"], _f(b["months"], 1)]
            for b in res["evidence_budget"] if b["n_names"] == 12]
    L += md_table(["IC mean", "IC monthly SD", "names", "universes", "months"], rows)
    return L


def main(argv=None):
    ap = argparse.ArgumentParser(description=TITLE)
    ap.add_argument("--out", required=True)
    ap.add_argument("--from", dest="src", default=None, help="directory with 0.6/0.7 outputs (default: --out)")
    ap.add_argument("--campaign", default=None, help="accepted for the Step 0 driver; not used")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--power", type=float, default=0.80)
    args = ap.parse_args(argv)
    res = run(args.out, args.src, args.alpha, args.power)
    print(f"[{CHECK_ID}] {res['gate']['decision']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
