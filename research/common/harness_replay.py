"""Offline replays of the two conviction harnesses, a strength-scaled
variant for the Step 0.4 sweep, and the inverse map that rebuilds a
proposal's shape from executed weights.

All allocations are PERCENT dicts keyed by anonymous label + "CASH".
`universe` is an ace_harness.market.MarketUniverse whose data_cache holds the
price frames the system actually read (campaign.universe_for_cell builds one
from the campaign snapshot under the right price source).

  ace_apply            ace_harness ConvictionHarness (what every ace cell executed)
  react_apply          numeric copy of ReAct/yesharnessgpt.py apply_institutional_harness
                       + normalize_allocations (what HARNESS cells recorded)
  LambdaHarness        ConvictionHarness with the selection overlay scaled by lam and
                       the exposure stages optional
  pre_overlay_from_executed   p proportional to x / f with f = (1 + score) * tilt
"""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

from ace_harness.risk_harness import ConvictionHarness
from research.common.campaign import REPO_ROOT, react_normalize

try:  # present once the info-lag change is in; identical to current_date at lag 0
    from ace_harness.risk_harness import _asof
except ImportError:  # pragma: no cover - older checkouts
    def _asof(universe, current_date):
        info_date = getattr(universe, "info_date", None)
        return info_date(current_date) if callable(info_date) else current_date

TILT_SPREAD = 0.28  # ConvictionHarness rank tilt: 1 + 0.28 * (0.5 - rank_pct)


# ---------------------------------------------------------------------------
# Scores and overlay factors
# ---------------------------------------------------------------------------

def _score(closes):
    cp = float(closes.iloc[-1])
    m20 = cp / float(closes.iloc[-20]) - 1.0 if len(closes) >= 21 else 0.0
    m60 = cp / float(closes.iloc[-60]) - 1.0 if len(closes) >= 61 else 0.0
    m120 = cp / float(closes.iloc[-120]) - 1.0 if len(closes) >= 121 else 0.0
    composite = 0.20 * m20 + 0.30 * m60 + 0.50 * m120
    sma50 = float(closes.tail(50).mean()) if len(closes) >= 50 else cp
    sma200 = float(closes.tail(200).mean()) if len(closes) >= 200 else cp
    trend = (cp / max(sma50, 1e-9) - 1.0) + (sma50 / max(sma200, 1e-9) - 1.0)
    return float(np.clip(0.6 * composite + 0.4 * trend, -0.55, 0.80))


def conviction_scores(universe, date, asof=None):
    """{asset: clipped conviction score} as ConvictionHarness step 1 computes
    it from closes through asof (default: the universe's info date for date)."""
    asof = _asof(universe, date) if asof is None else asof
    return {a: _score(universe.data_cache[a].loc[:asof]["Close"]) for a in universe.anon_universe}


def rank_tilts(universe, scores, lam=1.0):
    """{asset: 1 + lam * 0.28 * (0.5 - rank_pct)}; rank by score, best first,
    ties in universe order (Python's stable sort, as the harness does)."""
    ranked = sorted(universe.anon_universe, key=lambda a: scores.get(a, 0.0), reverse=True)
    n = len(ranked)
    slope = TILT_SPREAD * lam
    return {a: 1.0 + slope * (0.5 - i / max(n - 1, 1)) for i, a in enumerate(ranked)}


def overlay_factors(universe, date, lam=1.0, asof=None):
    """{asset: f_a = (1 + lam * score_a) * tilt_a}: the per-asset selection
    multiplier of the conviction overlay (vol targeting and breadth are common
    scalars on top)."""
    scores = conviction_scores(universe, date, asof)
    tilts = rank_tilts(universe, scores, lam)
    return {a: (1.0 + lam * scores[a]) * tilts[a] for a in universe.anon_universe}


# ---------------------------------------------------------------------------
# Harnesses
# ---------------------------------------------------------------------------

def ace_apply(universe, alloc_pct, date, portfolio_value=1e6):
    """ConvictionHarness(universe).apply(...) (stateless; ignores the
    proposal's CASH and portfolio_value)."""
    return ConvictionHarness(universe).apply(alloc_pct, date, portfolio_value)


class LambdaHarness(ConvictionHarness):
    """ConvictionHarness with its selection overlay scaled by lam:
        weight *= (1 + lam * score),   tilt = 1 + lam * 0.28 * (0.5 - rank_pct).
    lam=1 with exposure=True is ConvictionHarness exactly (same arithmetic);
    lam=0 removes the selection overlay. exposure=False skips the vol-target and
    breadth steps, so CASH = 100 - sum of the assets (then the same clip and
    renormalisation, which also rescales an over-100 equity to 100).
    lam is meant to lie in [0, 1]. Stateless."""
    STATELESS = True

    def __init__(self, universe, lam=1.0, exposure=True, params=None):
        super().__init__(universe, params)
        self.lam = float(lam)
        self.exposure = bool(exposure)

    def explain(self, raw_allocs, current_date, portfolio_value=None):
        """(output, info) with info: scores, tilts, port_vol (None when not
        computed), vol_scale, vol_binds, breadth_ratio, breadth_multiplier,
        equity_before_exposure, equity_after_exposure (percent)."""
        u = self.universe
        asof = _asof(u, current_date)
        lam = self.lam
        adjusted = {a: float(raw_allocs.get(a, 0.0)) for a in u.anon_universe}

        scores = {}
        for asset in u.anon_universe:
            closes = u.data_cache[asset].loc[:asof]["Close"]
            score = _score(closes)
            scores[asset] = score
            if adjusted[asset] > 0:
                adjusted[asset] *= (1.0 + lam * score)

        ranked = sorted(u.anon_universe, key=lambda a: scores.get(a, 0.0), reverse=True)
        n = len(ranked)
        slope = TILT_SPREAD * lam
        tilts = {}
        for i, asset in enumerate(ranked):
            rank_pct = i / max(n - 1, 1)
            tilt = 1.0 + slope * (0.5 - rank_pct)
            tilts[asset] = tilt
            adjusted[asset] = max(0.0, adjusted[asset] * tilt)

        info = {"scores": scores, "tilts": tilts, "port_vol": None, "vol_scale": 1.0, "vol_binds": False,
                "breadth_ratio": None, "breadth_multiplier": 1.0,
                "equity_before_exposure": float(sum(adjusted.values()))}
        if self.exposure:
            vec = np.array([adjusted[a] for a in u.anon_universe], dtype=float)
            if vec.sum() > 0:
                returns = {a: u.data_cache[a].loc[:asof]["Close"].pct_change().dropna() for a in u.anon_universe}
                ret_df = pd.DataFrame(returns).tail(126).fillna(0.0)
                vol = self._portfolio_vol(vec / 100.0, ret_df)
                info["port_vol"] = vol
                if vol > self.params["max_vol"]:
                    scale = self.params["target_vol"] / vol
                    vec = vec * scale
                    info.update(vol_scale=scale, vol_binds=True)
                adjusted = {a: float(vec[i]) for i, a in enumerate(u.anon_universe)}

            above_200 = 0
            for asset in u.anon_universe:
                closes = u.data_cache[asset].loc[:asof]["Close"]
                cp = float(closes.iloc[-1])
                sma200 = float(closes.tail(200).mean()) if len(closes) >= 200 else cp
                above_200 += int(cp >= sma200)
            ratio = above_200 / len(u.anon_universe)
            multiplier = (
                1.15 if ratio >= 0.70 else
                1.07 if ratio >= 0.55 else
                1.00 if ratio >= 0.40 else
                0.60 if ratio >= 0.20 else
                self.params["breadth_min_multiplier"]
            )
            adjusted = {a: v * multiplier for a, v in adjusted.items()}
            info.update(breadth_ratio=ratio, breadth_multiplier=multiplier)
        info["equity_after_exposure"] = float(sum(adjusted.values()))

        cash = max(0.0, 100.0 - sum(adjusted.values()))
        combined = {**adjusted, "CASH": cash}
        clean = {k: max(0.0, v) for k, v in combined.items()}
        total = sum(clean.values())
        if total <= 0:
            return {a: 0.0 for a in u.anon_universe} | {"CASH": 100.0}, info
        return {k: round(v / total * 100.0, 6) for k, v in clean.items()}, info

    def apply(self, raw_allocs, current_date, portfolio_value=None):
        return self.explain(raw_allocs, current_date, portfolio_value)[0]


def _react_portfolio_vol(weights, returns_df):
    if len(returns_df) < 10 or weights.sum() <= 0:
        return 0.15
    cov = returns_df.cov().values * 252.0
    cov = 0.75 * cov + 0.25 * np.diag(np.diag(cov))
    return float(np.sqrt(max(float(weights.T @ cov @ weights), 1e-8)))


def react_apply(universe, alloc_pct, date, normalize_input=True):
    """Numeric copy of ReAct/yesharnessgpt.py: normalize_allocations(
    apply_institutional_harness(raw, date)), i.e. the target_allocations a
    HARNESS cell records (labels instead of tickers). The script always feeds
    the harness a normalize_allocations() output (parsed proposal or the
    100/N fallback), so alloc_pct is normalised first; pass
    normalize_input=False if it already is. date is the last close read
    (the script has no information lag). Differences from ConvictionHarness:
    vol scale 0.22 / max(vol, 0.01) with fixed 0.25 / 0.22, breadth floor 0.30,
    and the script's own normalisation (applied twice)."""
    assets = list(universe.anon_universe)
    cache = universe.data_cache
    raw = react_normalize(alloc_pct, assets) if normalize_input else alloc_pct

    scores = {}
    adjusted = {a: float(raw.get(a, 0.0)) for a in assets}
    for asset in assets:
        closes = cache[asset].loc[:date]["Close"]
        score = _score(closes)
        scores[asset] = score
        if adjusted[asset] > 0:
            adjusted[asset] *= (1.0 + score)

    ranked = sorted(assets, key=lambda a: scores.get(a, 0.0), reverse=True)
    n = len(ranked)
    for i, asset in enumerate(ranked):
        rank_pct = i / max(n - 1, 1)
        tilt = 1.0 + 0.28 * (0.5 - rank_pct)
        adjusted[asset] = max(0.0, adjusted[asset] * tilt)

    vec = np.array([adjusted[a] for a in assets], dtype=float)
    if vec.sum() > 0:
        ret_df = pd.DataFrame({a: cache[a].loc[:date]["Close"].pct_change().dropna() for a in assets}
                              ).tail(126).fillna(0.0)
        vol = _react_portfolio_vol(vec / 100.0, ret_df)
        if vol > 0.25:
            vec *= 0.22 / max(vol, 0.01)
        adjusted = {a: float(vec[i]) for i, a in enumerate(assets)}

    above_200 = 0
    for asset in assets:
        closes = cache[asset].loc[:date]["Close"]
        cp = float(closes.iloc[-1])
        sma200 = float(closes.tail(200).mean()) if len(closes) >= 200 else cp
        above_200 += int(cp >= sma200)
    ratio = above_200 / max(len(assets), 1)
    if ratio >= 0.70:
        multiplier = 1.15
    elif ratio >= 0.55:
        multiplier = 1.07
    elif ratio >= 0.40:
        multiplier = 1.00
    elif ratio >= 0.20:
        multiplier = 0.60
    else:
        multiplier = 0.30
    adjusted = {a: v * multiplier for a, v in adjusted.items()}
    cash = max(0.0, 100.0 - sum(adjusted.values()))
    out = react_normalize(adjusted | {"CASH": cash}, assets)  # apply_institutional_harness's return
    return react_normalize(out, assets)                        # run_backtest normalises the decision again


# ---------------------------------------------------------------------------
# Inverse map
# ---------------------------------------------------------------------------

def pre_overlay_from_executed(universe, executed_pct, date, asof=None):
    """Proposal shape behind executed HARNESS weights x: p_a proportional to
    x_a / f_a, f_a = (1 + score_a) * tilt_a (overlay_factors at lam=1); the
    vol-target and breadth steps are common scalars, so they cancel. The
    result is scaled so its assets sum to the executed equity share
    (sum_a x_a), with CASH = 100 - that share: the proposal's own cash level
    cannot be recovered. Assets at 0 stay at 0."""
    f = overlay_factors(universe, date, 1.0, asof)
    assets = universe.anon_universe
    x = {a: float(executed_pct.get(a, 0.0)) for a in assets}
    equity = sum(x.values())
    p = {a: (x[a] / f[a] if x[a] > 0 else 0.0) for a in assets}
    total = sum(p.values())
    if total <= 0:
        return {a: 0.0 for a in assets} | {"CASH": 100.0}
    out = {a: p[a] / total * equity for a in assets}
    out["CASH"] = max(0.0, 100.0 - equity)
    return out


# ---------------------------------------------------------------------------
# The real ReAct functions (tests and cross-checks)
# ---------------------------------------------------------------------------

_SCRIPT_MODULES = {}


def import_react_script(script, fresh=False):
    """Import ReAct/<script> as a private module (not as __main__, so its CLI
    does not run). Its import-time side effects are an OpenAI client object
    (no network call), sys.path (restored here), YFINANCE_CACHE_DIR (restored
    here) and yfinance's tz cache location, which ace_harness.market already
    sets to the same value.

    fresh=False returns the shared cached module (react_apply_real uses it).
    fresh=True returns a new private copy that is NOT cached and does not
    replace the cached one, so a caller may patch it (the fixture gives it a
    fake client and a filled data cache) without affecting later imports."""
    import ace_harness.market  # noqa: F401  same yfinance settings first
    name = "_research_react_" + os.path.splitext(os.path.basename(script))[0]
    if not fresh and name in _SCRIPT_MODULES:
        return _SCRIPT_MODULES[name]
    path = os.path.join(REPO_ROOT, "ReAct", os.path.basename(script))
    saved_path, saved_env = list(sys.path), os.environ.get("YFINANCE_CACHE_DIR")
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = saved_path
        if saved_env is None:
            os.environ.pop("YFINANCE_CACHE_DIR", None)
        else:
            os.environ["YFINANCE_CACHE_DIR"] = saved_env
    if not fresh:
        _SCRIPT_MODULES[name] = mod
    return mod


def react_apply_real(universe, alloc_pct, date):
    """The real yesharnessgpt functions on this universe:
    normalize_allocations(apply_institutional_harness(normalize_allocations(alloc), date)).
    The module globals it reads are set for the call and restored after."""
    mod = import_react_script("yesharnessgpt.py")
    saved = (mod.ANONYMOUS_UNIVERSE, mod.GLOBAL_DATA_CACHE)
    mod.ANONYMOUS_UNIVERSE = list(universe.anon_universe)
    mod.GLOBAL_DATA_CACHE = universe.data_cache
    try:
        return mod.normalize_allocations(mod.apply_institutional_harness(mod.normalize_allocations(alloc_pct),
                                                                         date))
    finally:
        mod.ANONYMOUS_UNIVERSE, mod.GLOBAL_DATA_CACHE = saved
