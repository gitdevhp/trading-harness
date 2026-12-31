"""Optional risk-management layers — post-processing filters that sit on
top of whatever a decision_fn produces. Deliberately NOT one of the
self-improvement structures; independent axis, can sit on top of any of
them (or none). Create one fresh instance per backtest run: both classes
are stateful (trailing peaks) and that state must not leak between runs.

Two interchangeable implementations, same interface
(get_params/get_param_bounds/update_params/save_params/apply):

  GPTInstitutionalRiskHarness — conviction overlay -> vol targeting ->
      breadth overlay -> conditional stops -> portfolio drawdown guard.
      Matches your yesharnessgpt.py script.
  SimpleTrailingRiskHarness — per-asset trailing-peak stop-loss, SMA
      de-risking, negative-momentum de-risking. Matches your
      yesharness.py script — deliberately simpler, fewer knobs.

Each class exposes its tunable constants as a `params` dict rather than
hardcoding them, with a class-level PARAM_BOUNDS — so Experience Memory
can tune them over a run (see agents.RiskTuner + harnesses.make_inter_task
/ make_dual_timescale) without ever being able to exceed a safe range.
"""
import json
import numpy as np
import pandas as pd


def _asof(universe, current_date):
    """Last date the harness may read for a decision on current_date: the
    universe's info date (see MarketUniverse.info_lag), or current_date itself
    for universe-like objects without one. Identical to current_date at lag 0."""
    info_date = getattr(universe, "info_date", None)
    return info_date(current_date) if callable(info_date) else current_date


class GPTInstitutionalRiskHarness:
    DEFAULT_PARAMS = {
        "target_vol": 0.18,              # vol-targeting scales exposure down toward this when max_vol is breached
        "max_vol": 0.215,                # portfolio vol above which scaling kicks in
        "stop_vol_multiplier": 1.8,      # per-asset trailing stop = clip(multiplier * 20d vol, 0.10, 0.25)
        "breadth_min_multiplier": 0.25,  # exposure floor when <20% of the universe is above its 200d SMA
    }
    PARAM_BOUNDS = {
        "target_vol": (0.08, 0.30),
        "max_vol": (0.12, 0.35),
        "stop_vol_multiplier": (1.0, 3.0),
        "breadth_min_multiplier": (0.10, 0.50),
    }

    def __init__(self, universe, params: dict = None):
        self.universe = universe
        self.params = dict(self.DEFAULT_PARAMS)
        if params:
            self.params.update({k: v for k, v in params.items() if k in self.DEFAULT_PARAMS})
        self.asset_peaks = {}
        self.portfolio_peak_value = 0.0

    def get_params(self) -> dict:
        return dict(self.params)

    def get_param_bounds(self) -> dict:
        return dict(self.PARAM_BOUNDS)

    def update_params(self, deltas: dict):
        """Apply small deltas proposed by RiskTuner, hard-clamped to
        PARAM_BOUNDS regardless of what was proposed. Unknown keys or
        non-numeric deltas are silently skipped."""
        for key, delta in (deltas or {}).items():
            if key not in self.params:
                continue
            try:
                delta = float(delta)
            except (TypeError, ValueError):
                continue
            lo, hi = self.PARAM_BOUNDS[key]
            self.params[key] = float(np.clip(self.params[key] + delta, lo, hi))

    def save_params(self, path: str):
        with open(path, "w") as f:
            json.dump(self.params, f, indent=2)

    def _portfolio_vol(self, weights, returns_df):
        if len(returns_df) < 10 or weights.sum() == 0:
            return 0.15
        cov = returns_df.cov().values * 252.0
        cov = 0.75 * cov + 0.25 * np.diag(np.diag(cov))
        var = float(weights.T @ cov @ weights)
        return np.sqrt(max(var, 1e-8))

    def _conviction_overlay(self, raw_weights, current_date):
        u = self.universe
        asof = _asof(u, current_date)
        adjusted = {}
        for asset in u.anon_universe:
            w = raw_weights.get(asset, 0.0)
            if w == 0:
                adjusted[asset] = 0.0
                continue
            closes = u.data_cache[asset].loc[:asof]["Close"]
            cp = float(closes.iloc[-1])
            mom20 = (cp - float(closes.iloc[-20])) / float(closes.iloc[-20]) if len(closes) >= 20 else 0.0
            mom60 = (cp - float(closes.iloc[-60])) / float(closes.iloc[-60]) if len(closes) >= 60 else 0.0
            mom120 = (cp - float(closes.iloc[-120])) / float(closes.iloc[-120]) if len(closes) >= 120 else 0.0
            composite_mom = 0.5 * mom20 + 0.3 * mom60 + 0.2 * mom120
            sma50 = float(closes.tail(50).mean()) if len(closes) >= 50 else cp
            sma200 = float(closes.tail(200).mean()) if len(closes) >= 200 else cp
            trend_signal = (cp / sma50 - 1.0) + (sma50 / sma200 - 1.0)
            score = np.clip(0.6 * composite_mom + 0.4 * trend_signal, -0.5, 0.5)
            adjusted[asset] = w * (1.0 + score)
        return adjusted

    def _apply_risk_target(self, weights_dict, current_date):
        u = self.universe
        w_vec = np.array([weights_dict.get(a, 0.0) for a in u.anon_universe])
        if w_vec.sum() <= 0:
            return weights_dict
        asof = _asof(u, current_date)
        ret_dict = {a: u.data_cache[a].loc[:asof]["Close"].pct_change().dropna() for a in u.anon_universe}
        ret_df = pd.DataFrame(ret_dict).tail(126).fillna(0.0)
        port_vol = self._portfolio_vol(w_vec / 100.0, ret_df)
        if port_vol > self.params["max_vol"]:
            scale = self.params["target_vol"] / port_vol
            w_vec = w_vec * scale
        return {a: float(w_vec[i]) for i, a in enumerate(u.anon_universe)}

    def _apply_breadth_overlay(self, weights_dict, current_date):
        u = self.universe
        asof = _asof(u, current_date)
        above_200 = 0
        for asset in u.anon_universe:
            closes = u.data_cache[asset].loc[:asof]["Close"]
            cp = float(closes.iloc[-1])
            sma200 = float(closes.tail(200).mean()) if len(closes) >= 200 else cp
            if cp >= sma200:
                above_200 += 1
        ratio = above_200 / len(u.anon_universe)
        multiplier = (
            1.0 if ratio >= 0.6 else
            0.80 if ratio >= 0.4 else
            0.50 if ratio >= 0.2 else
            self.params["breadth_min_multiplier"]
        )
        return {a: w * multiplier for a, w in weights_dict.items()}

    def _apply_conditional_stops(self, weights_dict, current_date):
        u = self.universe
        asof = _asof(u, current_date)
        out = {}
        for asset in u.anon_universe:
            w = weights_dict.get(asset, 0.0)
            closes = u.data_cache[asset].loc[:asof]["Close"]
            cp = float(closes.iloc[-1])
            self.asset_peaks[asset] = max(self.asset_peaks.get(asset, cp), cp)
            peak = self.asset_peaks[asset]
            drawdown = (peak - cp) / peak if peak > 0 else 0.0
            vol20 = float(closes.tail(20).pct_change().std() * np.sqrt(252)) if len(closes) >= 20 else 0.15
            dynamic_stop = np.clip(self.params["stop_vol_multiplier"] * vol20, 0.10, 0.25)
            sma50 = float(closes.tail(50).mean()) if len(closes) >= 50 else cp
            sma200 = float(closes.tail(200).mean()) if len(closes) >= 200 else cp
            tech_breakdown = cp < sma50 and sma50 < sma200
            if drawdown >= dynamic_stop or tech_breakdown:
                w = 0.0
            elif drawdown >= (0.6 * dynamic_stop):
                w *= 0.5
            out[asset] = w
        return out

    def _apply_portfolio_drawdown_guard(self, weights_dict, current_portfolio_value):
        self.portfolio_peak_value = max(self.portfolio_peak_value, current_portfolio_value)
        if self.portfolio_peak_value <= 0:
            return weights_dict
        dd = (self.portfolio_peak_value - current_portfolio_value) / self.portfolio_peak_value
        if dd >= 0.30:
            scale = 0.65
        elif dd >= 0.20:
            scale = 0.80
        elif dd >= 0.10:
            scale = 0.90
        else:
            scale = 1.0
        return {a: w * scale for a, w in weights_dict.items()}

    def apply(self, raw_allocs: dict, current_date: str, portfolio_value: float = None) -> dict:
        w = self._conviction_overlay(raw_allocs, current_date)
        w = self._apply_risk_target(w, current_date)
        w = self._apply_breadth_overlay(w, current_date)
        w = self._apply_conditional_stops(w, current_date)
        w = self._apply_portfolio_drawdown_guard(w, portfolio_value or 0.0)

        total_equity = sum(w.values())
        cash = max(0.0, 100.0 - total_equity)
        if total_equity > 100.0:
            w = {a: (v / total_equity) * 100.0 for a, v in w.items()}
            cash = 0.0
        w["CASH"] = round(cash, 2)

        tot = sum(w.values())
        return {k: round(v / tot * 100.0, 2) for k, v in w.items()} if tot > 0 else w


class SimpleTrailingRiskHarness:
    """Matches apply_risk_harness() from your yesharness.py script:
    per-asset trailing-peak drawdown stop (full exit), price-below-200d-
    SMA de-risking (halve), negative-120d-momentum de-risking (cut 25%).
    Deliberately simpler than GPTInstitutionalRiskHarness — three rules,
    three tunable knobs, no vol-targeting or breadth overlay.
    """
    DEFAULT_PARAMS = {
        "stop_drawdown": 0.15,   # full exit once an asset is down this much from its trailing peak
        "sma_cut": 0.50,         # exposure multiplier when price < 200d SMA
        "momentum_cut": 0.25,    # fraction cut when 120d momentum is negative (e.g. 0.25 -> keep 75%)
    }
    PARAM_BOUNDS = {
        "stop_drawdown": (0.05, 0.35),
        "sma_cut": (0.20, 0.80),
        "momentum_cut": (0.05, 0.50),
    }

    def __init__(self, universe, params: dict = None):
        self.universe = universe
        self.params = dict(self.DEFAULT_PARAMS)
        if params:
            self.params.update({k: v for k, v in params.items() if k in self.DEFAULT_PARAMS})
        self.position_peaks = {a: 0.0 for a in universe.anon_universe}

    def get_params(self) -> dict:
        return dict(self.params)

    def get_param_bounds(self) -> dict:
        return dict(self.PARAM_BOUNDS)

    def update_params(self, deltas: dict):
        for key, delta in (deltas or {}).items():
            if key not in self.params:
                continue
            try:
                delta = float(delta)
            except (TypeError, ValueError):
                continue
            lo, hi = self.PARAM_BOUNDS[key]
            self.params[key] = float(np.clip(self.params[key] + delta, lo, hi))

    def save_params(self, path: str):
        with open(path, "w") as f:
            json.dump(self.params, f, indent=2)

    def apply(self, raw_allocs: dict, current_date: str, portfolio_value: float = None) -> dict:
        u = self.universe
        asof = _asof(u, current_date)
        harnessed = dict(raw_allocs)
        cash_reallocated = 0.0

        for asset in u.anon_universe:
            if asset not in harnessed:
                continue
            closes = u.data_cache[asset].loc[:asof]["Close"]
            cp = float(closes.iloc[-1])
            self.position_peaks[asset] = max(self.position_peaks.get(asset, cp), cp)
            sma200 = float(closes.tail(200).mean()) if len(closes) >= 200 else cp
            mom120 = ((cp - float(closes.iloc[-120])) / float(closes.iloc[-120]) * 100.0) if len(closes) >= 120 else 0.0
            peak = self.position_peaks[asset]
            drawdown = (peak - cp) / peak if peak > 0 else 0.0

            w = harnessed[asset]
            if drawdown >= self.params["stop_drawdown"]:
                cash_reallocated += w
                w = 0.0
            elif cp < sma200:
                cash_reallocated += w * self.params["sma_cut"]
                w *= self.params["sma_cut"]
            elif mom120 < 0:
                cash_reallocated += w * self.params["momentum_cut"]
                w *= (1.0 - self.params["momentum_cut"])

            harnessed[asset] = round(w, 2)

        harnessed["CASH"] = round(harnessed.get("CASH", 0.0) + cash_reallocated, 2)
        total = sum(harnessed.values())
        return {k: round(v / total * 100.0, 2) for k, v in harnessed.items()} if total > 0 else harnessed


class SimpleMomentumHarness:
    """Matches apply_simple_harness() from your "fair portbench" script:
    just two rules — price < 200d SMA cuts exposure (elif) negative
    120d momentum cuts further. No trailing-peak stop-loss at all — the
    simplest of the three risk harnesses in this package.
    """
    DEFAULT_PARAMS = {
        "sma_cut": 0.50,       # exposure multiplier when price < 200d SMA
        "momentum_cut": 0.25,  # fraction cut when 120d momentum is negative
    }
    PARAM_BOUNDS = {
        "sma_cut": (0.20, 0.80),
        "momentum_cut": (0.05, 0.50),
    }

    def __init__(self, universe, params: dict = None):
        self.universe = universe
        self.params = dict(self.DEFAULT_PARAMS)
        if params:
            self.params.update({k: v for k, v in params.items() if k in self.DEFAULT_PARAMS})

    def get_params(self) -> dict:
        return dict(self.params)

    def get_param_bounds(self) -> dict:
        return dict(self.PARAM_BOUNDS)

    def update_params(self, deltas: dict):
        for key, delta in (deltas or {}).items():
            if key not in self.params:
                continue
            try:
                delta = float(delta)
            except (TypeError, ValueError):
                continue
            lo, hi = self.PARAM_BOUNDS[key]
            self.params[key] = float(np.clip(self.params[key] + delta, lo, hi))

    def save_params(self, path: str):
        with open(path, "w") as f:
            json.dump(self.params, f, indent=2)

    def apply(self, raw_allocs: dict, current_date: str, portfolio_value: float = None) -> dict:
        u = self.universe
        out = {a: float(raw_allocs.get(a, 0.0)) for a in u.anon_universe}
        cash = float(raw_allocs.get("CASH", 0.0))
        asof = _asof(u, current_date)

        for asset in u.anon_universe:
            closes = u.data_cache[asset].loc[:asof]["Close"]
            cp = float(closes.iloc[-1])
            sma200 = float(closes.tail(200).mean()) if len(closes) >= 200 else cp
            mom120 = (cp / float(closes.iloc[-120]) - 1.0) if len(closes) >= 120 else 0.0

            if cp < sma200:
                cash += out[asset] * self.params["sma_cut"]
                out[asset] *= self.params["sma_cut"]
            elif mom120 < 0:
                cash += out[asset] * self.params["momentum_cut"]
                out[asset] *= (1.0 - self.params["momentum_cut"])

        out["CASH"] = cash
        total = sum(out.values())
        return {k: round(v / total * 100.0, 2) for k, v in out.items()} if total > 0 else out


class ConvictionHarness:
    """Exact port of apply_institutional_harness() from yesharnessgpt.py:
    conviction overlay (momentum/trend score + cross-sectional rank tilt)
    -> portfolio vol-targeting -> market-breadth multiplier -> cash fill.
    No per-asset trailing stop and no portfolio drawdown guard (those live
    in GPTInstitutionalRiskHarness, not here).

    Differences from GPTInstitutionalRiskHarness:
      - momentum weights 0.20/0.30/0.50 (long-term biased) vs 0.50/0.30/0.20
      - asymmetric score clip (-0.55, +0.80) vs symmetric (-0.5, +0.5)
      - cross-sectional rank tilt (28% spread, top→bottom) — not in GPT harness
      - higher vol ceiling (0.25 / scale-to-0.22) vs (0.215 / scale-to-0.18)
      - more bullish breadth multipliers (1.15, 1.07, 1.00, 0.60, 0.30 at
        70%/55%/40%/20%) vs (1.0, 0.80, 0.50, 0.25 at 60%/40%/20%)
    """
    # apply() never mutates self, so it can be re-run on counterfactual
    # proposals (e.g. each debate round) without changing the backtest.
    STATELESS = True
    DEFAULT_PARAMS = {
        "target_vol": 0.22,              # vol-targeting scales exposure down toward this when max_vol is breached
        "max_vol": 0.25,                 # portfolio vol above which scaling kicks in
        "breadth_min_multiplier": 0.30,  # exposure floor when <20% of the universe is above its 200d SMA
    }
    PARAM_BOUNDS = {
        "target_vol": (0.08, 0.30),
        "max_vol": (0.12, 0.35),
        "breadth_min_multiplier": (0.10, 0.50),
    }

    def __init__(self, universe, params: dict = None):
        self.universe = universe
        self.params = dict(self.DEFAULT_PARAMS)
        if params:
            self.params.update({k: v for k, v in params.items() if k in self.DEFAULT_PARAMS})

    def get_params(self) -> dict:
        return dict(self.params)

    def get_param_bounds(self) -> dict:
        return dict(self.PARAM_BOUNDS)

    def update_params(self, deltas: dict):
        for key, delta in (deltas or {}).items():
            if key not in self.params:
                continue
            try:
                delta = float(delta)
            except (TypeError, ValueError):
                continue
            lo, hi = self.PARAM_BOUNDS[key]
            self.params[key] = float(np.clip(self.params[key] + delta, lo, hi))

    def save_params(self, path: str):
        with open(path, "w") as f:
            json.dump(self.params, f, indent=2)

    def _portfolio_vol(self, weights, returns_df):
        if len(returns_df) < 10 or weights.sum() <= 0:
            return 0.15
        cov = returns_df.cov().values * 252.0
        cov = 0.75 * cov + 0.25 * np.diag(np.diag(cov))
        return float(np.sqrt(max(float(weights.T @ cov @ weights), 1e-8)))

    def apply(self, raw_allocs: dict, current_date: str, portfolio_value: float = None) -> dict:
        u = self.universe
        asof = _asof(u, current_date)
        adjusted = {a: float(raw_allocs.get(a, 0.0)) for a in u.anon_universe}

        # Step 1: Per-asset conviction scoring (long-term momentum biased).
        # Scores computed for ALL assets so the rank tilt below uses a complete
        # ordering — zero-weight assets stay at zero after the tilt regardless.
        scores = {}
        for asset in u.anon_universe:
            closes = u.data_cache[asset].loc[:asof]["Close"]
            cp = float(closes.iloc[-1])
            m20  = cp / float(closes.iloc[-20])  - 1.0 if len(closes) >= 21  else 0.0
            m60  = cp / float(closes.iloc[-60])  - 1.0 if len(closes) >= 61  else 0.0
            m120 = cp / float(closes.iloc[-120]) - 1.0 if len(closes) >= 121 else 0.0
            composite = 0.20 * m20 + 0.30 * m60 + 0.50 * m120
            sma50  = float(closes.tail(50).mean())  if len(closes) >= 50  else cp
            sma200 = float(closes.tail(200).mean()) if len(closes) >= 200 else cp
            trend = (cp / max(sma50, 1e-9) - 1.0) + (sma50 / max(sma200, 1e-9) - 1.0)
            score = float(np.clip(0.6 * composite + 0.4 * trend, -0.55, 0.80))
            scores[asset] = score
            if adjusted[asset] > 0:
                adjusted[asset] *= (1.0 + score)

        # Step 2: Cross-sectional rank tilt — redistribute weight from
        # low-momentum to high-momentum assets using a linear rank gradient.
        ranked = sorted(u.anon_universe, key=lambda a: scores.get(a, 0.0), reverse=True)
        n = len(ranked)
        for i, asset in enumerate(ranked):
            rank_pct = i / max(n - 1, 1)          # 0.0 = best, 1.0 = worst
            tilt = 1.0 + 0.28 * (0.5 - rank_pct)  # 1.14 for top, 0.86 for bottom
            adjusted[asset] = max(0.0, adjusted[asset] * tilt)

        # Step 3: Portfolio vol targeting.
        vec = np.array([adjusted[a] for a in u.anon_universe], dtype=float)
        if vec.sum() > 0:
            returns = {a: u.data_cache[a].loc[:asof]["Close"].pct_change().dropna() for a in u.anon_universe}
            ret_df = pd.DataFrame(returns).tail(126).fillna(0.0)
            vol = self._portfolio_vol(vec / 100.0, ret_df)
            if vol > self.params["max_vol"]:
                vec = vec * (self.params["target_vol"] / vol)
            adjusted = {a: float(vec[i]) for i, a in enumerate(u.anon_universe)}

        # Step 4: Breadth regime overlay — bidirectional.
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

        cash = max(0.0, 100.0 - sum(adjusted.values()))
        combined = {**adjusted, "CASH": cash}
        clean = {k: max(0.0, v) for k, v in combined.items()}
        total = sum(clean.values())
        if total <= 0:
            return {a: 0.0 for a in u.anon_universe} | {"CASH": 100.0}
        return {k: round(v / total * 100.0, 6) for k, v in clean.items()}

    def explain(self, raw_allocs: dict, current_date: str) -> dict:
        """Read-only decomposition of apply() for display. Never mutates self.
        executed is apply()'s own output (the authority); the rest re-derives steps 1-4.

        Used only by the calibrated critic (critic_cal.py); apply() is not
        changed and no existing path calls this. Every value is Python-native
        (bool/int/float/str/dict/None), so json.dumps(default=float) can never
        turn a numpy bool into 1.0.
          scores / multiplier: every asset's step-1 score and (1 + score) x tilt
          overlay_total_pct:   sum of the asset weights after steps 1-2
          est_vol:             step-3 annualised volatility estimate (fraction);
                               None when the step-2 total is 0 (step 3 skipped)
          vol_binds/vol_scale: whether step 3 scaled, and by how much (1.0 if not)
          breadth_*:           step 4's count, ratio and multiplier
          pre_cash_total_pct:  sum of the asset weights after step 4
          capped_at_100:       step 5 scaled the asset weights down to 100%"""
        executed = self.apply(raw_allocs, current_date)
        u = self.universe
        asof = _asof(u, current_date)
        assets = list(u.anon_universe)
        weights = {a: float(raw_allocs.get(a, 0.0)) for a in assets}

        # Step 1 (same arithmetic as apply()).
        scores = {}
        for asset in assets:
            closes = u.data_cache[asset].loc[:asof]["Close"]
            cp = float(closes.iloc[-1])
            m20  = cp / float(closes.iloc[-20])  - 1.0 if len(closes) >= 21  else 0.0
            m60  = cp / float(closes.iloc[-60])  - 1.0 if len(closes) >= 61  else 0.0
            m120 = cp / float(closes.iloc[-120]) - 1.0 if len(closes) >= 121 else 0.0
            composite = 0.20 * m20 + 0.30 * m60 + 0.50 * m120
            sma50  = float(closes.tail(50).mean())  if len(closes) >= 50  else cp
            sma200 = float(closes.tail(200).mean()) if len(closes) >= 200 else cp
            trend = (cp / max(sma50, 1e-9) - 1.0) + (sma50 / max(sma200, 1e-9) - 1.0)
            scores[asset] = float(np.clip(0.6 * composite + 0.4 * trend, -0.55, 0.80))

        # Step 2: rank tilt; the per-asset weights are computed in apply()'s order.
        ranked = sorted(assets, key=lambda a: scores.get(a, 0.0), reverse=True)
        n = len(ranked)
        tilt = {asset: 1.0 + 0.28 * (0.5 - i / max(n - 1, 1)) for i, asset in enumerate(ranked)}
        step2 = {}
        for asset in assets:
            w = weights[asset]
            if w > 0:
                w *= (1.0 + scores[asset])
            step2[asset] = max(0.0, w * tilt[asset])
        multiplier = {a: float((1.0 + scores[a]) * tilt[a]) for a in assets}

        # Step 3: vol targeting.
        vec = np.array([step2[a] for a in assets], dtype=float)
        overlay_total = float(vec.sum())
        est_vol, vol_binds, vol_scale = None, False, 1.0
        if vec.sum() > 0:
            returns = {a: u.data_cache[a].loc[:asof]["Close"].pct_change().dropna() for a in assets}
            ret_df = pd.DataFrame(returns).tail(126).fillna(0.0)
            est_vol = float(self._portfolio_vol(vec / 100.0, ret_df))
            vol_binds = bool(est_vol > self.params["max_vol"])
            if vol_binds:
                vol_scale = float(self.params["target_vol"] / est_vol)
                vec = vec * (self.params["target_vol"] / est_vol)
        step3 = {a: float(vec[i]) for i, a in enumerate(assets)}

        # Step 4: breadth.
        above_200 = 0
        for asset in assets:
            closes = u.data_cache[asset].loc[:asof]["Close"]
            cp = float(closes.iloc[-1])
            sma200 = float(closes.tail(200).mean()) if len(closes) >= 200 else cp
            above_200 += int(cp >= sma200)
        ratio = above_200 / len(assets)
        breadth_multiplier = (
            1.15 if ratio >= 0.70 else
            1.07 if ratio >= 0.55 else
            1.00 if ratio >= 0.40 else
            0.60 if ratio >= 0.20 else
            self.params["breadth_min_multiplier"]
        )
        pre_cash_total = sum(v * breadth_multiplier for v in step3.values())

        return {
            "executed": executed,
            "scores": scores,
            "multiplier": multiplier,
            "overlay_total_pct": overlay_total,
            "est_vol": est_vol,
            "vol_binds": vol_binds,
            "vol_scale": vol_scale,
            "breadth_above": int(above_200),
            "breadth_n": int(len(assets)),
            "breadth_ratio": float(ratio),
            "breadth_multiplier": float(breadth_multiplier),
            "pre_cash_total_pct": float(pre_cash_total),
            "capped_at_100": bool(pre_cash_total > 100.0),
        }
