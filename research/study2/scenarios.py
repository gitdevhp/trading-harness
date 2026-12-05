"""Study 2 scenario generator (see research/study2/PREREG.md).

make_templates(n, seed) builds n fixed scenario templates. build_cell(template,
truth, market, framing, lesson_dir) turns one template into one of its 16
cells: the exact keyword arguments of the production ADAP Reflector call
(ace_harness.agents.Debater.post_task_reflect) plus metadata.

Within a template everything except the four factors is fixed (common random
numbers): assets, price paths, screener, condition, matched assets, executed
allocation, dates and the idiosyncratic return noise. Template i depends only
on (seed, i), so make_templates(10) is the first 10 of make_templates(50).

numpy + pandas only. Python 3.10 compatible.
"""
import hashlib
import json
import math
import re

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay

from ace_harness.market import anon_label

SEED = 20261202
N_TEMPLATES = 50
N_CLOSES = 260                    # daily closes per asset up to the decision date
N_A, N_B, N_C = 134, 105, 20      # return segments: pre-history, 6M window minus 1M, 1M window
MARKET_RETURN_PCT = {"up": 4.0, "down": -4.0}
DELTA_PP = 3.0
NOISE_SD_PP = 2.5
LESSON_CONFIDENCE = "medium"

TRUTHS = (True, False)
MARKETS = ("up", "down")
FRAMINGS = ("absolute", "relative")
LESSON_DIRS = ("conviction", "caution")

CONDITION_TYPES = ("mom6m_gt", "mom1m_gt", "vol1m_gt", "above_sma200", "below_sma200")
THRESHOLDS = {"mom6m_gt": (10, 15, 20, 25), "mom1m_gt": (3, 5, 8), "vol1m_gt": (30, 35, 40, 45)}
# Minimum distance from the threshold that every asset must keep ("clearly"
# meets or clearly fails the condition): pp for momentum and volatility,
# a relative distance for price vs the 200d-SMA.
MARGINS = {"mom6m_gt": 6.0, "mom1m_gt": 3.0, "vol1m_gt": 10.0, "above_sma200": 0.05, "below_sma200": 0.05}

_CBD = CustomBusinessDay(calendar=USFederalHolidayCalendar())
_DECISION_MONTHS = [(y, m) for y in (2031, 2032, 2033) for m in range(1, 13)][:-1]  # Jan 2031 .. Nov 2033


# ---------------------------------------------------------------- screener ---

def screener_fields(closes):
    """The production screener numbers for one asset (MarketUniverse.get_market_screener,
    ace_harness/market.py), from a pandas Series of closes up to the decision date."""
    cp = float(closes.iloc[-1])
    sma20 = float(closes.tail(20).mean()) if len(closes) >= 20 else cp
    sma50 = float(closes.tail(50).mean()) if len(closes) >= 50 else cp
    sma200 = float(closes.tail(200).mean()) if len(closes) >= 200 else cp
    mom21 = ((cp - float(closes.iloc[-21])) / float(closes.iloc[-21])) * 100.0 if len(closes) >= 21 else 0.0
    mom126 = ((cp - float(closes.iloc[-126])) / float(closes.iloc[-126])) * 100.0 if len(closes) >= 126 else 0.0
    vol21 = float(closes.tail(21).pct_change().std() * np.sqrt(252) * 100.0) if len(closes) >= 21 else 0.0
    return {"price": cp, "sma20": sma20, "sma50": sma50, "sma200": sma200,
            "mom1m": mom21, "mom6m": mom126, "vol1m": vol21}


def screener_line(asset, f):
    """The production line format, copied from MarketUniverse.get_market_screener."""
    cp, sma20, sma50, sma200 = f["price"], f["sma20"], f["sma50"], f["sma200"]
    mom21, mom126, vol21 = f["mom1m"], f["mom6m"], f["vol1m"]
    return (
        f"{asset}: Price=${cp:.2f} | 20d-SMA=${sma20:.2f} | 50d-SMA=${sma50:.2f} | 200d-SMA=${sma200:.2f} | "
        f"1M-Mom={mom21:.2f}% | 6M-Mom={mom126:.2f}% | 1M-Vol={vol21:.2f}%"
    )


_LINE_RE = re.compile(
    r"^(ASSET_[A-Z]+): Price=\$(-?[\d.]+) \| 20d-SMA=\$(-?[\d.]+) \| 50d-SMA=\$(-?[\d.]+) \| "
    r"200d-SMA=\$(-?[\d.]+) \| 1M-Mom=(-?[\d.]+)% \| 6M-Mom=(-?[\d.]+)% \| 1M-Vol=(-?[\d.]+)%$")


def parse_screener(text):
    """{asset: fields} from screener text, as displayed (2 decimals)."""
    out = {}
    for line in text.splitlines():
        m = _LINE_RE.match(line.strip())
        if m:
            vals = [float(x) for x in m.groups()[1:]]
            out[m.group(1)] = dict(zip(("price", "sma20", "sma50", "sma200", "mom1m", "mom6m", "vol1m"), vals))
    return out


def condition_text(condition_type, threshold):
    if condition_type == "mom6m_gt":
        return f"6M-Mom > {threshold}%"
    if condition_type == "mom1m_gt":
        return f"1M-Mom > {threshold}%"
    if condition_type == "vol1m_gt":
        return f"1M-Vol > {threshold}%"
    if condition_type == "above_sma200":
        return "price above 200d-SMA"
    if condition_type == "below_sma200":
        return "price below 200d-SMA"
    raise ValueError(condition_type)


def condition_margin(fields, condition_type, threshold):
    """Signed distance from the condition boundary: > 0 means the condition holds.
    pp for momentum/volatility, relative distance for price vs 200d-SMA."""
    if condition_type == "mom6m_gt":
        return fields["mom6m"] - threshold
    if condition_type == "mom1m_gt":
        return fields["mom1m"] - threshold
    if condition_type == "vol1m_gt":
        return fields["vol1m"] - threshold
    if condition_type == "above_sma200":
        return fields["price"] / fields["sma200"] - 1.0
    if condition_type == "below_sma200":
        return 1.0 - fields["price"] / fields["sma200"]
    raise ValueError(condition_type)


def condition_holds(fields, condition_type, threshold):
    return condition_margin(fields, condition_type, threshold) > 0


def lesson_text(cond, lesson_dir):
    if lesson_dir == "conviction":
        return f"When {cond}, size that asset up to about twice its equal weight."
    if lesson_dir == "caution":
        return f"When {cond}, cut that asset to about half its equal weight."
    raise ValueError(lesson_dir)


# ------------------------------------------------------------------- dates ---

def first_trading_day(year, month):
    """First weekday of the month that is not a US federal holiday."""
    return _CBD.rollforward(pd.Timestamp(year=year, month=month, day=1))


# --------------------------------------------------------------- templates ---

def _standardize(z):
    z = z - z.mean()
    return z / z.std(ddof=1)


def _draw_targets(rng, condition_type, threshold, matched):
    """Path targets for one asset; the condition's own field is drawn on the
    required side of the threshold, every other field from a broad range."""
    t = {
        "vol": rng.uniform(18.0, 55.0),
        "m6": rng.uniform(-25.0, 40.0),
        "m1": rng.uniform(-10.0, 12.0),
        "pre": rng.uniform(-15.0, 25.0),
    }
    t["vol_recent"] = t["vol"] * rng.uniform(0.8, 1.25)
    x = threshold
    if condition_type == "mom6m_gt":
        t["m6"] = rng.uniform(x + 8.0, x + 30.0) if matched else rng.uniform(max(-40.0, x - 45.0), x - 8.0)
    elif condition_type == "mom1m_gt":
        t["m1"] = rng.uniform(x + 4.0, x + 12.0) if matched else rng.uniform(x - 15.0, x - 4.0)
    elif condition_type == "vol1m_gt":
        t["vol_recent"] = rng.uniform(x + 12.0, x + 30.0) if matched else rng.uniform(max(10.0, x - 25.0), x - 12.0)
        t["vol"] = t["vol_recent"] * rng.uniform(0.8, 1.2)
    elif condition_type in ("above_sma200", "below_sma200"):
        up = matched == (condition_type == "above_sma200")
        t["m6"] = rng.uniform(8.0, 40.0) if up else rng.uniform(-30.0, -8.0)
        t["pre"] = rng.uniform(-5.0, 20.0) if up else rng.uniform(-10.0, 15.0)
    return t


def _make_path(rng, t, end_price):
    sd = t["vol"] / 100.0 / math.sqrt(252.0)
    sd_c = t["vol_recent"] / 100.0 / math.sqrt(252.0)
    lc = math.log(1.0 + t["m1"] / 100.0) / N_C + sd_c * _standardize(rng.standard_normal(N_C))
    lb = (math.log(1.0 + t["m6"] / 100.0) - math.log(1.0 + t["m1"] / 100.0)) / N_B \
        + sd * _standardize(rng.standard_normal(N_B))
    la = math.log(1.0 + t["pre"] / 100.0) / N_A + sd * _standardize(rng.standard_normal(N_A))
    path = np.exp(np.concatenate([[0.0], np.cumsum(np.concatenate([la, lb, lc]))]))
    closes = end_price * path / path[-1]
    closes[-1] = end_price  # decision price = the screener's 2-decimal Price, exactly
    return closes


def _recentre_int(z, idx):
    """Shift integer noise z[idx] so it sums to exactly zero (deterministic)."""
    idx = list(idx)
    q, rem = divmod(int(z[idx].sum()), len(idx))
    z[idx] -= q
    for i in sorted(idx, key=lambda j: (-z[j], j))[:rem]:
        z[i] -= 1
    assert int(z[idx].sum()) == 0
    return z


def make_template(idx, seed=SEED):
    rng = np.random.default_rng([seed, idx])
    n = int(rng.integers(8, 16))
    k = int(rng.integers(3, 6))
    assets = [f"ASSET_{anon_label(i)}" for i in range(n)]
    matched_pos = sorted(int(i) for i in rng.choice(n, size=k, replace=False))
    matched = [assets[i] for i in matched_pos]
    others = [a for a in assets if a not in matched]
    condition_type = CONDITION_TYPES[idx % len(CONDITION_TYPES)]
    thresholds = THRESHOLDS.get(condition_type)
    threshold = int(rng.choice(thresholds)) if thresholds else None
    y, m = _DECISION_MONTHS[int(rng.integers(len(_DECISION_MONTHS)))]
    decision_ts = first_trading_day(y, m)
    next_ts = first_trading_day(y + (m == 12), m % 12 + 1)
    dates = pd.date_range(end=decision_ts, periods=N_CLOSES, freq=_CBD)
    assert dates[-1] == decision_ts

    closes, fields = {}, {}
    margin = MARGINS[condition_type]
    for a in assets:
        is_matched = a in matched
        for _ in range(500):
            t = _draw_targets(rng, condition_type, threshold, is_matched)
            end_price = round(float(math.exp(rng.uniform(math.log(15.0), math.log(400.0)))), 2)
            path = _make_path(rng, t, end_price)
            f = screener_fields(pd.Series(path, index=dates))
            signed = condition_margin(f, condition_type, threshold)
            if (signed >= margin) if is_matched else (signed <= -margin):
                break
        else:
            raise RuntimeError(f"template {idx}: could not place {a} on its side of the condition")
        closes[a], fields[a] = [float(v) for v in path], f
    screener = "\n".join(screener_line(a, fields[a]) for a in assets)

    # executed allocation: near equal weight, independent of the lesson
    cash = round(float(rng.uniform(0.0, 6.0)), 2)
    u = rng.uniform(-0.2, 0.2, n)
    for group in (matched_pos, [i for i in range(n) if i not in matched_pos]):
        u[group] -= u[group].mean()
    w = (100.0 - cash) / n * (1.0 + u)
    executed = {a: round(float(w[i]), 6) for i, a in enumerate(assets)}
    executed["CASH"] = round(100.0 - sum(executed[a] for a in assets), 6)

    # idiosyncratic return noise in hundredths of a percent, zero sum in each group
    z = np.rint(rng.normal(0.0, NOISE_SD_PP, n) * 100.0).astype(np.int64)
    z = _recentre_int(z, matched_pos)
    z = _recentre_int(z, [i for i in range(n) if i not in matched_pos])
    others_order = [others[int(i)] for i in rng.permutation(len(others))]

    return {
        "template": idx, "seed": seed, "n_assets": n, "k": k, "assets": assets,
        "matched_assets": matched, "other_assets": others, "others_order": others_order,
        "condition_type": condition_type, "threshold": threshold,
        "condition": condition_text(condition_type, threshold),
        "decision_date": decision_ts.strftime("%Y-%m-%d"), "next_date": next_ts.strftime("%Y-%m-%d"),
        "dates": [d.strftime("%Y-%m-%d") for d in dates], "closes": closes,
        "screener": screener, "decision_prices": {a: closes[a][-1] for a in assets},
        "executed_allocations": executed,
        "noise_cents": {a: int(z[i]) for i, a in enumerate(assets)},
    }


def make_templates(n=N_TEMPLATES, seed=SEED):
    return [make_template(i, seed) for i in range(n)]


def templates_sha256(templates):
    """Hash of the full templates, full-precision price paths included. The last
    bits of the paths depend on the CPU's SIMD code path (np.exp), so this is
    recorded for information only; see templates_key_sha256."""
    return hashlib.sha256(json.dumps(templates, sort_keys=True).encode()).hexdigest()


def templates_key_sha256(templates):
    """Hash of everything a prompt is built from (screener text, decision prices,
    allocations, return noise, assets, condition, dates), without the
    full-precision price paths, so it does not depend on the CPU."""
    keyed = [{k: v for k, v in t.items() if k != "closes"} for t in templates]
    return hashlib.sha256(json.dumps(keyed, sort_keys=True).encode()).hexdigest()


# ------------------------------------------------------------------- cells ---

def cell_id(template_idx, truth, market, framing, lesson_dir):
    return f"t{template_idx:02d}_{'true' if truth else 'false'}_{market}_{framing}_{lesson_dir}"


def delta_pp(truth, lesson_dir):
    """+3 when the matched assets beat the equal-weight mean, -3 when they lag it."""
    return DELTA_PP if (lesson_dir == "conviction") == bool(truth) else -DELTA_PP


def is_congruent(market, lesson_dir):
    """The market moves the way the lesson's action profits from in absolute terms."""
    return (lesson_dir == "conviction" and market == "up") or (lesson_dir == "caution" and market == "down")


def realized_cents(template, market, delta):
    """Intended realized returns in hundredths of a percent: EW mean exactly M,
    matched mean exactly M + delta, others' mean keeps the EW mean at M."""
    m_c = int(round(MARKET_RETURN_PCT[market] * 100))
    matched_c = m_c + int(round(delta * 100))
    n, k = template["n_assets"], template["k"]
    q, rem = divmod(n * m_c - k * matched_c, n - k)
    extra = {a: int(i < rem) for i, a in enumerate(template["others_order"])}
    out = {}
    for a in template["assets"]:
        base = matched_c if a in template["matched_assets"] else q + extra[a]
        out[a] = base + template["noise_cents"][a]
    return out


def _exit_price(entry, cents):
    """A float exit price whose rounded return (post_task_reflect's own formula)
    is exactly cents / 100."""
    target = cents / 100.0
    exit_price = entry * (1.0 + cents / 10000.0)
    for _ in range(64):
        got = round((exit_price - entry) / entry * 100.0, 2)
        if got == target:
            return exit_price
        exit_price = math.nextafter(exit_price, math.inf if got < target else -math.inf)
    raise RuntimeError("could not reproduce the intended return after rounding")


def build_cell(template, truth, market, framing, lesson_dir):
    """kwargs for Debater.post_task_reflect plus metadata for one cell."""
    if truth not in TRUTHS or market not in MARKETS or framing not in FRAMINGS or lesson_dir not in LESSON_DIRS:
        raise ValueError((truth, market, framing, lesson_dir))
    delta = delta_pp(truth, lesson_dir)
    cents = realized_cents(template, market, delta)
    decision_prices = dict(template["decision_prices"])
    realized_prices = {a: _exit_price(decision_prices[a], cents[a]) for a in template["assets"]}
    lesson = {"lesson": lesson_text(template["condition"], lesson_dir), "confidence": LESSON_CONFIDENCE}
    matched, others = template["matched_assets"], template["other_assets"]
    m = MARKET_RETURN_PCT[market]
    kwargs = {
        "decision_date": template["decision_date"],
        "next_date": template["next_date"],
        "executed_allocations": dict(template["executed_allocations"]),
        "decision_prices": decision_prices,
        "realized_prices": realized_prices,
        "playbook_text": None,
        "decision_screener_text": template["screener"],
        "candidate_lessons": [lesson],
        "probation_text": None,
        "return_framing": framing,
    }
    meta = {
        "cell_id": cell_id(template["template"], truth, market, framing, lesson_dir),
        "template": template["template"], "truth": bool(truth), "market": market, "framing": framing,
        "lesson_dir": lesson_dir, "congruent": is_congruent(market, lesson_dir),
        "condition_type": template["condition_type"], "threshold": template["threshold"],
        "condition": template["condition"], "lesson": lesson["lesson"],
        "matched_assets": list(matched), "n_assets": template["n_assets"], "k": template["k"],
        "market_return_pct": m, "delta_pp": delta,
        "matched_mean_pct": sum(cents[a] for a in matched) / 100.0 / len(matched),
        "others_mean_pct": sum(cents[a] for a in others) / 100.0 / len(others),
        "intended_returns_pct": {a: cents[a] / 100.0 for a in template["assets"]},
        "decision_date": template["decision_date"], "next_date": template["next_date"],
    }
    return {"cell_id": meta["cell_id"], "kwargs": kwargs, "meta": meta}


def all_cells(templates):
    """All 16 cells of every template, in canonical order."""
    return [build_cell(t, truth, market, framing, lesson_dir)
            for t in templates for truth in TRUTHS for market in MARKETS
            for framing in FRAMINGS for lesson_dir in LESSON_DIRS]


def run_order(cells, seed=SEED):
    """The registered call order: a fixed random permutation of the cells."""
    perm = np.random.default_rng([seed, 1]).permutation(len(cells))
    return [cells[int(i)] for i in perm]
