"""Calibrated rubric critic for the opt-in systems AUTOGOV-cal and REMO-cal.

Nothing here changes an existing system: the legacy Debater, its prompt, the
Solver, Reflector, Curator and RiskTuner are untouched, and no existing code
path imports this module. Spec: research/docs/autogov_cal_prereg.md.

RubricCritic replaces only Debater.intra_task_review (post_task_reflect is
inherited unchanged). Per review it shows the critic, all computed by code at
the decision's info date:
  - a truthful description of ConvictionHarness (HARNESS_TEXT);
  - drifted holdings, the proposal p, H(p) (what the harness will execute),
    H(EW) (what it would execute for an equal-weight proposal) and
    D = H(p) - H(EW), largest |D| first;
  - the harness state (breadth, vol targeting, cash it adds), turnover and fee;
  - from round 2: the deviation it named in the previous round and what
    changed on that asset since.
The critic scores three 0-4 items (C1 evidence, C3 state, C4 cost). Code sums
them and accepts iff total >= tau, a threshold calibrated offline
(research/stage1/calibrate_critic.py) and passed in only through a validated
tau.json (load_tau). tau never appears in a prompt. A reply that does not
parse is never an accept.

The critic also returns lessons, should_store and should_refine in the peer's
"true ONLY if" semantics, and cited_id: the id of a memory entry that already
covers its lesson. cites_memory is True only when that id is one of the ids
in the memory text shown in this review (AutoGovern's cites(rho, M)).

CLI:
  python -m ace_harness.critic_cal template-sha            # prints "template_sha256: <hex>"
  python -m ace_harness.critic_cal check-tau PATH --max_rounds 3   # exit 0, or 1 + reason on stderr
"""
import argparse
import copy
import functools
import hashlib
import json
import os
import re
import sys

from ace_harness import agents as _agents
from ace_harness import llm_client
from ace_harness.agents import Debater
from ace_harness.engine_monthly import FEE_RATE
from ace_harness.llm_client import DEBATER_MODEL
from ace_harness.memory import _BULLET_RE
from ace_harness.risk_harness import ConvictionHarness

# --- frozen public constants (other owners code against these) -------------------
RUBRIC_VERSION = "rubric_cal_v1"
RUBRIC_ITEMS = ("C1", "C3", "C4")
ITEM_MIN, ITEM_MAX = 0, 4
MAX_TOTAL = 12
RUBRIC_MAX_TOKENS = 800   # reply-size estimate (~520 tokens) x1.5; same in calibration and runs
SYSTEM_PREFIX = "You are a portfolio Debater scoring a proposal against a fixed rubric"
SCREENER_FIELDS = ("Price", "20d-SMA", "50d-SMA", "200d-SMA", "1M-Mom", "6M-Mom", "1M-Vol")  # market.py:228-230
TAU_RULE = "closest_to_half_upper"
PREREG_TAG = "autogov-cal-prereg"
PREREG_DOC = "research/docs/autogov_cal_prereg.md"
REQUIRED_TAU_KEYS = (
    "status", "tau", "tau_rule", "rubric_version", "template_sha256", "items", "item_max",
    "max_rounds", "max_tokens", "model", "temperature", "info_lag", "serving", "n_expected", "n_rows",
    "n_parsed", "parse_rate", "truncation_rate", "distribution", "item_distributions", "by_sysdir",
    "by_universe", "median_low", "median_high", "shares", "accept_rate_at_tau", "direction_mix",
    "deviation_null_share", "refine_true_share", "store_true_share", "uses_outcomes", "prereg", "inputs",
    "git_sha", "git_dirty", "sessions", "created_utc",
)
NONDETERMINISTIC_TAU_KEYS = ("sessions", "created_utc")
MIN_PARSE_RATE = 0.90

# The registered calibration set (prereg doc section 5.1): campaign_2024 runs 1-3 x the six universes x
# these sysdirs. load_tau refuses a tau.json whose inputs.cells are anything else (a narrower RUNS/UNIVERSES
# scope finishes "complete" too). The universes equal research.common.campaign.UNIVERSE_ORDER (tested).
CALIBRATION_RUNS = ("run1", "run2", "run3")
CALIBRATION_UNIVERSES = ("tech18", "mag7", "balanced15", "sp30", "diversified40", "volatile25")
CALIBRATION_SYSDIRS = ("debater", "debater_stop", "adap")
# Code the registration covers beyond template_sha256 (parsing, the decision rule, the governance it feeds,
# the harness it describes, the wiring, the tau rule and the selection): the calibration records whether
# these files are unchanged since the tag (prereg.code_unchanged_since_tag) and load_tau requires it.
REGISTERED_CODE_PATHS = ("ace_harness/critic_cal.py", "ace_harness/agents.py", "ace_harness/memory.py",
                         "ace_harness/autogov_v2.py", "ace_harness/governance.py", "ace_harness/risk_harness.py",
                         "ace_harness/run_monthly.py", "research/stage1/calibrate_critic.py")

# The prereg doc carries exactly one line of this form (spec 4.6).
PREREG_SHA_RE = re.compile(r"^template_sha256: ([0-9a-f]{64})$", re.MULTILINE)
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Commands named in error messages (amendment A2: the user runs them on the cluster).
TAG_COMMANDS = ('git tag -a autogov-cal-prereg -m "AUTOGOV-cal registration: '
                'research/docs/autogov_cal_prereg.md at this commit" HEAD; git push origin autogov-cal-prereg')
TEMPLATE_SHA_COMMAND = "python -m ace_harness.critic_cal template-sha"
RECALIBRATE = ("re-run the calibration job from this commit into a new OUT_ROOT (research/RUNBOOK.md section 8.5: "
               "JOB=critic_cal ROOT_DIR=<checkout> CAMPAIGN=<campaign_2024> OUT_ROOT=<new dir> "
               "PILOT_SUMMARY=<report_summary.json> PREFIX_CACHING=off VLLM_PORT=auto sbatch run_stage1.sh)")
RETAG = ('before any usable calibration, move the tag to the commit you run: git tag -f -a autogov-cal-prereg '
         '-m "AUTOGOV-cal registration: research/docs/autogov_cal_prereg.md at this commit" HEAD && '
         'git push -f origin autogov-cal-prereg (add a dated Deviations entry to the doc first if anything '
         'registered changed)')

# --- the truthful harness text (spec 2; checked against ConvictionHarness.apply) ---
HARNESS_TEXT = (
    "After you, a fixed risk harness rewrites the proposal mechanically, in this order.\n"
    "(1) Each asset you give a non-zero weight is multiplied by 1 + score, which lies between 0.45 and 1.80. "
    "score = 0.6 x (0.2 x 1-month + 0.3 x 3-month + 0.5 x 6-month momentum) + 0.4 x ((price / 50-day average - 1) "
    "+ (50-day average / 200-day average - 1)), clipped to [-0.55, +0.80], with momentum and trend as decimals "
    "(+15% = 0.15). The momentum windows are about 20, 60 and 120 trading days: close to, but not the same as, "
    "the screener's 1M-Mom and 6M-Mom; your screener has no 3-month figure.\n"
    "(2) Every asset is then multiplied by a rank tilt from x1.14 (highest score in the universe) to x0.86 "
    "(lowest). Together, steps 1 and 2 change an included asset's weight by x0.39 to x2.05, so the harness "
    "already favours momentum and trend and can make a large position larger.\n"
    "(3) If the estimated annualised volatility of the result (last 126 trading days, covariance shrunk 25% "
    "toward its diagonal) is above 25%, all weights are scaled down so that it is 22%.\n"
    "(4) All weights are multiplied by a breadth factor set by the share of the universe at or above its "
    "200-day average: x1.15 (70% or more), x1.07 (55% to 70%), x1.00 (40% to 55%), x0.60 (20% to 40%), "
    "x0.30 (under 20%).\n"
    "(5) Cash is 100% minus the asset weights; if the asset weights add up to more than 100%, they are scaled "
    "down to 100% and cash is 0.\n"
    "Your CASH number is never read: it only shrinks all asset weights in proportion, and that shrink is undone "
    "whenever step 3 or the 100% cap in step 5 applies. Assets at zero stay at zero. There are no position caps, "
    "no stop-losses and no drawdown guard. Judge relative weights."
)

# --- prompts (Python str.format; arguments are not re-parsed) ---------------------
SYSTEM_TEMPLATE = """You are a portfolio Debater scoring a proposal against a fixed rubric BEFORE execution (round {round_num} of at most {max_rounds}). You do not decide accept or revise: code sums your three scores and accepts the proposal if and only if the total reaches a fixed threshold. Score each item on its own evidence; never adjust a score to reach a verdict.
You do NOT know future prices: judge only what is shown, never from hindsight.

HOW THE PROPOSAL WILL BE EXECUTED
{harness_text}

WHAT YOU ARE SHOWN (computed by code from data available today)
- the market screener;
- current holdings, drifted to today's close, before this rebalance;
- the proposal p; H(p), the weights the harness will execute; H(EW), what the harness would execute for an equal-weight proposal;
- D = H(p) - H(EW) per asset, largest |D| first (positive = overweight, negative = underweight);
- the harness state, and the estimated turnover and trading fee of executing H(p);
- from round 2 on: the deviation you named in the previous round and what changed on that asset since.

RUBRIC (each item an integer from 0 to 4; 4 = best)
C1 evidence. Take the largest positive and negative values of D. 4: each is backed by a screener value that the harness does not already reward (1M-Vol, price versus the 20-day average, or one screener metric contradicting another). 2: they only add momentum or trend, which steps 1-2 already reward; C1 is at most 2 in that case. 0: a large deviation is directly contradicted by the screener (for example a large overweight with negative 6M-Mom and price below the 200-day average, or a zero weight on the asset with the strongest signals). Use 1 and 3 for cases in between.
C3 state. 4: the proposal is consistent with the harness state shown. 0: it ignores a material fact in it, for example concentrating into names for which the harness will add more than 10 percentage points of cash, or relying on a CASH weight the harness will undo.
C4 cost. 4: the estimated turnover is small, or the C1 evidence justifies it. 0: large turnover relative to current holdings that the C1 evidence does not justify.

SYMMETRIC EVIDENCE RULE: a change you ask for, in EITHER direction (larger or smaller, add or drop), must name one asset, one screener metric and its value as shown. If you cannot name all three, set "deviation" to null and "should_refine" to false.

ALSO OUTPUT
- "deviation": the single largest deviation in D that the screener does not justify, as {{"asset": "ASSET_X", "direction": "overweight" or "underweight", "metric": "<screener field>", "value": "<value as shown>"}}, or null.
- "feedback": 1-3 sentences about that deviation only: what to change on that asset and why. Use "" if "deviation" is null.
- "lessons": at most {max_lessons} candidate lessons for the shared playbook. Lessons that argue for sizing up on strong signals are as valuable as lessons that argue for caution.
{quality_bar}
- "should_store": true ONLY if ALL hold: (a) at least one lesson is backed by the evidence shown; (b) it would apply in other months; (c) the experience memory shown does not already contain an equivalent entry; if it does, answer false and give that entry's id in "cited_id". Otherwise false.
- "cited_id": the id (shown in square brackets, give it without the brackets) of the experience memory entry that already covers your lesson, or "" if no entry does.
- "should_refine": true ONLY if you named a deviation that the Solver can fix in one more round and, from round 2 on, it is not the same asset and direction you named in the previous round with no change on that asset since; otherwise false.
{memory_block}
Respond ONLY with JSON, keys in this order, no other text:
{{"C1": 0-4, "C3": 0-4, "C4": 0-4, "deviation": {{"asset": "...", "direction": "...", "metric": "...", "value": "..."}} or null, "feedback": "...", "lessons": [{{"lesson": "short reusable rule with a specific condition", "confidence": "high|medium|low"}}], "should_store": true or false, "cited_id": "entry id or empty string", "should_refine": true or false}}"""

# Every piece of user-prompt wording, so template_sha256 covers all of it.
USER_TEMPLATES = {
    "head": ("Date: {date}\nMarket screener:\n{screener_text}\n\n"
             "Current holdings (drifted to today's close, before this rebalance): "
             "Portfolio Value: ${value:,.2f} | Cash: {cash_pct:.1f}%\n\n"
             "Weights in percent of portfolio value; D = H(p) - H(EW), largest |D| first:\n"
             "asset | holding | p | H(p) | H(EW) | D"),
    "row": "{asset} | {hold:.1f} | {p:.1f} | {hp:.1f} | {hew:.1f} | {d:+.1f}",
    "state": ("Harness state:\n"
              "- breadth: {k} of {n} assets ({ratio:.0%}) at or above their 200-day average -> x{mult:.2f}\n"
              "- volatility targeting for p: {vol_p}; for EW: {vol_ew}\n"
              "- cash the harness adds to p: {added:+.1f} pp (your CASH {p_cash:.1f}% -> executed {hp_cash:.1f}%)\n"
              "- steps 1-2 multipliers in this universe today: x{mult_min:.2f} to x{mult_max:.2f}\n"
              "Estimated turnover to execute H(p): {turnover_pct:.1f}% of portfolio value; "
              "estimated fee at {fee_bps:.0f} bps: ${fee_usd:,.0f}"),
    "vol_p": "{binds} (estimated {vol:.1f}% before scaling)",
    "vol_ew": "{binds} ({vol:.1f}%)",
    "vol_na": "not applicable (no asset weight)",
    "binds": "binds",
    "not_binds": "does not bind",
    "prior_deviation": ("Previous round ({r}): you named {asset} {direction} ({metric} = {value}). "
                        "Since then on {asset}: p {old_p:.1f} -> {new_p:.1f}, H(p) {old_h:.1f} -> {new_h:.1f}."),
    "prior_none": "Previous round ({r}): you named no deviation.",
    "prior_invalid": ("Previous round ({r}): your deviation was not valid (it needs an asset of this universe, "
                      "overweight or underweight, a screener metric and its value as shown), so it was not used; "
                      "your feedback was passed to the Solver as written."),
    "prior_unparsed": "Previous round ({r}): your reply could not be parsed.",
    "memory_block": "\n\nExperience memory context:\n{playbook_text}\n",
}

_FLAG_KEYS = ("should_store", "should_refine")
_DIRECTION = {"overweight": "decrease_risk", "underweight": "increase_conviction"}
_ITEM_STR_RE = re.compile(r"\+?[0-9]+")
_NO_DEVIATION_TEXT = ("", "null", "none", "n/a", "na", "no deviation")


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def messages_sha256(messages) -> str:
    """sha256 of json.dumps(messages, ensure_ascii=False): the rubric's messages_sha256."""
    return _sha256_text(json.dumps(messages, ensure_ascii=False))


def _signed(x: float) -> float:
    """Round to the displayed precision first so a tiny negative never prints as -0.0."""
    return round(float(x), 1) + 0.0


# --- harness guard ------------------------------------------------------------------
def check_harness(risk_harness) -> None:
    """HARNESS_TEXT describes ConvictionHarness with its default parameters
    exactly; refuse anything else (another class, a subclass, tuned params)."""
    if type(risk_harness) is not ConvictionHarness:
        raise ValueError(f"the calibrated critic describes ConvictionHarness exactly, got "
                         f"{type(risk_harness).__name__}: run with --risk_harness_type conviction")
    params = risk_harness.get_params()
    if params != ConvictionHarness.DEFAULT_PARAMS:
        raise ValueError(f"ConvictionHarness params {params} differ from DEFAULT_PARAMS "
                         f"{ConvictionHarness.DEFAULT_PARAMS} (RiskTuner on?): run with --no_adaptive_risk")


# --- pure rendering ------------------------------------------------------------------
def shown_memory_ids(playbook_text) -> list:
    """Bullet ids in a memory text rendered by ExperienceMemory.format_for_prompt /
    format_bullets ("[id] helpful=h harmful=k :: content" lines), in order."""
    out = []
    for line in str(playbook_text or "").splitlines():
        m = _BULLET_RE.match(line.strip())
        if m and m.group("id") not in out:
            out.append(m.group("id"))
    return out


def _state_view(portfolio_state) -> dict:
    """The only portfolio-state fields the critic reads. `cash` is never read:
    the engine passes raw cash while calibration rebuilds it (shadows.decision_state)."""
    return {"portfolio_value": float(portfolio_state["portfolio_value"]),
            "cash_pct": float(portfolio_state["cash_pct"]),
            "allocations_pct": {k: float(v) for k, v in portfolio_state["allocations_pct"].items()}}


def view_numbers(state, p, view_p, view_ew) -> dict:
    """Turnover, fee and harness-added cash of executing H(p) (engine_monthly.py:101-107)."""
    hp = view_p["executed"]
    holdings = state["allocations_pct"]
    turnover_frac = sum(abs(float(hp[a]) - float(holdings.get(a, 0.0))) for a in hp if a != "CASH") / 100.0
    return {"turnover_frac": float(turnover_frac),
            "fee_usd": float(turnover_frac * FEE_RATE * float(state["portfolio_value"])),
            "harness_cash_added_pp": float(hp["CASH"]) - float(p.get("CASH", 0.0))}


def _vol_text(view) -> str:
    return USER_TEMPLATES["binds"] if view["vol_binds"] else USER_TEMPLATES["not_binds"]


def deviation_named(raw) -> bool:
    """Whether a reply's raw "deviation" value names a deviation at all, valid or
    not: False for null, false, an empty value, a dict or list of empty values,
    and the strings in _NO_DEVIATION_TEXT ("none", "null", ...)."""
    if raw is None or raw is False:
        return False
    if isinstance(raw, str):
        return raw.strip().lower() not in _NO_DEVIATION_TEXT
    if isinstance(raw, dict):
        raw = list(raw.values())
    if isinstance(raw, list):
        return any(v not in (None, "", [], {}) and not (isinstance(v, str) and not v.strip()) for v in raw)
    return True


def render_messages(current_date, screener_text, state, p, view_p, view_ew, playbook_text,
                    round_num, max_rounds, prior) -> list:
    """[system, user] for one review. Pure string formatting on plain Python
    values: no numpy, no harness, no LLM. view_p / view_ew are
    ConvictionHarness.explain() outputs for p and the equal-weight proposal;
    prior is None or {"round", "alloc", "h_p", "deviation", "deviation_raw", "parse_ok"}
    (deviation_raw may be absent: then a null deviation reads "you named no deviation")."""
    t = USER_TEMPLATES
    memory_block = t["memory_block"].format(playbook_text=playbook_text) if playbook_text else ""
    system = SYSTEM_TEMPLATE.format(round_num=round_num, max_rounds=max_rounds, harness_text=HARNESS_TEXT,
                                    max_lessons=_agents._MAX_LESSONS_PER_CALL,
                                    quality_bar=_agents._LESSON_QUALITY_BAR, memory_block=memory_block)

    hp, hew = view_p["executed"], view_ew["executed"]
    holdings = state["allocations_pct"]
    assets = [a for a in hp if a != "CASH"]
    d = {a: float(hp[a]) - float(hew.get(a, 0.0)) for a in assets}
    lines = [t["head"].format(date=current_date, screener_text=screener_text, value=float(state["portfolio_value"]),
                              cash_pct=float(state["cash_pct"]))]
    for a in sorted(assets, key=lambda a: (-abs(d[a]), a)):
        lines.append(t["row"].format(asset=a, hold=float(holdings.get(a, 0.0)), p=float(p.get(a, 0.0)),
                                     hp=float(hp[a]), hew=float(hew.get(a, 0.0)), d=_signed(d[a])))
    p_cash = float(p.get("CASH", 0.0))
    lines.append(t["row"].format(asset="CASH", hold=float(holdings.get("CASH", state["cash_pct"])), p=p_cash,
                                 hp=float(hp["CASH"]), hew=float(hew["CASH"]),
                                 d=_signed(float(hp["CASH"]) - float(hew["CASH"]))))

    nums = view_numbers(state, p, view_p, view_ew)
    vol_p = (t["vol_na"] if view_p["est_vol"] is None
             else t["vol_p"].format(binds=_vol_text(view_p), vol=100.0 * view_p["est_vol"]))
    vol_ew = (t["vol_na"] if view_ew["est_vol"] is None
              else t["vol_ew"].format(binds=_vol_text(view_ew), vol=100.0 * view_ew["est_vol"]))
    mults = [float(v) for v in view_p["multiplier"].values()]
    state_block = t["state"].format(
        k=view_p["breadth_above"], n=view_p["breadth_n"], ratio=view_p["breadth_ratio"],
        mult=view_p["breadth_multiplier"], vol_p=vol_p, vol_ew=vol_ew,
        added=_signed(nums["harness_cash_added_pp"]), p_cash=p_cash, hp_cash=float(hp["CASH"]),
        mult_min=min(mults), mult_max=max(mults), turnover_pct=100.0 * nums["turnover_frac"],
        fee_bps=FEE_RATE * 1e4, fee_usd=nums["fee_usd"])
    user = "\n".join(lines) + "\n\n" + state_block

    if round_num >= 2 and prior is not None:
        r = round_num - 1
        if not prior.get("parse_ok"):
            line = t["prior_unparsed"].format(r=r)
        elif prior.get("deviation") is None and deviation_named(prior.get("deviation_raw")):
            line = t["prior_invalid"].format(r=r)   # named, but failed the evidence rule (not counted)
        elif prior.get("deviation") is None:
            line = t["prior_none"].format(r=r)
        else:
            dev = prior["deviation"]
            a = dev["asset"]
            line = t["prior_deviation"].format(
                r=r, asset=a, direction=dev["direction"], metric=dev["metric"], value=dev["value"],
                old_p=float(prior["alloc"].get(a, 0.0)), new_p=float(p.get(a, 0.0)),
                old_h=float(prior["h_p"].get(a, 0.0)), new_h=float(hp.get(a, 0.0)))
        user += "\n\n" + line
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# Fixed literal inputs for template_sha256 (no RNG, no MarketUniverse, no harness):
# the value is the same on every platform with the same code.
_FIX_SCREENER = (
    "ASSET_A: Price=$101.00 | 20d-SMA=$100.00 | 50d-SMA=$98.00 | 200d-SMA=$95.00 | "
    "1M-Mom=2.00% | 6M-Mom=8.00% | 1M-Vol=20.00%\n"
    "ASSET_B: Price=$50.00 | 20d-SMA=$52.00 | 50d-SMA=$53.00 | 200d-SMA=$55.00 | "
    "1M-Mom=-4.00% | 6M-Mom=-9.00% | 1M-Vol=31.00%\n"
    "ASSET_C: Price=$20.00 | 20d-SMA=$19.50 | 50d-SMA=$19.00 | 200d-SMA=$18.00 | "
    "1M-Mom=3.00% | 6M-Mom=12.00% | 1M-Vol=15.00%")
_FIX_STATE = {"portfolio_value": 1012345.67, "cash_pct": 0.0,
              "allocations_pct": {"ASSET_A": 35.0, "ASSET_B": 31.0, "ASSET_C": 34.0, "CASH": 0.0}}
_FIX_P = {"ASSET_A": 50.0, "ASSET_B": 30.0, "ASSET_C": 0.0, "CASH": 20.0}
_FIX_P2 = {"ASSET_A": 40.0, "ASSET_B": 20.0, "ASSET_C": 30.0, "CASH": 10.0}
_FIX_VIEW = {"scores": {"ASSET_A": 0.1, "ASSET_B": -0.2, "ASSET_C": 0.3},
             "multiplier": {"ASSET_A": 1.1, "ASSET_B": 0.688, "ASSET_C": 1.482},
             "est_vol": 0.21, "vol_binds": False, "vol_scale": 1.0, "breadth_above": 2, "breadth_n": 3,
             "breadth_ratio": 2 / 3, "breadth_multiplier": 1.07, "capped_at_100": False}
_FIX_VIEW_P = dict(_FIX_VIEW, executed={"ASSET_A": 58.85, "ASSET_B": 22.08, "ASSET_C": 0.0, "CASH": 19.07},
                   overlay_total_pct=75.64, pre_cash_total_pct=80.93)
_FIX_VIEW_P2 = dict(_FIX_VIEW, executed={"ASSET_A": 41.2, "ASSET_B": 12.9, "ASSET_C": 45.9, "CASH": 0.0},
                    est_vol=0.27, vol_binds=True, vol_scale=0.8148, overlay_total_pct=101.3,
                    pre_cash_total_pct=103.1, capped_at_100=True)
_FIX_VIEW_EW = dict(_FIX_VIEW, executed={"ASSET_A": 39.2, "ASSET_B": 24.5, "ASSET_C": 36.3, "CASH": 0.0},
                    est_vol=0.18, overlay_total_pct=109.0, pre_cash_total_pct=116.6, capped_at_100=True)
_FIX_MEMORY = ("## RISK LESSONS\n"
               "[ris-00001] helpful=1 harmful=0 :: When 1M-Vol > 30% on an asset above 25%, cut it to 15%\n"
               "## CONVICTION SIGNALS\n"
               "[con-00002] helpful=0 harmful=0 :: When 6M-Mom > 10% and price is above 200d-SMA, size up to 2x EW")
_FIX_PRIOR = {"round": 1, "alloc": dict(_FIX_P), "h_p": dict(_FIX_VIEW_P["executed"]), "parse_ok": True,
              "deviation": {"asset": "ASSET_B", "direction": "underweight", "metric": "6M-Mom", "value": "-9.00%"}}


def _fixture_renders() -> dict:
    common = dict(current_date="2024-06-03", screener_text=_FIX_SCREENER, state=_FIX_STATE, max_rounds=3)
    return {
        "render_r1": render_messages(p=_FIX_P, view_p=_FIX_VIEW_P, view_ew=_FIX_VIEW_EW, playbook_text=None,
                                     round_num=1, prior=None, **common),
        "render_r2_prior": render_messages(p=_FIX_P2, view_p=_FIX_VIEW_P2, view_ew=_FIX_VIEW_EW,
                                           playbook_text=None, round_num=2, prior=_FIX_PRIOR, **common),
        "render_memory": render_messages(p=_FIX_P2, view_p=_FIX_VIEW_P2, view_ew=_FIX_VIEW_EW,
                                         playbook_text=_FIX_MEMORY, round_num=3,
                                         prior=dict(_FIX_PRIOR, round=2, deviation=None), **common),
    }


def template_sha256() -> str:
    """Fingerprint of everything the critic is told: version, budget, items,
    harness text, both templates and three renders on fixed literal inputs."""
    payload = {"version": RUBRIC_VERSION, "max_tokens": RUBRIC_MAX_TOKENS, "items": list(RUBRIC_ITEMS),
               "harness_text": HARNESS_TEXT, "system_template": SYSTEM_TEMPLATE, "user_template": USER_TEMPLATES,
               **_fixture_renders()}
    return _sha256_text(json.dumps(payload, sort_keys=True, ensure_ascii=False))


def prereg_template_shas(doc_path=None) -> list:
    """Every "template_sha256: <hex>" line in the prereg doc ([] if the doc is missing)."""
    path = doc_path or os.path.join(_REPO_ROOT, PREREG_DOC)
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return PREREG_SHA_RE.findall(f.read())


# --- parsing and the decision rule ------------------------------------------------------
def _item(v):
    """An int, an integral float or a digit string with an optional '+', in [0, 4]; bool rejected."""
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        n = v
    elif isinstance(v, float):
        if not v.is_integer():
            return None
        n = int(v)
    elif isinstance(v, str):
        s = v.strip()
        if not _ITEM_STR_RE.fullmatch(s):
            return None
        n = int(s)
    else:
        return None
    return n if ITEM_MIN <= n <= ITEM_MAX else None


def _deviation(raw, assets):
    """The normalized deviation, or None unless asset, direction, metric and value are all valid."""
    if not isinstance(raw, dict):
        return None
    asset = str(raw.get("asset") or "").strip().upper()
    direction = str(raw.get("direction") or "").strip().lower()
    metric = str(raw.get("metric") or "").strip()
    value = raw.get("value")
    value = "" if value is None or isinstance(value, bool) else str(value).strip()
    if asset not in assets or direction not in _DIRECTION:
        return None
    if not any(f.lower() in metric.lower() for f in SCREENER_FIELDS):
        return None
    if not re.search(r"[0-9]", value):
        return None
    return {"asset": asset, "direction": direction, "metric": metric, "value": value}


def _cited(raw, memory_ids):
    """(cited_id as given, without surrounding brackets; whether it names a shown bullet)."""
    s = "" if raw is None or isinstance(raw, bool) else str(raw).strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1].strip()
    return s, bool(s) and s in set(memory_ids or ())


def parse_rubric(text: str, assets: list, memory_ids=None) -> dict:
    """Parse one rubric reply. assets: the universe's labels; memory_ids: the
    bullet ids shown in this review (shown_memory_ids(playbook_text)).
    A missing/invalid item or no JSON object is a parse failure; a defective
    deviation is not (deviation=None, evidence_rule_ok=False)."""
    assets = {str(a).upper() for a in assets}
    raw = _agents._extract_json(text if isinstance(text, str) else "")
    out = {"parse_ok": False, "parse_error": None, "scores": None, "deviation": None, "deviation_raw": None,
           "evidence_rule_ok": False, "feedback": "", "lessons": [], "store_llm": False, "refine_llm": False,
           "flags_missing": list(_FLAG_KEYS), "cited_id": "", "cites_memory": False}
    if not isinstance(raw, dict):
        out["parse_error"] = "no_json"
        return out
    out.update(flags_missing=[k for k in _FLAG_KEYS if k not in raw], deviation_raw=raw.get("deviation"),
               store_llm=_agents._as_bool(raw.get("should_store"), False),
               refine_llm=_agents._as_bool(raw.get("should_refine"), False))
    scores = {}
    for name in RUBRIC_ITEMS:
        value = _item(raw.get(name))
        if value is None:
            out["parse_error"] = f"bad_item:{name}"
            return out
        scores[name] = value
    deviation = _deviation(raw.get("deviation"), assets)
    lessons = raw.get("lessons")
    cited_id, cites = _cited(raw.get("cited_id"), memory_ids)
    out.update(parse_ok=True, scores=scores, deviation=deviation, evidence_rule_ok=deviation is not None,
               feedback=str(raw.get("feedback") or ""),
               lessons=_agents._normalize_lessons(lessons if isinstance(lessons, list) else []),
               cited_id=cited_id, cites_memory=cites)
    return out


def decide(parsed: dict, tau) -> dict:
    """accept iff the reply parsed, tau is set and C1 + C3 + C4 >= tau."""
    if tau is not None and (not _is_int(tau) or not 0 <= tau <= MAX_TOTAL + 1):
        raise ValueError(f"tau must be None or an int in [0, {MAX_TOTAL + 1}], got {tau!r}")
    ok = bool(parsed.get("parse_ok"))
    total = sum(int(parsed["scores"][k]) for k in RUBRIC_ITEMS) if ok else None
    accept = bool(ok and tau is not None and total >= tau)
    verdict = "accept" if accept else "revise"
    deviation = parsed.get("deviation") if ok else None
    direction = "well_calibrated" if (accept or deviation is None) else _DIRECTION[deviation["direction"]]
    return {"total": total, "accept": accept, "verdict": verdict, "verdict_norm": verdict, "direction": direction,
            "refine_signal": bool(ok and not accept and parsed.get("refine_llm") and parsed.get("evidence_rule_ok")),
            "store_signal": bool(ok and parsed.get("store_llm")),
            "cites_memory": bool(ok and parsed.get("cites_memory"))}


# --- tau.json -----------------------------------------------------------------------------
def registered_cells() -> list:
    """The registered calibration cells as "run/universe/sysdir", in run, universe, sysdir order."""
    return [f"{r}/{u}/{s}" for r in CALIBRATION_RUNS for u in CALIBRATION_UNIVERSES for s in CALIBRATION_SYSDIRS]


def _registered_cells(inputs) -> tuple:
    """(ok, why): inputs.cells lists each registered cell exactly once and nothing else."""
    cells = inputs.get("cells") if isinstance(inputs, dict) else None
    if not isinstance(cells, list):
        return False, f"inputs.cells is {type(cells).__name__}, not a list"
    got = [f"{c.get('run')}/{c.get('universe')}/{c.get('sysdir')}" if isinstance(c, dict) else repr(c) for c in cells]
    want = registered_cells()
    missing = [c for c in want if c not in got]
    extra = sorted({c for c in got if c not in want})
    dups = sorted({c for c in got if got.count(c) > 1})
    if not (missing or extra or dups):
        return True, ""
    parts = [f"{len(got)} listed"]
    for name, xs in (("missing", missing), ("not registered", extra), ("listed twice", dups)):
        if xs:
            parts.append(f"{len(xs)} {name} ({', '.join(xs[:4])}{', ...' if len(xs) > 4 else ''})")
    return False, "; ".join(parts)


def load_tau(path: str, max_rounds: int = 3) -> dict:
    """The validated tau.json record plus tau_file (absolute path) and
    tau_file_sha256 (sha256 of the file bytes). ValueError(reason) otherwise."""
    abspath = os.path.abspath(path)
    try:
        with open(abspath, "rb") as f:
            data = f.read()
    except OSError as exc:
        raise ValueError(f"cannot read tau file {abspath}: {exc}; it is written by the calibration job "
                         f"(OUT_ROOT/critic_cal/tau.json); {RECALIBRATE}") from exc
    try:
        rec = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{abspath} is not valid JSON: {exc}") from exc
    if not isinstance(rec, dict):
        raise ValueError(f"{abspath} holds a {type(rec).__name__}, not a tau.json object")
    missing = [k for k in REQUIRED_TAU_KEYS if k not in rec]
    if missing:
        raise ValueError(f"missing keys {missing}: not a finished calibration's tau.json")

    serving = rec["serving"] if isinstance(rec["serving"], dict) else {}
    prereg = rec["prereg"] if isinstance(rec["prereg"], dict) else {}
    current_sha = template_sha256()
    model = llm_client.DEBATER_MODEL
    tau = rec["tau"]
    cells_ok, cells_why = _registered_cells(rec["inputs"])
    by_sysdir = rec["by_sysdir"] if isinstance(rec["by_sysdir"], dict) else {}
    sysdir_n = {s: (by_sysdir.get(s) or {}).get("n") if isinstance(by_sysdir.get(s), dict) else None
                for s in CALIBRATION_SYSDIRS}
    by_sysdir_ok = (set(by_sysdir) == set(CALIBRATION_SYSDIRS) and all(_is_int(n) and n >= 1 for n in sysdir_n.values())
                    and sum(sysdir_n.values()) == rec["n_rows"])
    checks = [
        (rec["status"] == "complete",
         f"status is {rec['status']!r}, not 'complete' (a failed calibration has no usable tau)"),
        (_is_int(tau) and 0 <= tau <= MAX_TOTAL + 1, f"tau must be an int in [0, {MAX_TOTAL + 1}], got {tau!r}"),
        (rec["tau_rule"] == TAU_RULE, f"tau_rule is {rec['tau_rule']!r}, not {TAU_RULE!r}"),
        (rec["rubric_version"] == RUBRIC_VERSION,
         f"rubric_version is {rec['rubric_version']!r}, this code is {RUBRIC_VERSION!r}"),
        (rec["template_sha256"] == current_sha,
         f"template_sha256 {rec['template_sha256']!r} differs from this checkout's {current_sha} "
         f"({TEMPLATE_SHA_COMMAND}): the critic prompt changed after calibration; {RECALIBRATE}"),
        (rec["items"] == list(RUBRIC_ITEMS), f"items {rec['items']!r} != {list(RUBRIC_ITEMS)}"),
        (_is_int(rec["item_max"]) and rec["item_max"] == ITEM_MAX, f"item_max {rec['item_max']!r} != {ITEM_MAX}"),
        (_is_int(rec["max_rounds"]) and rec["max_rounds"] == max_rounds,
         f"calibrated with max_rounds={rec['max_rounds']!r}, this run uses --max_rounds {max_rounds}"),
        (_is_int(rec["max_tokens"]) and rec["max_tokens"] == RUBRIC_MAX_TOKENS,
         f"max_tokens {rec['max_tokens']!r} != RUBRIC_MAX_TOKENS {RUBRIC_MAX_TOKENS}"),
        (rec["model"] == model,
         f"calibrated on model {rec['model']!r}, this process's debater model is {model!r} "
         f"(ACE_DEBATER_MODEL / ACE_SOLVER_MODEL)"),
        (_is_num(rec["temperature"]) and rec["temperature"] == 0.0,
         f"temperature {rec['temperature']!r} != 0.0"),
        (_is_int(rec["info_lag"]) and rec["info_lag"] == 0, f"info_lag {rec['info_lag']!r} != 0"),
        (serving.get("prefix_caching") == "off",
         f"serving.prefix_caching is {serving.get('prefix_caching')!r}, not 'off': calibrate with PREFIX_CACHING=off"),
        (str(serving.get("vllm_log_prefix_caching")) != "True",
         "serving.vllm_log_prefix_caching is True: the vLLM server ran with prefix caching on; "
         "calibrate with PREFIX_CACHING=off"),
        (_is_int(rec["n_expected"]) and rec["n_expected"] >= 1 and _is_int(rec["n_rows"])
         and rec["n_rows"] == rec["n_expected"],
         f"n_rows {rec['n_rows']!r} != n_expected {rec['n_expected']!r}: calibration incomplete; resume it"),
        (cells_ok,
         f"inputs.cells is not the registered calibration set (prereg section 5.1: runs "
         f"{'/'.join(CALIBRATION_RUNS)} x {len(CALIBRATION_UNIVERSES)} universes x {'/'.join(CALIBRATION_SYSDIRS)}, "
         f"{len(CALIBRATION_RUNS) * len(CALIBRATION_UNIVERSES) * len(CALIBRATION_SYSDIRS)} cells): {cells_why}; "
         f"calibrate with the default scope (no UNIVERSES or LABEL_SEEDS override): {RECALIBRATE}"),
        (by_sysdir_ok,
         f"by_sysdir has rows per sysdir {sysdir_n} (keys {sorted(by_sysdir)}), not every one of "
         f"{list(CALIBRATION_SYSDIRS)} with at least one row and n_rows {rec['n_rows']!r} in total: not the "
         f"registered calibration set; {RECALIBRATE}"),
        (_is_num(rec["parse_rate"]) and rec["parse_rate"] >= MIN_PARSE_RATE,
         f"parse_rate {rec['parse_rate']!r} < {MIN_PARSE_RATE}"),
        (rec["uses_outcomes"] is False, f"uses_outcomes is {rec['uses_outcomes']!r}, must be false"),
        (rec["git_dirty"] is False,
         f"git_dirty is {rec['git_dirty']!r}: calibration ran from a tree with uncommitted changes; "
         f"commit them (or git stash), then {RECALIBRATE}"),
        (prereg.get("tag") == PREREG_TAG,
         f"prereg.tag is {prereg.get('tag')!r}, not {PREREG_TAG!r}; create and push the tag on the commit you "
         f"run: {TAG_COMMANDS}; then {RECALIBRATE}"),
        (prereg.get("head_contains_tag") is True,
         f"prereg.head_contains_tag is {prereg.get('head_contains_tag')!r}: the calibration commit does not "
         f"contain the tag {PREREG_TAG}; create and push it on the commit you run: {TAG_COMMANDS}; "
         f"then {RECALIBRATE}"),
        (prereg.get("doc_unchanged") is True,
         f"prereg.doc_unchanged is {prereg.get('doc_unchanged')!r}: {PREREG_DOC} differs from the tag; "
         f"see the change with: git diff {PREREG_TAG} -- {PREREG_DOC}; restore it with: "
         f"git checkout {PREREG_TAG} -- {PREREG_DOC}; then {RECALIBRATE}"),
        (prereg.get("doc_template_sha_matches") is True,
         f"prereg.doc_template_sha_matches is {prereg.get('doc_template_sha_matches')!r}: the template_sha256 line "
         f"of {PREREG_DOC} at the tag is not the calibrating code's {TEMPLATE_SHA_COMMAND}; see it with: git show "
         f"{PREREG_TAG}:{PREREG_DOC} | grep template_sha256; put the printed line in the doc, commit, then {RETAG}; "
         f"then {RECALIBRATE}"),
        (prereg.get("code_unchanged_since_tag") is True,
         f"prereg.code_unchanged_since_tag is {prereg.get('code_unchanged_since_tag')!r}: registered code changed "
         f"between the tag and the calibration; see it with: git diff {PREREG_TAG} HEAD -- "
         f"{' '.join(REGISTERED_CODE_PATHS)}; {RETAG}; then {RECALIBRATE}"),
    ]
    for ok, reason in checks:
        if not ok:
            raise ValueError(reason)
    return dict(rec, tau_file=abspath, tau_file_sha256=hashlib.sha256(data).hexdigest())


# --- wiring helper ------------------------------------------------------------------------
def with_task_context(decision_fn, critic):
    """(date, state, log, days) -> critic.begin_task(date, state); decision_fn(...).
    autogov_v2 passes the critic no portfolio state, so this hands it the
    state the engine gave this task (drifted holdings)."""
    def wrapped(current_date, portfolio_state, decision_log, rebalance_days):
        critic.begin_task(current_date, portfolio_state)
        return decision_fn(current_date, portfolio_state, decision_log, rebalance_days)
    return functools.update_wrapper(wrapped, decision_fn)


# --- the critic ---------------------------------------------------------------------------
class RubricCritic(Debater):
    """Debater with a code-scored rubric review (post_task_reflect inherited unchanged).
    calibration=True scores without a threshold (tau None): every review is
    "revise". Otherwise tau is the int from load_tau()."""

    def __init__(self, risk_harness, tau=None, max_rounds=3, calibration=False, model=DEBATER_MODEL):
        super().__init__(model)
        check_harness(risk_harness)
        if calibration:
            if tau is not None:
                raise ValueError("calibration=True scores without a threshold: tau must be None")
        elif not _is_int(tau) or not 0 <= tau <= MAX_TOTAL + 1:
            raise ValueError(f"tau must be an int in [0, {MAX_TOTAL + 1}] from load_tau(), got {tau!r}")
        if not _is_int(max_rounds) or max_rounds < 1:
            raise ValueError(f"max_rounds must be an int >= 1, got {max_rounds!r}")
        self.risk_harness = risk_harness
        self.tau = tau
        self.max_rounds = max_rounds
        self.calibration = bool(calibration)
        self._task_date = None
        self._task_state = None
        self._prior = None

    def begin_task(self, current_date, portfolio_state) -> None:
        self._task_date = current_date
        self._task_state = copy.deepcopy(portfolio_state)
        self._prior = None

    def build_messages(self, current_date, screener_text, portfolio_state, proposed_allocations,
                       playbook_text=None, round_num=1, prior=None):
        """(messages, view): explain() on p and on equal weight, then render_messages."""
        check_harness(self.risk_harness)
        if not _is_int(round_num) or not 1 <= round_num <= self.max_rounds:
            raise ValueError(f"round_num must be in [1, {self.max_rounds}], got {round_num!r}")
        assets = list(self.risk_harness.universe.anon_universe)
        p = dict(proposed_allocations)
        state = _state_view(portfolio_state)
        ex_p = self.risk_harness.explain(p, current_date)
        ex_ew = self.risk_harness.explain({a: 100.0 / len(assets) for a in assets} | {"CASH": 0.0}, current_date)
        messages = render_messages(current_date, screener_text, state, p, ex_p, ex_ew, playbook_text,
                                   round_num, self.max_rounds, prior)
        nums = view_numbers(state, p, ex_p, ex_ew)
        rubric_view = {"est_vol_p": ex_p["est_vol"], "vol_binds_p": ex_p["vol_binds"],
                       "est_vol_ew": ex_ew["est_vol"], "vol_binds_ew": ex_ew["vol_binds"],
                       "breadth_ratio": ex_p["breadth_ratio"], "breadth_multiplier": ex_p["breadth_multiplier"],
                       "harness_cash_added_pp": nums["harness_cash_added_pp"],
                       "turnover_frac": nums["turnover_frac"], "fee_usd": nums["fee_usd"],
                       "h_ew": dict(ex_ew["executed"])}
        view = {"assets": assets, "p": p, "h_p": dict(ex_p["executed"]), "h_ew": dict(ex_ew["executed"]),
                "explain_p": ex_p, "explain_ew": ex_ew, "rubric_view": rubric_view}
        return messages, view

    def intra_task_review(self, current_date, screener_text, portfolio_status_text, proposed_allocations,
                          playbook_text=None, round_num=1, n_universe_stocks=None) -> dict:
        """Debater's signature. portfolio_status_text is ignored: holdings come
        from begin_task's state."""
        if n_universe_stocks:
            raise ValueError("RubricCritic takes no sizing context (--debater_sizing_context is refused)")
        if self._task_state is None or self._task_date != current_date:
            raise RuntimeError(f"RubricCritic.begin_task was not called for {current_date!r} "
                               f"(last task: {self._task_date!r}); wrap the decision function with "
                               f"critic_cal.with_task_context")
        prior = (self._prior if round_num > 1 and self._prior is not None
                 and self._prior["round"] == round_num - 1 else None)
        messages, view = self.build_messages(current_date, screener_text, self._task_state, proposed_allocations,
                                             playbook_text=playbook_text, round_num=round_num, prior=prior)
        messages_sha = messages_sha256(messages)
        reply = _agents.chat(self.model, messages, temperature=0.0, max_tokens=RUBRIC_MAX_TOKENS)
        parsed = parse_rubric(reply, view["assets"], memory_ids=shown_memory_ids(playbook_text))
        if not parsed["parse_ok"]:
            llm_client.note_unparsed("debater")
        dec = decide(parsed, self.tau)
        self._prior = {"round": round_num, "alloc": dict(view["p"]), "h_p": dict(view["h_p"]),
                       "deviation": parsed["deviation"], "deviation_raw": copy.deepcopy(parsed["deviation_raw"]),
                       "parse_ok": parsed["parse_ok"]}
        return {
            "verdict": dec["verdict"], "verdict_norm": dec["verdict_norm"], "parse_ok": parsed["parse_ok"],
            "direction": dec["direction"], "feedback": parsed["feedback"], "lessons": parsed["lessons"],
            "should_store": dec["store_signal"], "should_refine": dec["refine_signal"],
            "store_signal": dec["store_signal"], "refine_signal": dec["refine_signal"],
            "cites_memory": dec["cites_memory"], "cited_id": parsed["cited_id"],
            "rubric": {
                "version": RUBRIC_VERSION, "tau": self.tau, "scores": parsed["scores"], "total": dec["total"],
                "accept": dec["accept"], "parse_ok": parsed["parse_ok"], "parse_error": parsed["parse_error"],
                "deviation": parsed["deviation"], "deviation_raw": parsed["deviation_raw"],
                "evidence_rule_ok": parsed["evidence_rule_ok"], "store_llm": parsed["store_llm"],
                "refine_llm": parsed["refine_llm"], "store_signal": dec["store_signal"],
                "refine_signal": dec["refine_signal"], "cites_memory": dec["cites_memory"],
                "cited_id": parsed["cited_id"], "flags_missing": parsed["flags_missing"],
                "prior_round": prior["round"] if prior else None, "view": view["rubric_view"],
                "messages_sha256": messages_sha,
            },
        }


# --- CLI ------------------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m ace_harness.critic_cal",
                                     description="Calibrated rubric critic: tau-file check and template sha")
    sub = parser.add_subparsers(dest="cmd", required=True)
    check = sub.add_parser("check-tau", help="validate a tau.json (exit 0, or 1 with the reason on stderr)")
    check.add_argument("path")
    check.add_argument("--max_rounds", type=int, default=3)
    sha = sub.add_parser("template-sha", help='print "template_sha256: <hex>" for the prereg doc')
    sha.add_argument("--hex", action="store_true", help="print only the 64-hex digest")
    args = parser.parse_args(argv)
    if args.cmd == "template-sha":
        digest = template_sha256()
        print(digest if args.hex else f"template_sha256: {digest}")
        return 0
    try:
        rec = load_tau(args.path, max_rounds=args.max_rounds)
    except ValueError as exc:
        print(f"check-tau: {os.path.abspath(args.path)}: {exc}", file=sys.stderr)
        return 1
    print(f"ok tau={rec['tau']} tau_file={rec['tau_file']} tau_file_sha256={rec['tau_file_sha256']} "
          f"template_sha256={rec['template_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
