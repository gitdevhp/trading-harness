"""Step 0.5b: backtest of the final playbook bullets as machine rules.

    python3 -m research.step0.lesson_backtest --campaign C --out OUT

Writes OUT/0.5b_lesson_backtest.json and OUT/0.5b_lesson_backtest.md.

1. Every memory cell's final *_playbook.txt is read with
   ace_harness.memory.ExperienceMemory.load (format "[id] helpful=h harmful=k ::
   text" under "## SECTION" headings).
2. Each bullet's text is parsed into a rule where possible:
     conditions  field comparison threshold, field in {1M-Mom, 6M-Mom, 1M-Vol}
                 (e.g. "6M-Mom > 15%", "1M-Vol exceeds 35%", "negative 6M-Mom"),
                 or price above/below the 20d, 50d or 200d SMA
                 (e.g. "price above both 50d-SMA and 200d-SMA");
                 several conditions combine with AND (OR when the text says "or");
     direction   +1 for size up / overweight / increase / concentrate / justifies /
                 add, -1 for cut / reduce / underweight / avoid / trim / cap / limit
                 or for raising cash.
   A bullet is unparsed (and listed with the reason) when it states a
   universe-level condition (majority of assets, breadth, portfolio vol), compares
   two SMAs, mentions a screener field without a readable threshold, names both
   or neither direction, or has no screener condition.
3. Each parsed rule is evaluated on its own universe at every decision date of
   the snapshot where its fields are computable for every asset (enough
   history: 21 closes for 1M-Mom and 1M-Vol, 126 for 6M-Mom, 20/50/200 for the
   SMAs). Pre-sample: the engine's month-start dates before the campaign start
   (2023 in the 2024 snapshot), each held to the next month start; in-sample:
   the campaign's decision dates, held as the engine held them. The screener
   values are read from MarketUniverse.get_market_screener itself (the exact
   numbers the Solver saw, rounded to 2 decimals as printed), through the
   universe's information date.
   At each date: matched = assets meeting the conditions; excess = mean
   next-month return of the matched assets minus the universe equal-weight mean
   (pp), multiplied by the direction. Dates where no asset or every asset
   matches carry no cross-sectional contrast and are skipped. Mean and t over
   months (one observation per month, so the month-clustered CR1 t equals the
   usual t). A bullet "passes" a window when t > 2.
"""
import argparse
import datetime
import math
import re
import sys

import numpy as np

from ace_harness.memory import ExperienceMemory
from research.common import campaign as C
from research.step0 import ladder as L

CHECK_ID = "0.5b_lesson_backtest"
TITLE = "Per-bullet backtest of the final playbooks, pre-sample and in-sample"

# The decision rule is quoted from research/step0/gates.md (heading 0.5b_lesson_backtest)
# by research.step0.report.write_check.
PASS_T = 2.0
PASS_SHARE = 0.30

REQUIRED_CLOSES = {"1M-Mom": 21, "6M-Mom": 126, "1M-Vol": 21, "SMA20": 20, "SMA50": 50, "SMA200": 200}

# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

_I = re.IGNORECASE
FIELD_RES = {
    "1M-Mom": r"(?<![\d.])(?:1\s*-?\s*m(?:onth)?|one[- ]month)\s*-?\s*mom(?:entum)?",
    "6M-Mom": r"(?<![\d.])(?:6\s*-?\s*m(?:onth)?|six[- ]month)\s*-?\s*mom(?:entum)?",
    "1M-Vol": r"(?<![\d.])(?:1\s*-?\s*m(?:onth)?|one[- ]month)\s*-?\s*vol(?:atility)?",
}
_FIELD_ANY = re.compile("|".join(f"(?P<f{i}>{p})" for i, p in enumerate(FIELD_RES.values())), _I)
_FIELD_NAMES = list(FIELD_RES)
_CMP = [
    (r">=|=>|≥|\bat least\b|\bno less than\b", ">="),
    (r"<=|=<|≤|\bat most\b|\bno more than\b", "<="),
    (r">|\babove\b|\bover\b|\bexceed(?:s|ing|ed)?\b|\bgreater than\b|\bmore than\b|\bhigher than\b|\btops?\b", ">"),
    (r"<|\bbelow\b|\bunder\b|\bless than\b|\blower than\b|\bbeneath\b|\bunder\b", "<"),
]
_CMP_RE = "|".join(f"(?:{p})" for p, _ in _CMP)
_FILLER = r"(?:\s*\(\s*[^)]{0,20}\))?\s*(?:(?:is|are|was|were|both|of|at|stays|remains|reads|reading|value|level|still|has|been|" \
          r"reaches|reaching|rises|rising|falls|falling|drops|dropping|moves|sits|stands|runs|=|:)\s*){0,3}"
_NUM = r"(?P<num>[-+−]?\d+(?:\.\d+)?)\s*(?:%|pp\b|percent\b)?"
NUM_COND_RE = re.compile(rf"(?P<field>{_FIELD_ANY.pattern})\s*{_FILLER}(?P<cmp>{_CMP_RE})\s*{_NUM}", _I)
BETWEEN_RE = re.compile(rf"(?P<field>{_FIELD_ANY.pattern})\s*{_FILLER}between\s*(?P<lo>[-+−]?\d+(?:\.\d+)?)\s*%?\s*"
                        rf"(?:and|to|-)\s*(?P<hi>[-+−]?\d+(?:\.\d+)?)\s*%?", _I)
SIGN_BEFORE_RE = re.compile(rf"\b(?P<sign>negative|positive)\s+(?P<field>{_FIELD_ANY.pattern})", _I)
SIGN_AFTER_RE = re.compile(rf"(?P<field>{_FIELD_ANY.pattern})\s*{_FILLER}(?P<sign>negative|positive)\b", _I)
PAIR_SIGN_RE = re.compile(rf"(?P<a>{_FIELD_ANY.pattern.replace('?P<f', '?P<a')})\s+and\s+"
                          rf"(?P<b>{_FIELD_ANY.pattern.replace('?P<f', '?P<b')})\s*{_FILLER}(?P<sign>negative|positive)\b",
                          _I)
SMA_RE = re.compile(r"(?P<len>20|50|200)\s*-?\s*d(?:ay)?\s*-?\s*(?:simple moving average|moving average|SMA|MA)\b"
                    r"|\bSMA\s*-?\s*(?P<len2>20|50|200)\b", _I)
SIDE_RE = re.compile(r"\b(above|over|below|under|beneath)\b|(>=|<=|>|<)", _I)
SMA_PAIR_RE = re.compile(r"(?:20|50|200)\s*-?\s*d(?:ay)?\s*-?\s*(?:simple moving average|moving average|SMA|MA)\b"
                         r"\s*(?:(?:is|stays|remains|trades|trading|sits|holds|crosses|crossed|crossing|moves)\s+){0,2}"
                         r"(?:above|over|below|under|beneath|>=|<=|>|<)\s*(?:(?:its|the|their)\s+)?"
                         r"(?:20|50|200)\s*-?\s*d(?:ay)?\s*-?\s*(?:simple moving average|moving average|SMA|MA)\b", _I)
SMA_CROSS_RE = re.compile(rf"(?:{SMA_RE.pattern})\s*(?:(?:is|stays|remains|trades|trading|sits|holds|crosses|crossed|"
                          r"crossing|moves)\s+){0,2}$", _I)
MARKET_RE = re.compile(r"\b(majority|most (?:of the )?(?:assets|stocks|names|holdings)|breadth|half of (?:the )?"
                       r"(?:assets|universe|names)|share of (?:assets|the universe)|universe[- ]wide|market[- ]wide|"
                       r"across the universe|portfolio(?:-level| level)?\s+(?:vol|volatility|drawdown|return)|"
                       r"equal[- ]weight(?:ed)? (?:index|average|benchmark)|all assets|every asset|the market)\b", _I)
HOLDING_RE = re.compile(r"\b(?:allocated|weighted|held|holding|position(?:ed)?|weight)\s*(?:of|at|is)?\s*"
                        r"(?:>=|<=|>|<|≥|≤|above|below|over|under|at least|more than|less than)\s*\d", _I)
CASH_UP_RE = re.compile(r"\b(?:raise|raising|increase|increasing|add|adding|hold|holding|move|moving|shift|shifting|"
                        r"keep|keeping|build|building|boost|boosting|more|higher|park|parking|rotate|rotating)\b"
                        r"[^.;]{0,25}?\bcash\b|\bto cash\b|\bcash\s+(?:above|to|of|at)\b", _I)
CASH_DOWN_RE = re.compile(r"\b(?:reduce|reducing|lower|lowering|cut|cutting|deploy|deploying|minimi[sz]e|"
                          r"minimi[sz]ing)\b[^.;]{0,15}?\bcash\b", _I)
POS_RE = re.compile(r"\bsize[sd]?\s+(?:it\s+|them\s+|positions?\s+)?up\b|\bsizing\s+up\b|\bup-?siz\w*|\boverweight\w*|"
                    r"\bover-weight\w*|\bincreas\w*|\braise\s+(?:the\s+)?(?:allocation|weight|position|exposure|"
                    r"sizing)|\bconcentrat\w*|\bboost\w*|\badd(?:s|ing|ed)?\b|\blarger\b|\bbigger\b|"
                    r"\bhigher\s+(?:allocation|weight|position|sizing)|\bfavou?r\w*|\bjustif\w*|\bwarrant\w*|"
                    r"\btilt\w*\s+(?:toward|towards|into)|\blean\s+into|\bbuy\w*|\baccumulat\w*|\bscal\w*\s+up\b|"
                    r"\bmaximi[sz]\w*|\ballocate\s+more|\bmore\s+weight|\bride\b|\blet\s+(?:it|them|winners)\s+run",
                    _I)
NEG_RE = re.compile(r"\bcut\w*|\breduc\w*|\bunderweight\w*|\bunder-weight\w*|\bavoid\w*|\btrim\w*|"
                    r"\bcap(?:s|ped|ping)?\b|\blimit\w*|\blower(?:ing)?\s+(?:the\s+)?(?:allocation|weight|position|"
                    r"exposure|sizing)|\bdecreas\w*|\bexit\w*|\bsell\w*|\bscal\w*\s+(?:back|down)\b|\bde-?risk\w*|"
                    r"\bshrink\w*|\bsmaller\b|\bminimi[sz]\w*|\bexclud\w*|\bdrop\w*|\bstay\s+out|"
                    r"\bzero\s+(?:weight|allocation)|\bno more than\b|\bat most\b|\bdo not\s+(?:add|buy|increase|chase)|"
                    r"\bdon't\s+(?:add|buy|increase|chase)|\bhalve\w*|\blighten\w*|\bpare\w*|\bunwind\w*|"
                    r"\b(?:produced|produces|led to|leads to|caused|causes|resulted in|results in)\s+(?:\w+\s+)?"
                    r"(?:losses|underperformance|drawdowns?)", _I)


def _field_name(match_text):
    m = _FIELD_ANY.fullmatch(match_text.strip())
    if not m:
        for name, pat in FIELD_RES.items():
            if re.fullmatch(pat, match_text.strip(), _I):
                return name
        return None
    for i, name in enumerate(_FIELD_NAMES):
        if m.group(f"f{i}"):
            return name
    return None


def _op(text):
    t = text.strip().lower()
    for pat, op in _CMP:
        if re.fullmatch(pat, t, _I):
            return op
    return None


def _num(text):
    return float(text.replace("−", "-").replace("+", ""))


def parse_bullet(text):
    """(rule or None, reason). rule = {conditions: [{field, op, value} or
    {field: SMA20|SMA50|SMA200, op: 'above'|'below'}], combine: 'and'|'or',
    direction: +1|-1, holding_condition: bool}."""
    raw = str(text or "")
    if not raw.strip():
        return None, "empty"
    if MARKET_RE.search(raw):
        return None, "universe-level condition"
    conds, spans = [], []

    def taken(a, b):
        return any(a < e and s < b for s, e in spans)

    for m in BETWEEN_RE.finditer(raw):
        f = _field_name(m.group("field"))
        conds += [{"field": f, "op": ">=", "value": _num(m.group("lo"))},
                  {"field": f, "op": "<=", "value": _num(m.group("hi"))}]
        spans.append(m.span())
    for m in NUM_COND_RE.finditer(raw):
        if taken(*m.span()):
            continue
        conds.append({"field": _field_name(m.group("field")), "op": _op(m.group("cmp")), "value": _num(m.group("num"))})
        spans.append(m.span())
    for m in PAIR_SIGN_RE.finditer(raw):
        if taken(*m.span()):
            continue
        op = ">" if m.group("sign").lower() == "positive" else "<"
        for g in ("a", "b"):
            conds.append({"field": _field_name(m.group(g)), "op": op, "value": 0.0})
        spans.append(m.span())
    for rx in (SIGN_BEFORE_RE, SIGN_AFTER_RE):
        for m in rx.finditer(raw):
            if taken(*m.span()):
                continue
            conds.append({"field": _field_name(m.group("field")),
                          "op": ">" if m.group("sign").lower() == "positive" else "<", "value": 0.0})
            spans.append(m.span())
    # every field mention must belong to a parsed condition
    for m in _FIELD_ANY.finditer(raw):
        if not taken(*m.span()):
            return None, f"screener field without a readable threshold ({m.group(0)})"
    # price vs SMA (one above/below may govern several SMAs: "above both 50d-SMA and 200d-SMA")
    if SMA_PAIR_RE.search(raw):
        return None, "SMA compared with another SMA"
    side_spans = []
    for m in SMA_RE.finditer(raw):
        length = m.group("len") or m.group("len2")
        lo = max(0, m.start() - 60)
        side = None
        for sm in SIDE_RE.finditer(raw, lo, m.start()):
            if taken(*sm.span()):
                continue
            side = sm
        if side is None:
            return None, f"SMA mention without above/below ({m.group(0)})"
        if SMA_CROSS_RE.search(raw[max(0, side.start() - 40):side.start()]):
            return None, "SMA compared with another SMA"
        word = (side.group(1) or side.group(2)).lower()
        op = "above" if word in ("above", "over", ">", ">=") else "below"
        conds.append({"field": f"SMA{length}", "op": op})
        side_spans += [(side.start(), side.end()), m.span()]
    spans += side_spans
    if not conds:
        return None, "no screener condition"
    if any(c.get("field") is None or (c["field"] in FIELD_RES and c.get("op") is None) for c in conds):
        return None, "unreadable comparison"
    # combine
    order = sorted(spans)
    between = [raw[order[i][1]:order[i + 1][0]] for i in range(len(order) - 1)]
    combine = "or" if any(re.search(r"\bor\b", b, _I) for b in between) else "and"
    # direction, outside the condition spans
    rest = list(raw)
    for s, e in spans:
        for i in range(s, e):
            rest[i] = " "
    rest = "".join(rest)
    dirs = set()
    for rx, sign in ((CASH_UP_RE, -1), (CASH_DOWN_RE, +1)):
        for m in rx.finditer(rest):
            dirs.add(sign)
            rest = rest[:m.start()] + " " * (m.end() - m.start()) + rest[m.end():]
    if POS_RE.search(rest):
        dirs.add(+1)
    if NEG_RE.search(rest):
        dirs.add(-1)
    if len(dirs) != 1:
        return None, "both directions" if dirs else "no action direction"
    return {"conditions": conds, "combine": combine, "direction": dirs.pop(),
            "holding_condition": bool(HOLDING_RE.search(raw))}, "parsed"


# ---------------------------------------------------------------------------
# Screener fields
# ---------------------------------------------------------------------------

SCREENER_LINE_RE = re.compile(
    r"^(?P<asset>ASSET_[A-Z]+): Price=\$(?P<price>-?[\d.]+) \| 20d-SMA=\$(?P<sma20>-?[\d.]+) \| "
    r"50d-SMA=\$(?P<sma50>-?[\d.]+) \| 200d-SMA=\$(?P<sma200>-?[\d.]+) \| 1M-Mom=(?P<mom1>-?[\d.]+)% \| "
    r"6M-Mom=(?P<mom6>-?[\d.]+)% \| 1M-Vol=(?P<vol1>-?[\d.]+|nan)%$")


def screener_fields(universe, date):
    """{ticker: {Price, SMA20, SMA50, SMA200, 1M-Mom, 6M-Mom, 1M-Vol, n_closes}}
    from universe.get_market_screener(date) (values as printed)."""
    text = universe.get_market_screener(date)
    asof = universe.info_date(date) if hasattr(universe, "info_date") else date
    out = {}
    for line in text.splitlines():
        m = SCREENER_LINE_RE.match(line.strip())
        if not m:
            raise ValueError(f"unexpected screener line: {line!r}")
        a = m.group("asset")
        t = universe.reverse_map[a]
        out[t] = {"Price": float(m.group("price")), "SMA20": float(m.group("sma20")),
                  "SMA50": float(m.group("sma50")), "SMA200": float(m.group("sma200")),
                  "1M-Mom": float(m.group("mom1")), "6M-Mom": float(m.group("mom6")),
                  "1M-Vol": float(m.group("vol1")),
                  "n_closes": int(len(universe.data_cache[a].loc[:asof]))}
    return out


def _cond_true(c, f):
    if c["field"].startswith("SMA"):
        return f["Price"] > f[c["field"]] if c["op"] == "above" else f["Price"] < f[c["field"]]
    v, x = f[c["field"]], c["value"]
    if not math.isfinite(v):
        return False
    return {">": v > x, ">=": v >= x, "<": v < x, "<=": v <= x}[c["op"]]


def rule_matches(rule, fields):
    """Tickers meeting the rule's conditions."""
    out = []
    for t, f in fields.items():
        hits = [_cond_true(c, f) for c in rule["conditions"]]
        if (all(hits) if rule["combine"] == "and" else any(hits)):
            out.append(t)
    return out


def rule_computable(rule, fields):
    need = max(REQUIRED_CLOSES[c["field"]] for c in rule["conditions"])
    return min(f["n_closes"] for f in fields.values()) >= need


def _t_stat(y):
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n < 2:
        return None
    sd = float(y.std(ddof=1))
    if sd == 0:
        return math.copysign(math.inf, y.mean()) if y.mean() != 0 else 0.0
    return float(y.mean() / (sd / math.sqrt(n)))


class _Windows:
    """Per universe: dates, holding periods, screener fields and returns (ticker-keyed), cached."""

    def __init__(self, camp):
        self.camp = camp
        self._u, self._f, self._periods = {}, {}, {}

    def universe(self, cell):
        u = self.camp.universe(cell)
        if u is not None:
            self._u.setdefault(cell.universe, (u, self.camp.window(cell)))
        return u

    def periods(self, uni):
        if uni not in self._periods:
            u, (start, end) = self._u[uni]
            days = u.common_trading_days()
            starts = C.decision_dates_from_days(days)
            pre = [(d, C.next_date(starts, d)) for d in starts if d < start]
            pre = [(d0, d1) for d0, d1 in pre if d1 is not None and d1 <= days[-1]]
            self._periods[uni] = {"pre": pre, "in": C.holding_periods(u, start, end)}
        return self._periods[uni]

    def fields(self, uni, date):
        key = (uni, date)
        if key not in self._f:
            self._f[key] = screener_fields(self._u[uni][0], date)
        return self._f[key]

    def returns(self, uni, d0, d1):
        u = self._u[uni][0]
        r = self.camp.returns(u, d0, d1)
        return {u.reverse_map[a]: v for a, v in r.items()}


def backtest_rule(win, uni, rule):
    out = {}
    for name, periods in win.periods(uni).items():
        ys, months, n_skipped, n_not_computable = [], [], 0, 0
        for d0, d1 in periods:
            fields = win.fields(uni, d0)
            if not rule_computable(rule, fields):
                n_not_computable += 1
                continue
            matched = rule_matches(rule, fields)
            if not matched or len(matched) == len(fields):
                n_skipped += 1
                continue
            rets = win.returns(uni, d0, d1)
            ew = float(np.mean(list(rets.values())))
            ex = float(np.mean([rets[t] for t in matched])) - ew
            ys.append(rule["direction"] * ex * 100.0)
            months.append(L.month_of(d0))
        t = _t_stat(ys)
        out[name] = {"n_months": len(ys), "mean_pp": float(np.mean(ys)) if ys else None, "t": t,
                     "passes": bool(t is not None and t > PASS_T), "n_no_contrast": n_skipped,
                     "n_not_computable": n_not_computable, "months": months}
    return out


def run(campaign, out):
    camp = L.Campaign(campaign)
    win = _Windows(camp)
    bullets = []
    for cell in camp.cells:
        if cell.sysdir not in L.MEMORY_SYSDIRS:
            continue
        path = cell.files.get("playbook")
        if not path:
            camp.note(f"{cell.run}/{cell.universe}/{cell.sysdir}: no playbook file")
            continue
        mem = ExperienceMemory.load(path)
        u = win.universe(cell)
        for bid, b in mem.bullets.items():
            rule, reason = parse_bullet(b["content"])
            entry = {"cell": f"{cell.run}/{cell.universe}/{cell.sysdir}", "id": bid, "section": b["section"],
                     "helpful": b["helpful"], "harmful": b["harmful"], "text": b["content"], "parse": reason,
                     "rule": rule}
            if rule is not None and u is not None:
                entry["backtest"] = backtest_rule(win, cell.universe, rule)
                entry["passes_both"] = bool(entry["backtest"]["pre"]["passes"] and entry["backtest"]["in"]["passes"])
            elif rule is not None:
                entry["backtest"] = None
                entry["passes_both"] = False
            else:
                entry["passes_both"] = False
            bullets.append(entry)
    n = len(bullets)
    parsed = [b for b in bullets if b["rule"] is not None]
    tested = [b for b in parsed if b.get("backtest")]
    n_pass = sum(1 for b in bullets if b["passes_both"])

    def pooled(window):
        vals = [b["backtest"][window]["mean_pp"] for b in tested if b["backtest"][window]["mean_pp"] is not None]
        return {"n_bullets": len(vals), "mean_of_means_pp": float(np.mean(vals)) if vals else None,
                "share_t_gt_2": (float(np.mean([b["backtest"][window]["passes"] for b in tested]))
                                 if tested else None)}

    by_system = {}
    for b in bullets:
        s = b["cell"].split("/")[2]
        e = by_system.setdefault(s, {"n": 0, "parsed": 0, "passes_both": 0})
        e["n"] += 1
        e["parsed"] += int(b["rule"] is not None)
        e["passes_both"] += int(b["passes_both"])
    uniq = {}
    for b in tested:  # the same rule text often recurs across cells; count each (universe, rule) once
        key = (b["cell"].split("/")[1], repr(b["rule"]))
        uniq[key] = uniq.get(key, False) or b["passes_both"]
    unique_rules = {"n": len(uniq), "n_pass_both": int(sum(uniq.values())),
                    "share_pass_both": (sum(uniq.values()) / len(uniq)) if uniq else None}
    reasons = {}
    for b in bullets:
        if b["rule"] is None:
            reasons[b["parse"]] = reasons.get(b["parse"], 0) + 1
    share_all = n_pass / n if n else None
    share_parsed = n_pass / len(parsed) if parsed else None
    if not n:
        decision = "not applicable: no playbook bullets found"
    elif share_all >= PASS_SHARE:
        decision = ("the \"no new information\" diagnosis is wrong: shift emphasis to retrieval and governance "
                    "and say so")
    else:
        decision = "keep the \"no new information\" diagnosis (fewer than 30% of bullets pass in both windows)"
    if n and share_parsed is not None and (share_parsed >= PASS_SHARE) != (share_all >= PASS_SHARE):
        decision += (f" (note: with parsed bullets as the denominator the share is {share_parsed:.0%}, which "
                     "falls on the other side of 30%)")
    outcome = {"n_bullets": n, "n_parsed": len(parsed), "n_pass_both": n_pass,
               "share_pass_both_of_all_bullets": share_all, "share_pass_both_of_parsed_bullets": share_parsed,
               "pass": "t > 2 on the direction-signed excess return, in each window"}
    gate = {"rule": L.gate_rule(CHECK_ID), "outcome": outcome, "decision": decision}
    first = next(iter(win._u.values()), None)
    results = {"units": "pp per month, next-month return of matched assets minus the universe EW mean, signed by "
                        "the rule's direction",
               "parse_rate": len(parsed) / n if n else None, "n_bullets": n, "n_parsed": len(parsed),
               "n_backtested": len(tested), "unique_rules": unique_rules, "unparsed_reasons": reasons,
               "unparsed": [{"cell": b["cell"], "id": b["id"], "text": b["text"], "reason": b["parse"]}
                            for b in bullets if b["rule"] is None],
               "pooled": {"pre": pooled("pre"), "in": pooled("in")}, "by_system": by_system,
               "windows": ({u: {k: [p[0] for p in v] for k, v in win.periods(u).items()} for u in win._u}
                           if first else {}),
               "bullets": bullets, "missing": camp.missing, "campaign": camp.dir,
               "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    L.write_check(out, CHECK_ID, TITLE, outcome, decision, results, _markdown(gate, results))
    return {"check": CHECK_ID, "gate": gate, "results": results}


def _markdown(gate, res):
    f = L.fmt
    o = gate["outcome"]
    out = [f"Bullets: {res['n_bullets']}; parsed into rules: {res['n_parsed']} "
           f"({f((res['parse_rate'] or 0) * 100, 0)}%); backtested: {res['n_backtested']}.",
           f"Pass in both windows (t > 2): {o['n_pass_both']} = {f((o['share_pass_both_of_all_bullets'] or 0) * 100, 1)}% "
           f"of all bullets, {f((o['share_pass_both_of_parsed_bullets'] or 0) * 100, 1)}% of parsed bullets.",
           f"Distinct (universe, rule) pairs: {res['unique_rules']['n']}, of which {res['unique_rules']['n_pass_both']}"
           " pass in both windows.", "",
           "## Pooled over backtested bullets (signed excess, pp per month)"]
    out += L.md_table(["window", "bullets", "mean of means", "share t > 2"],
                      [[w, v["n_bullets"], f(v["mean_of_means_pp"]), f((v["share_t_gt_2"] or 0) * 100, 1) + "%"]
                       for w, v in res["pooled"].items()])
    out += ["", "## By system"]
    out += L.md_table(["system", "bullets", "parsed", "pass both"],
                      [[C.SYSDIRS[s].label, v["n"], v["parsed"], v["passes_both"]] for s, v in res["by_system"].items()])
    tested = [b for b in res["bullets"] if b.get("backtest")]
    tested.sort(key=lambda b: (b["backtest"]["in"]["t"] is None, -(b["backtest"]["in"]["t"] or 0.0)))
    out += ["", "## Top bullets by in-sample t (first 10)"]
    out += L.md_table(["cell", "id", "pre mean", "pre t", "in mean", "in t", "text"],
                      [[b["cell"], b["id"], f(b["backtest"]["pre"]["mean_pp"]), f(b["backtest"]["pre"]["t"]),
                        f(b["backtest"]["in"]["mean_pp"]), f(b["backtest"]["in"]["t"]), b["text"][:60]]
                       for b in tested[:10]])
    out += ["", "## Unparsed bullets (reasons)"]
    out += [f"- {k}: {v}" for k, v in sorted(res["unparsed_reasons"].items(), key=lambda kv: -kv[1])] or ["- none"]
    for b in res["unparsed"][:5]:
        out.append(f"  - {b['cell']} [{b['id']}] {b['text'][:70]} ({b['reason']})")
    if res["missing"]:
        out.append(f"Missing ({len(res['missing'])}): " + "; ".join(res["missing"][:4]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=TITLE)
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    res = run(args.campaign, args.out)
    print(f"[{CHECK_ID}] parse rate {res['results']['parse_rate']}; {res['gate']['decision']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
