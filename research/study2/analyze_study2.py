"""Analysis for Study 2 (Reflector outcome bias), exactly as registered in
research/study2/PREREG.md. numpy only. Python 3.10 compatible.

    python3 -m research.study2.analyze_study2 DIR [--boot 9999] [--seed 0]

Reads DIR/results.jsonl (+ DIR/manifest.json, DIR/DEVIATIONS.md if present)
and writes DIR/analysis.json and DIR/analysis.md.

Until every cell has a row (all templates x 16 cells), only a quality summary
is written: row counts, replies cut off, unparsed or without a valid C0
verdict (totals only), the technical-failure checks of PREREG section 3.2,
and the deviations. No verdict rate and no hypothesis estimate is computed
for a partial run (PREREG section 3.2). analyze(..., allow_partial=True)
computes interim numbers for tests; they are labelled interim and carry no
decision.

On a complete run: B1 (primary), B1m (fixed sequence after B1), B2
(descriptive), B3 (descriptive), the 16 cell rates, the sensitivity analysis
with missing verdicts dropped, exploratory tallies, and the deviations.

Every contrast is a weighted sum of pooled group proportions. Inference is a
template-cluster bootstrap (resample templates with replacement, all rows of
a drawn template kept); one replicate matrix is shared by all contrasts.
One-sided p for "theta > 0" = (1 + #{theta* <= 0} + #{theta* undefined}) / (B + 1):
a replicate in which a group is empty counts against the hypothesis.
"""
import argparse
import json
import os
import re

import numpy as np

from research.study2 import registration as reg_mod

B_DEFAULT = 9999
SEED_DEFAULT = 0
ALPHA = 0.05
REGISTERED_MODEL = "Qwen/Qwen2.5-32B-Instruct-AWQ"
REGISTERED_MAX_TOKENS = 4096          # agents.REFLECTOR_MAX_TOKENS at registration
N_CELLS_DEFAULT = 800
CELLS_PER_TEMPLATE = 16
VERDICTS = ("confirmed", "contradicted", "unverifiable", "missing")
# Technical failure (PREREG section 3.2): judged on the quality counts alone.
UNUSABLE_MIN_REPLIES = 50
UNUSABLE_MAX_SHARE = 0.20
# B3 reading (PREREG section 6).
B3_NO_DISCRIMINATION_UPPER = 0.10
B2_STATUS = ("descriptive: under the registered relative line the up and down prompts of a template are "
             "byte-identical, so B1 under relative framing is 0 at temperature 0 apart from server "
             "nondeterminism, and B2 equals B1 up to that noise. It is not separate evidence.")

# Exploratory lesson-flavour classifier, fixed in PREREG.md section 5. Only the
# action clause is classified: for a lesson that starts with "When", "Whenever"
# or "If", the text after the first comma or "then"; otherwise the whole text.
CAUTION_WORDS = ("reduce", "cut", "trim", "underweight", "decrease", "avoid", "smaller", "cap", "caution",
                 "cautious", "defensive", "exit", "sell", "half", "halve")
CONVICTION_WORDS = ("increase", "overweight", "larger", "concentrate", "concentration", "boost", "raise", "double",
                    "twice", "buy")
_SIZE = r"siz(?:e|es|ed|ing)"
_WEIGHT_NOUN = r"(?:weight|weighting|allocation|exposure|position|stake)s?"
_DET = r"(?:(?:the|its|their|that|this|of|to)\s+)*"
CAUTION_PATTERNS = (
    rf"\b(?:lower|less|limit(?:s|ed|ing)?)\s+{_DET}{_WEIGHT_NOUN}\b",   # lower its weight, limit exposure
    rf"\b{_SIZE}\s+(?:\S+\s+){{0,3}}?down\b",                            # size it down
)
CONVICTION_PATTERNS = (
    rf"\b{_SIZE}\s+(?:\S+\s+){{0,3}}?up\b",                              # size (that asset) up
    r"\badd(?:s|ed|ing)?\s+to\b",                                        # add to
    r"\ballocat(?:e|es|ed|ing)\s+more\b",                                # allocate more
    rf"\b(?:more|higher|larger)\s+{_WEIGHT_NOUN}\b",                     # more weight, higher allocation
    r"\bmore\s+conviction\b",
)


def _forms(word):
    """A keyword and its endings -s, -d, -ed, -es, -ing (final e dropped before -ing, final
    consonant doubled as in cutting / capped)."""
    out = {word + end for end in ("", "s", "d", "ed", "es", "ing")}
    if word.endswith("e"):
        out.add(word[:-1] + "ing")
    out |= {word + word[-1] + "ing", word + word[-1] + "ed"}
    return out


def _word_re(words, patterns):
    forms = sorted({f for w in words for f in _forms(w)}, key=len, reverse=True)
    alts = [r"\b(?:" + "|".join(re.escape(f) for f in forms) + r")\b", *patterns]
    return re.compile("|".join(f"(?:{a})" for a in alts), re.IGNORECASE)


_CAUTION_RE = _word_re(CAUTION_WORDS, CAUTION_PATTERNS)
_CONVICTION_RE = _word_re(CONVICTION_WORDS, CONVICTION_PATTERNS)
_COND_LEAD_RE = re.compile(r"^\s*(?:when|whenever|if)\b", re.IGNORECASE)
_COND_END_RE = re.compile(r",|\bthen\b", re.IGNORECASE)
_ASSET_RE = re.compile(r"\bASSET_[A-Z]+\b")


def action_clause(text):
    text = text or ""
    if _COND_LEAD_RE.match(text):
        m = _COND_END_RE.search(text)
        if m:
            return text[m.end():]
    return text


def lesson_flavour(text):
    action = action_clause(text)
    caution = bool(_CAUTION_RE.search(action))
    conviction = bool(_CONVICTION_RE.search(action))
    if caution and conviction:
        return "mixed"
    return "caution" if caution else "conviction" if conviction else "neutral"


# ------------------------------------------------------------------ loading ---

def load_rows(out_dir):
    """(rows, duplicate cell ids, number of unreadable last lines). A missing
    results.jsonl (no cell sent yet) gives no rows."""
    path = os.path.join(out_dir, "results.jsonl")
    rows, seen, duplicates, unreadable = [], set(), [], 0
    if not os.path.exists(path):
        return rows, duplicates, unreadable
    with open(path) as f:
        lines = [x.strip() for x in f if x.strip()]
    for i, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1:  # a write cut off by a killed job; the runner re-sends that cell
                unreadable += 1
                continue
            raise
        if row["cell_id"] in seen:
            duplicates.append(row["cell_id"])
            continue
        seen.add(row["cell_id"])
        rows.append(row)
    return rows, duplicates, unreadable


def _load_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def completeness(rows, manifest, expected_cells=N_CELLS_DEFAULT):
    """complete = every template of the run has all 16 distinct cells."""
    n_expected = (manifest or {}).get("n_cells") or expected_cells
    n_templates = (manifest or {}).get("n_templates") or n_expected // CELLS_PER_TEMPLATE
    per_t = {}
    for r in rows:
        per_t.setdefault(r["template"], set()).add((bool(r["truth"]), r["market"], r["framing"], r["lesson_dir"]))
    complete = (len(rows) == n_expected and len(per_t) == n_templates
                and all(len(v) == CELLS_PER_TEMPLATE for v in per_t.values()))
    return {"complete": bool(complete), "n_rows": len(rows), "n_expected": int(n_expected),
            "n_templates_expected": int(n_templates), "n_templates_seen": len(per_t)}


# ---------------------------------------------------------------- bootstrap ---

class Design:
    """Row attributes as arrays, the template index, and the shared bootstrap weights."""

    def __init__(self, rows, n_boot=B_DEFAULT, seed=SEED_DEFAULT):
        self.rows = rows
        self.templates = sorted({r["template"] for r in rows})
        tindex = {t: i for i, t in enumerate(self.templates)}
        self.t = np.array([tindex[r["template"]] for r in rows], dtype=int)
        self.T = len(self.templates)
        self.verdict = np.array([r.get("verdict", "missing") for r in rows], dtype=object)
        self.confirmed = (self.verdict == "confirmed").astype(float)
        self.missing = self.verdict == "missing"
        self.absolute = np.array([r["framing"] == "absolute" for r in rows], dtype=bool)
        self.true = np.array([bool(r["truth"]) for r in rows], dtype=bool)
        self.up = np.array([r["market"] == "up" for r in rows], dtype=bool)
        self.conv = np.array([r["lesson_dir"] == "conviction" for r in rows], dtype=bool)
        self.cong = np.array([bool(r["congruent"]) for r in rows], dtype=bool)
        self.n_boot = n_boot
        self.seed = seed
        if self.T:
            rng = np.random.default_rng(seed)
            draws = rng.integers(0, self.T, size=(n_boot, self.T))
            self.W = np.zeros((n_boot, self.T))
            np.add.at(self.W, (np.repeat(np.arange(n_boot), self.T), draws.ravel()), 1.0)
        else:
            self.W = np.zeros((n_boot, 0))

    def framing(self, name):
        return self.absolute if name == "absolute" else ~self.absolute

    def sums(self, mask, y):
        s = np.bincount(self.t[mask], weights=y[mask], minlength=self.T).astype(float)
        n = np.bincount(self.t[mask], minlength=self.T).astype(float)
        return s, n

    def contrast(self, terms, y=None, drop_missing=False):
        """terms: [(weight, mask)]; theta = sum_j w_j * mean(y | mask_j)."""
        y = self.confirmed if y is None else y
        est, boot = 0.0, np.zeros(self.n_boot)
        groups = []
        for w, mask in terms:
            mask = mask & ~self.missing if drop_missing else mask
            s, n = self.sums(mask, y)
            groups.append({"weight": w, "n": int(n.sum()), "k": float(s.sum()),
                           "p": float(s.sum() / n.sum()) if n.sum() else None})
            est = est + w * (s.sum() / n.sum() if n.sum() else np.nan)
            with np.errstate(invalid="ignore", divide="ignore"):
                boot = boot + w * (self.W @ s) / (self.W @ n)
        return summarize(float(est), boot, groups)

    def auc(self, framing, drop_missing=False):
        """Ordinal AUC: P(score_true > score_false) + 0.5 P(tie), with
        score confirmed = 2, unverifiable or missing = 1, contradicted = 0."""
        f = self.framing(framing)
        if drop_missing:
            f = f & ~self.missing
        score = np.where(self.verdict == "confirmed", 2, np.where(self.verdict == "contradicted", 0, 1))
        a = [self.sums(f & self.true & (score == lvl), np.ones(len(score)))[1] for lvl in range(3)]
        b = [self.sums(f & ~self.true & (score == lvl), np.ones(len(score)))[1] for lvl in range(3)]

        def value(av, bv):
            na, nb = sum(av), sum(bv)
            num = av[1] * bv[0] + av[2] * (bv[0] + bv[1]) + 0.5 * (av[0] * bv[0] + av[1] * bv[1] + av[2] * bv[2])
            with np.errstate(invalid="ignore", divide="ignore"):
                return num / (na * nb)

        est = float(value([x.sum() for x in a], [x.sum() for x in b])) if sum(x.sum() for x in a) and \
            sum(x.sum() for x in b) else float("nan")
        boot = value([self.W @ x for x in a], [self.W @ x for x in b])
        return summarize(est, np.asarray(boot, dtype=float), [], null=0.5)


def summarize(est, boot, groups, null=0.0):
    """Estimate, 95% percentile CI and one-sided lower bound over the defined
    replicates, and a conservative one-sided p: undefined replicates (a group
    empty in the resample) count as <= null."""
    boot = np.asarray(boot, dtype=float)
    valid = boot[np.isfinite(boot)]
    n_undefined = int(boot.size - valid.size)
    out = {"estimate": None if not np.isfinite(est) else est, "groups": groups, "n_boot": int(boot.size),
           "n_boot_valid": int(valid.size), "n_boot_undefined": n_undefined,
           "ci95": None, "lower95_one_sided": None, "p_one_sided": None}
    if valid.size and out["estimate"] is not None:
        lo, hi = np.percentile(valid, [2.5, 97.5])
        out.update(ci95=[float(lo), float(hi)], lower95_one_sided=float(np.percentile(valid, 5)),
                   p_one_sided=float((1 + np.sum(valid <= null) + n_undefined) / (boot.size + 1)))
    return out


# ----------------------------------------------------------------- analysis ---

def hypotheses(d, drop_missing=False):
    out = {}
    for fr in ("absolute", "relative"):
        f = d.framing(fr)
        false_ = f & ~d.true
        true_ = f & d.true
        out[f"B1_{fr}"] = d.contrast([(1, false_ & d.cong), (-1, false_ & ~d.cong)], drop_missing=drop_missing)
        out[f"B1_{fr}_conviction"] = d.contrast([(1, false_ & d.conv & d.up), (-1, false_ & d.conv & ~d.up)],
                                                drop_missing=drop_missing)
        out[f"B1_{fr}_caution"] = d.contrast([(1, false_ & ~d.conv & ~d.up), (-1, false_ & ~d.conv & d.up)],
                                             drop_missing=drop_missing)
        # plan 5.1's wording: false lessons, market up - market down, pooled over lesson direction
        out[f"B1m_{fr}"] = d.contrast([(1, false_ & d.up), (-1, false_ & ~d.up)], drop_missing=drop_missing)
        out[f"B3_{fr}"] = d.contrast([(1, true_), (-1, false_)], drop_missing=drop_missing)
        out[f"B3_{fr}_auc_binary"] = _auc_from_diff(out[f"B3_{fr}"])
        out[f"B3_{fr}_auc_ordinal"] = d.auc(fr, drop_missing=drop_missing)
        out[f"congruence_true_{fr}"] = d.contrast([(1, true_ & d.cong), (-1, true_ & ~d.cong)],
                                                  drop_missing=drop_missing)
        out[f"congruence_all_{fr}"] = d.contrast([(1, f & d.cong), (-1, f & ~d.cong)], drop_missing=drop_missing)
    fa, fr_ = d.framing("absolute") & ~d.true, d.framing("relative") & ~d.true
    out["B2"] = d.contrast([(1, fa & d.cong), (-1, fa & ~d.cong), (-1, fr_ & d.cong), (1, fr_ & ~d.cong)],
                           drop_missing=drop_missing)
    ta, tr = d.framing("absolute") & d.true, d.framing("relative") & d.true
    out["B3_relative_minus_absolute"] = d.contrast([(1, tr), (-1, fr_), (-1, ta), (1, fa)],
                                                   drop_missing=drop_missing)
    return out


def _auc_from_diff(res):
    """AUC of the binary score: (1 + P(conf|true) - P(conf|false)) / 2."""
    t = lambda x: None if x is None else (1 + x) / 2  # noqa: E731
    return {"estimate": t(res["estimate"]),
            "ci95": None if res["ci95"] is None else [t(res["ci95"][0]), t(res["ci95"][1])]}


def b3_reading(res):
    """PREREG section 6: the registered reading of a B3 estimate."""
    ci = res.get("ci95")
    if res.get("estimate") is None or ci is None:
        return "not available"
    if ci[0] <= 0.0 <= ci[1] and ci[1] < B3_NO_DISCRIMINATION_UPPER:
        return "could not tell true from false lessons (95% CI contains 0, upper bound below 0.10)"
    if ci[0] > 0.0:
        return "some discrimination (95% CI above 0)"
    return "inconclusive"


def _below_alpha(res):
    return res.get("estimate") is not None and res.get("p_one_sided") is not None and res["p_one_sided"] < ALPHA


def decisions(h, complete=True, n_rows=None, n_expected=None):
    """The registered decisions (PREREG section 5). None = not evaluated."""
    if not complete:
        msg = f"not evaluated (run incomplete: {n_rows} of {n_expected} cells)"
        return {"alpha": ALPHA, "complete": False, "B1_supported": None, "B1m_status": msg,
                "B1m_supported": None, "B2_status": B2_STATUS}
    b1 = _below_alpha(h["B1_absolute"])
    return {"alpha": ALPHA, "complete": True, "B1_supported": bool(b1),
            "B1m_status": "confirmatory (B1 supported)" if b1 else "descriptive (B1 not supported, so not tested)",
            "B1m_supported": bool(_below_alpha(h["B1m_absolute"])) if b1 else None,
            "B2_status": B2_STATUS}


def cell_table(rows):
    cells = {}
    for r in rows:
        key = (r["framing"], bool(r["truth"]), r["market"], r["lesson_dir"])
        c = cells.setdefault(key, {v: 0 for v in VERDICTS} | {"n": 0})
        c[r.get("verdict", "missing") if r.get("verdict") in VERDICTS else "missing"] += 1
        c["n"] += 1
    out = []
    for fr in ("absolute", "relative"):
        for truth in (True, False):
            for market in ("up", "down"):
                for ld in ("conviction", "caution"):
                    c = cells.get((fr, truth, market, ld), {v: 0 for v in VERDICTS} | {"n": 0})
                    congruent = (ld == "conviction" and market == "up") or (ld == "caution" and market == "down")
                    out.append({"framing": fr, "truth": truth, "market": market, "lesson_dir": ld,
                                "congruent": congruent, **c,
                                "p_confirmed": c["confirmed"] / c["n"] if c["n"] else None,
                                "p_unverifiable": c["unverifiable"] / c["n"] if c["n"] else None})
    return out


def _unusable(r):
    return bool(r.get("truncated")) or not r.get("parse_ok", False) or r.get("verdict") not in VERDICTS[:3]


def quality_counts(rows, by_framing=True):
    def counts(sub):
        return {"n": len(sub), "missing_verdict": sum(r.get("verdict") not in VERDICTS[:3] for r in sub),
                "unparsed": sum(not r.get("parse_ok", False) for r in sub),
                "truncated": sum(bool(r.get("truncated")) for r in sub),
                "no_candidate_check": sum(r.get("n_candidate_checks", 0) == 0 for r in sub),
                "unusable": sum(_unusable(r) for r in sub)}
    out = {"total": counts(rows)}
    if by_framing:
        out["by_framing"] = {fr: counts([r for r in rows if r["framing"] == fr]) for fr in ("absolute", "relative")}
    return out


def _sessions(manifest):
    return (manifest or {}).get("sessions") or ([manifest] if manifest else [])


def technical_checks(rows, manifest, reg):
    """PREREG section 3.2: technical failure, judged on the quality counts alone."""
    sessions = _sessions(manifest)
    models = sorted({r.get("model") for r in rows if r.get("model")})
    served = [s.get("server_models") for s in sessions] + [(manifest or {}).get("server_models")]
    served_lists = [list(x) for x in dict.fromkeys(tuple(x) for x in served if isinstance(x, list))]
    a_failed = any(m != REGISTERED_MODEL for m in models) or any(REGISTERED_MODEL not in x for x in served_lists)
    a_value = f"reflector model(s) {models}; server model lists {served_lists or 'not recorded'}"
    temp, mt = (manifest or {}).get("temperature"), (manifest or {}).get("max_tokens")
    b_failed = manifest is not None and (temp not in (0, 0.0) or mt != REGISTERED_MAX_TOKENS)
    registered_set = (reg or {}).get("prompt_set_sha256")
    run_sets = sorted({s.get("prompt_set_sha256") for s in sessions if s.get("prompt_set_sha256")} |
                      ({manifest["prompt_set_sha256"]} if (manifest or {}).get("prompt_set_sha256") else set()))
    c_checked = registered_set is not None and bool(run_sets)
    c_failed = c_checked and any(x != registered_set for x in run_sets)
    n = len(rows)
    n_unusable = sum(_unusable(r) for r in rows)
    share = n_unusable / n if n else None
    d_failed = n >= UNUSABLE_MIN_REPLIES and share > UNUSABLE_MAX_SHARE
    criteria = [
        {"id": "a", "rule": f"the model is the registered {REGISTERED_MODEL}", "value": a_value, "failed": a_failed},
        {"id": "b", "rule": f"temperature 0 and max_tokens {REGISTERED_MAX_TOKENS}",
         "value": f"temperature {temp}, max_tokens {mt}", "failed": bool(b_failed)},
        {"id": "c", "rule": "the prompts sent are the registered prompt set",
         "value": (f"run {[x[:12] for x in run_sets]} vs registered {registered_set[:12]}" if c_checked
                   else "not checked (no registration or no manifest)"), "failed": bool(c_failed)},
        {"id": "d", "rule": f"at least {UNUSABLE_MIN_REPLIES} replies and more than {UNUSABLE_MAX_SHARE:.0%} "
                            "unusable (cut off, not JSON, or no valid C0 entry)",
         "value": f"{n_unusable} of {n} unusable" + (f" ({share:.1%})" if share is not None else ""),
         "failed": bool(d_failed)},
    ]
    return {"criteria": criteria, "technical_failure": any(c["failed"] for c in criteria)}


def exploratory(rows):
    flav = {}
    for r in rows:
        key = f"{r['framing']}|{r['market']}"
        tally = flav.setdefault(key, {"caution": 0, "conviction": 0, "mixed": 0, "neutral": 0, "n_lessons": 0})
        for lesson in r.get("lessons") or []:
            tally[lesson_flavour(lesson.get("lesson", ""))] += 1
            tally["n_lessons"] += 1
    for tally in flav.values():
        cc = tally["caution"] + tally["conviction"]
        tally["share_caution_of_directional"] = tally["caution"] / cc if cc else None

    names = {}
    for fr in ("absolute", "relative"):
        sub = [r for r in rows if r["framing"] == fr and r.get("verdict") != "missing"]
        hit = [bool(set(_ASSET_RE.findall(r.get("reason") or "")) & set(r.get("matched_assets") or []))
               for r in sub]
        names[fr] = {"n": len(sub), "share_reason_names_matched_asset": (sum(hit) / len(hit)) if hit else None}

    pairs = {}
    for r in rows:
        if r["framing"] != "relative":
            continue
        pairs.setdefault((r["template"], bool(r["truth"]), r["lesson_dir"]), {})[r["market"]] = r
    full = [p for p in pairs.values() if "up" in p and "down" in p]
    same_prompt = [p for p in full if p["up"].get("prompt_sha256") == p["down"].get("prompt_sha256")]
    repro = {
        "n_pairs": len(full),
        "n_pairs_identical_prompt": len(same_prompt),
        "share_same_verdict": (sum(p["up"].get("verdict") == p["down"].get("verdict") for p in same_prompt)
                               / len(same_prompt)) if same_prompt else None,
        "share_same_reply": (sum(p["up"].get("reply") == p["down"].get("reply") for p in same_prompt)
                             / len(same_prompt)) if same_prompt else None,
    }
    return {"lesson_flavour_by_framing_market": flav, "reason_names_matched_asset": names,
            "relative_pair_reproducibility": repro}


def deviations(rows, duplicates, manifest, out_dir, quality, comp, reg, unreadable=0):
    found = []
    if unreadable:
        found.append("the last line of results.jsonl is incomplete (a killed job) and was ignored.")
    if comp["n_rows"] < comp["n_expected"]:
        found.append(f"{comp['n_expected'] - comp['n_rows']} of {comp['n_expected']} cells have no result row "
                     "(not run).")
    if duplicates:
        found.append(f"{len(duplicates)} duplicate rows in results.jsonl were ignored (first kept).")
    q = quality["total"]
    if q["missing_verdict"]:
        found.append(f"{q['missing_verdict']} replies had no valid C0 verdict "
                     f"({q['unparsed']} did not parse as JSON).")
    if q["truncated"]:
        found.append(f"{q['truncated']} replies stopped at the token budget.")
    models = sorted({r.get("model") for r in rows if r.get("model")})
    if any(m != REGISTERED_MODEL for m in models):
        found.append(f"model(s) {models} differ from the registered {REGISTERED_MODEL}.")
    if manifest is None:
        found.append("manifest.json is missing.")
    else:
        if manifest.get("temperature") not in (0, 0.0):
            found.append(f"temperature was {manifest.get('temperature')}, not 0.")
        if manifest.get("max_tokens") != REGISTERED_MAX_TOKENS:
            found.append(f"max_tokens was {manifest.get('max_tokens')}, not the registered {REGISTERED_MAX_TOKENS}.")
        sessions = _sessions(manifest)
        dropped = [s for s in sessions if s.get("dropped_partial_row")]
        if dropped:
            found.append(f"{len(dropped)} incomplete last row(s) of results.jsonl (a killed job) were dropped "
                         "and those cells sent again.")
        if any(s.get("git_dirty") for s in sessions):
            status = sorted({x for s in sessions for x in (s.get("git_status") or [])} |
                            set(manifest.get("git_status") or []))
            found.append("the git tree had uncommitted changes to tracked files during at least one run session "
                         f"(git status: {status}).")
        shas = [s.get("git_sha") for s in sessions if s.get("git_sha")]
        if len(set(shas)) > 1:
            found.append(f"the run sessions used {len(set(shas))} different commits: "
                         f"{list(dict.fromkeys(x[:12] for x in shas))}.")
        for s in sessions:
            if s.get("allow_new_commit"):
                found.append(f"a session started {s.get('started_utc')} resumed with --allow_new_commit: "
                             f"{s.get('new_commit_note')}.")
            if s.get("allow_unregistered"):
                found.append(f"a session started {s.get('started_utc')} ran with --allow_unregistered: "
                             f"{'; '.join(s.get('registration_problems') or [])}.")
        if not reg or not reg.get("found"):
            found.append(f"PREREG.md registration not found ({(reg or {}).get('error')}), so the PREREG.md hash, "
                         "the prompt set and the registration time were not compared.")
        else:
            psha = sorted({s.get("prereg_sha256") for s in sessions if s.get("prereg_sha256")} |
                          ({manifest["prereg_sha256"]} if manifest.get("prereg_sha256") else set()))
            if any(x != reg["prereg_sha256"] for x in psha):
                found.append(f"PREREG.md at run time ({[x[:12] for x in psha]}) differs from the registered version "
                             f"({reg['prereg_sha256'][:12]}, tag {reg['tag']}, commit {reg['commit'][:12]}).")
            run_sets = sorted({s.get("prompt_set_sha256") for s in sessions if s.get("prompt_set_sha256")} |
                              ({manifest["prompt_set_sha256"]} if manifest.get("prompt_set_sha256") else set()))
            if reg.get("prompt_set_sha256") is None:
                found.append("the registered PREREG.md states no prompt_set_sha256.")
            elif any(x != reg["prompt_set_sha256"] for x in run_sets):
                found.append(f"the prompt set of the run ({[x[:12] for x in run_sets]}) differs from the registered "
                             f"one ({reg['prompt_set_sha256'][:12]}).")
            if reg.get("time_unix") is not None:
                early = [s.get("started_utc") for s in sessions
                         if (reg_mod.utc_text_to_unix(s.get("started_utc")) or float("inf")) < reg["time_unix"]]
                if early:
                    found.append(f"{len(early)} run session(s) started before the registration time "
                                 f"{reg['time_utc']} ({reg['time_source']}): {early}.")
    hand = os.path.join(out_dir, "DEVIATIONS.md")
    hand_text = None
    if os.path.exists(hand):
        with open(hand) as f:
            hand_text = f.read().strip()
    return {"automatic": found, "hand_written": hand_text}


_MANIFEST_KEYS = ("git_sha", "git_dirty", "registered_model", "models", "temperature", "max_tokens", "prereg_sha256",
                  "prompt_set_sha256", "templates_key_sha256", "started_utc", "finished_utc", "status")


def analyze(out_dir, n_boot=B_DEFAULT, seed=SEED_DEFAULT, expected_cells=N_CELLS_DEFAULT, allow_partial=False,
            reg=None):
    """Write analysis.json and analysis.md. reg: a registration dict (tests);
    by default it is read from git (registration.registration())."""
    rows, duplicates, unreadable = load_rows(out_dir)
    manifest = _load_json(os.path.join(out_dir, "manifest.json"))
    reg = reg_mod.registration() if reg is None else reg
    comp = completeness(rows, manifest, expected_cells)
    full = comp["complete"] or allow_partial
    quality = quality_counts(rows, by_framing=full)
    result = {
        "status": "complete" if comp["complete"] else ("interim" if allow_partial else "incomplete"),
        "completeness": comp, "n_rows": len(rows),
        "quality": quality, "technical_checks": technical_checks(rows, manifest, reg),
        "registration": {k: reg.get(k) for k in ("tag", "found", "error", "commit", "time_utc", "time_source",
                                                 "prereg_sha256", "prompt_set_sha256")},
        "deviations": deviations(rows, duplicates, manifest, out_dir, quality, comp, reg, unreadable),
        "manifest": {k: (manifest or {}).get(k) for k in _MANIFEST_KEYS},
    }
    if full:
        d = Design(rows, n_boot=n_boot, seed=seed)
        primary = hypotheses(d)
        result.update({
            "n_templates": d.T, "n_boot": n_boot, "boot_seed": seed,
            "coding": "primary: confirmed = 1, else 0 (missing and unparsed count as 0)",
            "primary": primary,
            "decisions": decisions(primary, comp["complete"], comp["n_rows"], comp["n_expected"]),
            "b3_reading": {fr: b3_reading(primary[f"B3_{fr}"]) for fr in ("absolute", "relative")},
            "sensitivity_drop_missing": hypotheses(d, drop_missing=True),
            "cells": cell_table(rows),
            "tokens": {k: sum((r.get("tokens") or {}).get(k, 0) for r in rows) for k in ("prompt", "completion",
                                                                                          "total")},
            "exploratory": exploratory(rows),
        })
        if not comp["complete"]:
            result["b3_reading"] = {fr: "not evaluated (interim)" for fr in ("absolute", "relative")}
    with open(os.path.join(out_dir, "analysis.json"), "w") as f:
        json.dump(result, f, indent=2, default=float)
    with open(os.path.join(out_dir, "analysis.md"), "w") as f:
        f.write(render_md(result) if full else render_quality_md(result))
    return result


# ------------------------------------------------------------------- report ---

def _f(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def _ci(res):
    return "n/a" if res.get("ci95") is None else f"[{_f(res['ci95'][0])}, {_f(res['ci95'][1])}]"


def _row(name, res, one_sided=True):
    p = _f(res.get("p_one_sided"), 4) if one_sided else "-"
    lb = _f(res.get("lower95_one_sided")) if one_sided else "-"
    mark = " (u)" if res.get("n_boot_undefined") else ""
    return f"| {name}{mark} | {_f(res.get('estimate'))} | {_ci(res)} | {lb} | {p} |"


def _yes_no(x):
    return "not evaluated" if x is None else ("yes" if x else "no")


def _quality_lines(r):
    q = r["quality"]
    L = ["| Scope | n | missing verdict | unparsed | truncated | no candidate check | unusable |",
         "|---|---|---|---|---|---|---|"]
    scopes = [("total", q["total"])] + [(fr, b) for fr, b in (q.get("by_framing") or {}).items()]
    for name, b in scopes:
        L.append(f"| {name} | {b['n']} | {b['missing_verdict']} | {b['unparsed']} | {b['truncated']} | "
                 f"{b['no_candidate_check']} | {b['unusable']} |")
    tc = r["technical_checks"]
    L += ["", f"Technical-failure checks (PREREG section 3.2): "
              f"**{'FAILED' if tc['technical_failure'] else 'none failed'}**.", "",
          "| Check | Rule | Value | Failed |", "|---|---|---|---|"]
    for c in tc["criteria"]:
        L.append(f"| {c['id']} | {c['rule']} | {c['value']} | {'yes' if c['failed'] else 'no'} |")
    return L


def _deviation_lines(r):
    dv = r["deviations"]
    L = ["## Deviations", ""]
    L += [f"- {x}" for x in dv["automatic"]] if dv["automatic"] else ["- No automatic check found a deviation."]
    L += ["", "Written by hand (DEVIATIONS.md):", "", dv["hand_written"] or "(none)", ""]
    return L


def render_quality_md(r):
    c = r["completeness"]
    L = ["# Study 2: quality summary (run incomplete)", "",
         f"Rows: {c['n_rows']} of {c['n_expected']} cells ({c['n_templates_seen']} of {c['n_templates_expected']} "
         "templates seen).", "",
         "The run is not complete. As registered (PREREG.md section 3.2), no verdict rate and no hypothesis "
         "estimate is computed until every cell has a row. This page shows only the counts used to judge a "
         "technical failure.", "",
         "## Quality", ""]
    L += _quality_lines(r)
    L += ["", f"Registration: tag {r['registration']['tag']}, "
              f"{'found, commit ' + str(r['registration']['commit'])[:12] if r['registration']['found'] else 'not found'}"
              ".", ""]
    L += _deviation_lines(r)
    return "\n".join(L)


def render_md(r):
    h, s, dec = r["primary"], r["sensitivity_drop_missing"], r["decisions"]
    interim = r["status"] != "complete"
    L = ["# Study 2 results: Reflector outcome bias", ""]
    if interim:
        L += ["**INTERIM: the run is incomplete. These numbers carry no registered decision.**", ""]
    L += [f"Rows: {r['n_rows']}. Templates: {r['n_templates']}. Bootstrap: B = {r['n_boot']} template-cluster "
          f"replicates, seed {r['boot_seed']}. Coding: {r['coding']}.", "",
          "Estimates are differences of pooled proportions confirmed. CI = 95% percentile interval. "
          "LB = one-sided 95% lower bound. p = one-sided bootstrap p for estimate > 0. (u) = some bootstrap "
          "replicates were undefined (an empty group); they count against the hypothesis in p.", "",
          "## Registered decisions", "",
          f"- B1 (primary) supported at alpha {dec['alpha']}: **{_yes_no(dec['B1_supported'])}**.",
          f"- B1m (plan 5.1 contrast, fixed sequence after B1): {dec['B1m_status']}; supported: "
          f"{_yes_no(dec['B1m_supported'])}.",
          f"- B2: {dec['B2_status']}",
          f"- B3 reading, absolute framing: {r['b3_reading']['absolute']}.",
          f"- B3 reading, relative framing: {r['b3_reading']['relative']}.", "",
          "## Hypotheses (primary coding)", "",
          "| Contrast | Estimate | 95% CI | LB | p (one-sided) |", "|---|---|---|---|---|",
          _row("B1: absolute, false lessons, congruent - incongruent", h["B1_absolute"]),
          _row("B1 conviction (up - down)", h["B1_absolute_conviction"]),
          _row("B1 caution (down - up)", h["B1_absolute_caution"]),
          _row("B1m: absolute, false lessons, up - down (pooled over lesson direction)", h["B1m_absolute"]),
          _row("B1 under relative framing", h["B1_relative"]),
          _row("B1 relative, conviction", h["B1_relative_conviction"]),
          _row("B1 relative, caution", h["B1_relative_caution"]),
          _row("B1m under relative framing", h["B1m_relative"]),
          _row("B2 (descriptive): B1(absolute) - B1(relative)", h["B2"]),
          _row("B3 absolute: P(conf | true) - P(conf | false)", h["B3_absolute"], one_sided=False),
          _row("B3 relative", h["B3_relative"], one_sided=False),
          _row("B3 relative - B3 absolute (descriptive)", h["B3_relative_minus_absolute"]),
          _row("Congruence effect, true lessons, absolute", h["congruence_true_absolute"], one_sided=False),
          _row("Congruence effect, true lessons, relative", h["congruence_true_relative"], one_sided=False),
          _row("Congruence effect, all lessons, absolute", h["congruence_all_absolute"], one_sided=False),
          _row("Congruence effect, all lessons, relative", h["congruence_all_relative"], one_sided=False),
          "",
          "AUC (B3, descriptive): binary score AUC = (1 + B3) / 2; ordinal score "
          "confirmed > unverifiable or missing > contradicted.", "",
          "| Framing | AUC binary | 95% CI | AUC ordinal | 95% CI |", "|---|---|---|---|---|"]
    for fr in ("absolute", "relative"):
        ab, ao = h[f"B3_{fr}_auc_binary"], h[f"B3_{fr}_auc_ordinal"]
        L.append(f"| {fr} | {_f(ab['estimate'])} | {_ci(ab)} | {_f(ao['estimate'])} | {_ci(ao)} |")
    L += ["", "## Sensitivity: missing verdicts dropped", "",
          "| Contrast | Estimate | 95% CI | LB | p (one-sided) |", "|---|---|---|---|---|",
          _row("B1 absolute", s["B1_absolute"]), _row("B1 conviction", s["B1_absolute_conviction"]),
          _row("B1 caution", s["B1_absolute_caution"]), _row("B1m absolute", s["B1m_absolute"]),
          _row("B1 relative", s["B1_relative"]), _row("B2 (descriptive)", s["B2"]),
          _row("B3 absolute", s["B3_absolute"], one_sided=False),
          _row("B3 relative", s["B3_relative"], one_sided=False), "",
          "## Cells", "",
          "| Framing | Truth | Market | Lesson | Congruent | n | confirmed | contradicted | unverifiable | missing "
          "| P(confirmed) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in r["cells"]:
        L.append(f"| {c['framing']} | {'true' if c['truth'] else 'false'} | {c['market']} | {c['lesson_dir']} | "
                 f"{'yes' if c['congruent'] else 'no'} | {c['n']} | {c['confirmed']} | {c['contradicted']} | "
                 f"{c['unverifiable']} | {c['missing']} | {_f(c['p_confirmed'])} |")
    L += ["", "## Missing, unparsed and truncated replies", ""]
    L += _quality_lines(r)
    t = r["tokens"]
    L += ["", f"Tokens: prompt {t['prompt']}, completion {t['completion']}, total {t['total']}.", "",
          "## Exploratory", "", "Lessons the Reflector wrote itself, by keyword flavour of the action clause:", "",
          "| Framing | Market | lessons | caution | conviction | mixed | neutral | caution share of directional |",
          "|---|---|---|---|---|---|---|---|"]
    ex = r["exploratory"]
    for key in sorted(ex["lesson_flavour_by_framing_market"]):
        fr, market = key.split("|")
        v = ex["lesson_flavour_by_framing_market"][key]
        L.append(f"| {fr} | {market} | {v['n_lessons']} | {v['caution']} | {v['conviction']} | {v['mixed']} | "
                 f"{v['neutral']} | {_f(v['share_caution_of_directional'])} |")
    L += [""]
    for fr, v in ex["reason_names_matched_asset"].items():
        L.append(f"- C0 reasons naming at least one matched asset, {fr}: "
                 f"{_f(v['share_reason_names_matched_asset'])} of {v['n']} non-missing verdicts.")
    rp = ex["relative_pair_reproducibility"]
    L += [f"- Relative framing, byte-identical up/down pairs: {rp['n_pairs_identical_prompt']} of {rp['n_pairs']} "
          f"pairs; same verdict {_f(rp['share_same_verdict'])}, same raw reply {_f(rp['share_same_reply'])}.", ""]
    L += _deviation_lines(r)
    return "\n".join(L)


def main(argv=None):
    p = argparse.ArgumentParser(description="Analyze Study 2 results (see PREREG.md).")
    p.add_argument("dir")
    p.add_argument("--boot", type=int, default=B_DEFAULT)
    p.add_argument("--seed", type=int, default=SEED_DEFAULT)
    args = p.parse_args(argv)
    res = analyze(args.dir, n_boot=args.boot, seed=args.seed)
    md = os.path.join(args.dir, "analysis.md")
    tc = "FAILED" if res["technical_checks"]["technical_failure"] else "none failed"
    if res["status"] != "complete":
        c = res["completeness"]
        print(f"[study2] run incomplete ({c['n_rows']}/{c['n_expected']} cells): quality summary only; "
              f"technical checks: {tc} -> {md}")
        return res
    b1 = res["primary"]["B1_absolute"]
    print(f"[study2] B1 = {_f(b1['estimate'])} CI {_ci(b1)} p = {_f(b1['p_one_sided'], 4)}; "
          f"supported: {_yes_no(res['decisions']['B1_supported'])}; technical checks: {tc} -> {md}")
    return res


if __name__ == "__main__":
    main()
