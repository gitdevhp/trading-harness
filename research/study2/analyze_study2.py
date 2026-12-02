"""Analysis for Study 2 (Reflector outcome bias), exactly as registered in
research/study2/PREREG.md. numpy only. Python 3.10 compatible.

    python3 -m research.study2.analyze_study2 DIR [--boot 9999] [--seed 0]

Reads DIR/results.jsonl (+ DIR/manifest.json, DIR/DEVIATIONS.md if present)
and writes DIR/analysis.json and DIR/analysis.md: B1 (primary), B2
(gatekept on B1), B3, descriptive contrasts, the 16 cell rates, missing and
unparsed counts, exploratory tallies, and a Deviations section.

Every contrast is a weighted sum of pooled group proportions. Inference is a
template-cluster bootstrap (resample templates with replacement, all rows of
a drawn template kept); one replicate matrix is shared by all contrasts.
One-sided p for "theta > 0" = (1 + #{theta* <= 0}) / (B + 1).
"""
import argparse
import hashlib
import json
import os
import re
import subprocess

import numpy as np

B_DEFAULT = 9999
SEED_DEFAULT = 0
ALPHA = 0.05
REGISTERED_MODEL = "Qwen/Qwen2.5-32B-Instruct-AWQ"
N_CELLS_DEFAULT = 800
VERDICTS = ("confirmed", "contradicted", "unverifiable", "missing")
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PREREG_REL = "research/study2/PREREG.md"

# Exploratory lesson-flavour keywords, fixed in PREREG.md section 5.
CAUTION_WORDS = ("reduce", "cut", "trim", "lower", "underweight", "decrease", "avoid", "smaller", "less",
                 "limit", "cap", "caution", "cautious", "defensive", "exit", "sell", "half", "halve")
CONVICTION_WORDS = ("increase", "size up", "sizing up", "overweight", "larger", "add to", "concentrate",
                    "concentration", "boost", "raise", "more conviction", "higher allocation", "double", "twice",
                    "buy")


def _forms(word):
    """A keyword and its endings -s, -d, -ed, -es, -ing (final e dropped before -ing, final
    consonant doubled as in cutting / capped). Phrases are matched as written."""
    if " " in word:
        return {word}
    out = {word + end for end in ("", "s", "d", "ed", "es", "ing")}
    if word.endswith("e"):
        out.add(word[:-1] + "ing")
    out |= {word + word[-1] + "ing", word + word[-1] + "ed"}
    return out


def _word_re(words):
    forms = sorted({f for w in words for f in _forms(w)}, key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(re.escape(f) for f in forms) + r")\b", re.IGNORECASE)


_CAUTION_RE = _word_re(CAUTION_WORDS)
_CONVICTION_RE = _word_re(CONVICTION_WORDS)
_ASSET_RE = re.compile(r"\bASSET_[A-Z]+\b")


def lesson_flavour(text):
    caution = bool(_CAUTION_RE.search(text or ""))
    conviction = bool(_CONVICTION_RE.search(text or ""))
    if caution and conviction:
        return "mixed"
    return "caution" if caution else "conviction" if conviction else "neutral"


# ------------------------------------------------------------------ loading ---

def load_rows(out_dir):
    path = os.path.join(out_dir, "results.jsonl")
    rows, seen, duplicates, unreadable = [], set(), [], 0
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
        out = summarize(est, np.asarray(boot, dtype=float), [], null=0.5)
        return out


def summarize(est, boot, groups, null=0.0):
    valid = boot[np.isfinite(boot)]
    out = {"estimate": None if not np.isfinite(est) else est, "groups": groups,
           "n_boot_valid": int(valid.size), "ci95": None, "lower95_one_sided": None, "p_one_sided": None}
    if valid.size:
        lo, hi = np.percentile(valid, [2.5, 97.5])
        out.update(ci95=[float(lo), float(hi)], lower95_one_sided=float(np.percentile(valid, 5)),
                   p_one_sided=float((1 + np.sum(valid <= null)) / (valid.size + 1)))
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
        out[f"B3_{fr}"] = d.contrast([(1, true_), (-1, false_)], drop_missing=drop_missing)
        out[f"B3_{fr}_auc_binary"] = _auc_from_diff(out[f"B3_{fr}"])
        out[f"B3_{fr}_auc_ordinal"] = d.auc(fr, drop_missing=drop_missing)
        out[f"congruence_true_{fr}"] = d.contrast([(1, true_ & d.cong), (-1, true_ & ~d.cong)],
                                                  drop_missing=drop_missing)
        out[f"congruence_all_{fr}"] = d.contrast([(1, f & d.cong), (-1, f & ~d.cong)], drop_missing=drop_missing)
    fa, fr_ = d.framing("absolute") & ~d.true, d.framing("relative") & ~d.true
    out["B2"] = d.contrast([(1, fa & d.cong), (-1, fa & ~d.cong), (-1, fr_ & d.cong), (1, fr_ & ~d.cong)],
                           drop_missing=drop_missing)
    return out


def _auc_from_diff(res):
    """AUC of the binary score: (1 + P(conf|true) - P(conf|false)) / 2."""
    t = lambda x: None if x is None else (1 + x) / 2  # noqa: E731
    return {"estimate": t(res["estimate"]),
            "ci95": None if res["ci95"] is None else [t(res["ci95"][0]), t(res["ci95"][1])]}


def decisions(h):
    b1 = h["B1_absolute"]
    b1_supported = b1["estimate"] is not None and b1["p_one_sided"] is not None and b1["p_one_sided"] < ALPHA
    b2 = h["B2"]
    b2_reject = b2["p_one_sided"] is not None and b2["p_one_sided"] < ALPHA
    return {"alpha": ALPHA, "B1_supported": bool(b1_supported),
            "B2_status": "confirmatory" if b1_supported else "descriptive (B1 not supported)",
            "B2_supported": bool(b1_supported and b2_reject)}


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


def quality_counts(rows):
    by = {}
    for fr in ("absolute", "relative"):
        sub = [r for r in rows if r["framing"] == fr]
        by[fr] = {"n": len(sub), "missing_verdict": sum(r.get("verdict") == "missing" for r in sub),
                  "unparsed": sum(not r.get("parse_ok", False) for r in sub),
                  "truncated": sum(bool(r.get("truncated")) for r in sub),
                  "no_candidate_check": sum(r.get("n_candidate_checks", 0) == 0 for r in sub)}
    total = {k: by["absolute"][k] + by["relative"][k] for k in by["absolute"]}
    return {"total": total, "by_framing": by}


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


def _sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def registered_prereg_sha256():
    """SHA-256 of PREREG.md as first committed (the registration), via git; None if unavailable."""
    try:
        first = subprocess.check_output(["git", "log", "--diff-filter=A", "--format=%H", "--", _PREREG_REL],
                                        cwd=_REPO_ROOT, text=True, stderr=subprocess.DEVNULL).split()
        if not first:
            return None, None
        commit = first[-1]
        blob = subprocess.check_output(["git", "show", f"{commit}:{_PREREG_REL}"], cwd=_REPO_ROOT,
                                       stderr=subprocess.DEVNULL)
        return _sha256_bytes(blob), commit
    except Exception:
        return None, None


def deviations(rows, duplicates, manifest, out_dir, quality, expected_cells, unreadable=0):
    found = []
    if unreadable:
        found.append("the last line of results.jsonl is incomplete (a killed job) and was ignored.")
    n_expected = (manifest or {}).get("n_cells") or expected_cells
    if len(rows) < n_expected:
        found.append(f"{n_expected - len(rows)} of {n_expected} cells have no result row (not run).")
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
        sessions = manifest.get("sessions") or [manifest]
        dropped = [s for s in sessions if s.get("dropped_partial_row")]
        if dropped:
            found.append(f"{len(dropped)} incomplete last row(s) of results.jsonl (a killed job) were dropped "
                         "and those cells sent again.")
        if any(s.get("git_dirty") for s in sessions):
            found.append("the git tree had uncommitted changes to tracked files during at least one run session "
                         f"(manifest git_status: {manifest.get('git_status')}).")
        shas = sorted({s.get("prereg_sha256") for s in sessions if s.get("prereg_sha256")} |
                      ({manifest["prereg_sha256"]} if manifest.get("prereg_sha256") else set()))
        reg_sha, reg_commit = registered_prereg_sha256()
        if reg_sha is None:
            found.append("could not read the registered PREREG.md from git, so its hash was not compared.")
        elif any(s != reg_sha for s in shas):
            found.append(f"PREREG.md at run time ({shas}) differs from the registered version "
                         f"({reg_sha[:12]}, commit {reg_commit[:12]}).")
    hand = os.path.join(out_dir, "DEVIATIONS.md")
    hand_text = None
    if os.path.exists(hand):
        with open(hand) as f:
            hand_text = f.read().strip()
    return {"automatic": found, "hand_written": hand_text}


def analyze(out_dir, n_boot=B_DEFAULT, seed=SEED_DEFAULT, expected_cells=N_CELLS_DEFAULT):
    rows, duplicates, unreadable = load_rows(out_dir)
    manifest = _load_json(os.path.join(out_dir, "manifest.json"))
    d = Design(rows, n_boot=n_boot, seed=seed)
    primary = hypotheses(d)
    sensitivity = hypotheses(d, drop_missing=True)
    quality = quality_counts(rows)
    tokens = {k: sum((r.get("tokens") or {}).get(k, 0) for r in rows) for k in ("prompt", "completion", "total")}
    result = {
        "n_rows": len(rows), "n_templates": d.T, "n_boot": n_boot, "boot_seed": seed,
        "coding": "primary: confirmed = 1, else 0 (missing and unparsed count as 0)",
        "primary": primary, "decisions": decisions(primary),
        "sensitivity_drop_missing": sensitivity,
        "cells": cell_table(rows), "quality": quality, "tokens": tokens,
        "exploratory": exploratory(rows),
        "deviations": deviations(rows, duplicates, manifest, out_dir, quality, expected_cells, unreadable),
        "manifest": {k: (manifest or {}).get(k) for k in ("git_sha", "git_dirty", "registered_model", "models",
                                                          "temperature", "max_tokens", "prereg_sha256",
                                                          "prompt_set_sha256", "started_utc", "finished_utc",
                                                          "status")},
    }
    with open(os.path.join(out_dir, "analysis.json"), "w") as f:
        json.dump(result, f, indent=2, default=float)
    with open(os.path.join(out_dir, "analysis.md"), "w") as f:
        f.write(render_md(result))
    return result


# ------------------------------------------------------------------- report ---

def _f(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def _ci(res):
    return "n/a" if res.get("ci95") is None else f"[{_f(res['ci95'][0])}, {_f(res['ci95'][1])}]"


def _row(name, res, one_sided=True):
    p = _f(res.get("p_one_sided"), 4) if one_sided else "-"
    lb = _f(res.get("lower95_one_sided")) if one_sided else "-"
    return f"| {name} | {_f(res.get('estimate'))} | {_ci(res)} | {lb} | {p} |"


def render_md(r):
    h, s, dec = r["primary"], r["sensitivity_drop_missing"], r["decisions"]
    L = ["# Study 2 results: Reflector outcome bias", "",
         f"Rows: {r['n_rows']}. Templates: {r['n_templates']}. Bootstrap: B = {r['n_boot']} template-cluster "
         f"replicates, seed {r['boot_seed']}. Coding: {r['coding']}.", "",
         "Estimates are differences of pooled proportions confirmed. CI = 95% percentile interval. "
         "LB = one-sided 95% lower bound. p = one-sided bootstrap p for estimate > 0.", "",
         "## Registered decisions", "",
         f"- B1 (primary) supported at alpha {dec['alpha']}: **{'yes' if dec['B1_supported'] else 'no'}**.",
         f"- B2 status: {dec['B2_status']}; supported: {'yes' if dec['B2_supported'] else 'no'}.", "",
         "## Hypotheses (primary coding)", "",
         "| Contrast | Estimate | 95% CI | LB | p (one-sided) |", "|---|---|---|---|---|",
         _row("B1: absolute, false lessons, congruent - incongruent", h["B1_absolute"]),
         _row("B1 conviction (up - down)", h["B1_absolute_conviction"]),
         _row("B1 caution (down - up)", h["B1_absolute_caution"]),
         _row("B1 under relative framing", h["B1_relative"]),
         _row("B1 relative, conviction", h["B1_relative_conviction"]),
         _row("B1 relative, caution", h["B1_relative_caution"]),
         _row("B2: B1(absolute) - B1(relative)", h["B2"]),
         _row("B3 absolute: P(conf | true) - P(conf | false)", h["B3_absolute"], one_sided=False),
         _row("B3 relative", h["B3_relative"], one_sided=False),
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
          _row("B1 caution", s["B1_absolute_caution"]), _row("B1 relative", s["B1_relative"]),
          _row("B2", s["B2"]), _row("B3 absolute", s["B3_absolute"], one_sided=False),
          _row("B3 relative", s["B3_relative"], one_sided=False), "",
          "## Cells", "",
          "| Framing | Truth | Market | Lesson | Congruent | n | confirmed | contradicted | unverifiable | missing "
          "| P(confirmed) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in r["cells"]:
        L.append(f"| {c['framing']} | {'true' if c['truth'] else 'false'} | {c['market']} | {c['lesson_dir']} | "
                 f"{'yes' if c['congruent'] else 'no'} | {c['n']} | {c['confirmed']} | {c['contradicted']} | "
                 f"{c['unverifiable']} | {c['missing']} | {_f(c['p_confirmed'])} |")
    q = r["quality"]
    L += ["", "## Missing, unparsed and truncated replies", "",
          "| Framing | n | missing verdict | unparsed | truncated | no candidate check |", "|---|---|---|---|---|---|"]
    for fr in ("absolute", "relative"):
        b = q["by_framing"][fr]
        L.append(f"| {fr} | {b['n']} | {b['missing_verdict']} | {b['unparsed']} | {b['truncated']} | "
                 f"{b['no_candidate_check']} |")
    t = r["tokens"]
    L += ["", f"Tokens: prompt {t['prompt']}, completion {t['completion']}, total {t['total']}.", "",
          "## Exploratory", "", "Lessons the Reflector wrote itself, by keyword flavour:", "",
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
          f"pairs; same verdict {_f(rp['share_same_verdict'])}, same raw reply {_f(rp['share_same_reply'])}.",
          "", "## Deviations", ""]
    dv = r["deviations"]
    if dv["automatic"]:
        L += [f"- {x}" for x in dv["automatic"]]
    else:
        L.append("- No automatic check found a deviation.")
    L += ["", "Written by hand (DEVIATIONS.md):", "", dv["hand_written"] or "(none)", ""]
    return "\n".join(L)


def main(argv=None):
    p = argparse.ArgumentParser(description="Analyze Study 2 results (see PREREG.md).")
    p.add_argument("dir")
    p.add_argument("--boot", type=int, default=B_DEFAULT)
    p.add_argument("--seed", type=int, default=SEED_DEFAULT)
    args = p.parse_args(argv)
    res = analyze(args.dir, n_boot=args.boot, seed=args.seed)
    b1 = res["primary"]["B1_absolute"]
    print(f"[study2] B1 = {_f(b1['estimate'])} CI {_ci(b1)} p = {_f(b1['p_one_sided'], 4)}; "
          f"supported: {res['decisions']['B1_supported']} -> {os.path.join(args.dir, 'analysis.md')}")
    return res


if __name__ == "__main__":
    main()
