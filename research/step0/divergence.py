"""Step 0.3: determinism of logically identical pairs.

    python3 -m research.step0.divergence --campaign C --out OUT [--stage1 DIR] [--logs DIR]

Pairs, compared within each (run, universe), months in order:
  debater vs debater_stop   round-1 proposals and all rounds
  remo vs autogov           all rounds and executed
  adap vs debater_stop      months before adap's first governance.n_visible > 0
  memlog vs memory          (Stage 1 logged rerun, when memlog cells exist)

For each pair the first logged output that differs (round proposal, critic
review, executed weights, memory state, per-role token counts) is found at four
levels (round1, rounds, executed, any) and classified (gates.md 0.3):
  explained          its inputs differ (pre-trade state as the prompt shows it,
                     the memory shown, the previous round's feedback, the price data)
  history_dependent  inputs identical, but an earlier request of the two cells differed
  identical_history  inputs and the whole earlier history identical: serving nondeterminism
  undetermined       the memory shown was not logged and cannot be shown identical
A difference produced by a stop rule (fewer rounds, skipped terminal review,
storage or freeze rule) is by design: it is not a divergence, but the
histories differ from then on. When both cells have _requests.jsonl, the
request and reply hashes give an exact classification instead.

--stage1 DIR applies the stage1_pilot rule to the pilot run_stage1.sh
JOB=determinism writes (DIR/determinism/{A1,B1,A2,A3,B3,A4}/, report.json):
research.stage1.determinism_compare.pilot_summary on the pair results; see
summarise_stage1. --logs DIR reads the jobs' vLLM startup lines (version,
enable_prefix_caching).
Writes OUT/0.3_determinism.json and OUT/0.3_determinism.md.
"""
import argparse
import collections
import glob
import importlib
import json
import os
import re

from research.common import campaign as C
from research.step0.report import gate_rule, list_cells_safe, md_table, write_check

CHECK_ID = "0.3_determinism"
TITLE = "Determinism of logically identical pairs"
SLOW_ROLES = ("reflector", "risk_tuner")           # always before the fast loop
MEMORY_ROLES = ("reflector", "consolidator", "risk_tuner")
FAST_ROLES = ("solver", "debater")
LEVELS = ("round1", "rounds", "executed", "any")
_MISSING = object()


class PairSpec:
    def __init__(self, name, a, b, kind, memory, window=None, required=()):
        self.name, self.a, self.b, self.kind = name, a, b, kind
        self.memory = memory      # "none" | "hidden_a" (a has memory, not shown in the window) | "both"
        self.window = window      # None | "before_visible" (months before a's first n_visible > 0)
        self.required = required  # levels the plan asks for


PAIR_SPECS = (
    PairSpec("debater-debater_stop", "debater", "debater_stop", "placebo", "none", required=("round1", "rounds")),
    PairSpec("remo-autogov", "remo", "autogov", "determinism", "both", required=("rounds", "executed")),
    PairSpec("adap-debater_stop", "adap", "debater_stop", "placebo_before_memory", "hidden_a",
             window="before_visible", required=("round1", "rounds", "executed")),
    PairSpec("memlog-memory", "memlog", "memory", "rerun", "both", required=("executed",)),
)


# ---------------------------------------------------------------------------
# Per-month views and element comparison
# ---------------------------------------------------------------------------

def _state(rec):
    """(formatted, exact) pre-trade state as the prompts show it."""
    pv = rec.get("info_portfolio_value", rec.get("portfolio_value"))
    pw = rec.get("info_pre_weights") or rec.get("pre_weights") or {}
    fmt = (f"{float(pv):,.2f}", tuple(sorted((k, f"{float(v):.1f}") for k, v in pw.items())))
    return fmt, (float(pv), tuple(sorted((k, float(v)) for k, v in pw.items())))


def _fp(rec, roles=None):
    """Per-role (calls, prompt, completion) token fingerprint of a decision."""
    by_role = (rec.get("tokens") or {}).get("by_role") or {}
    return tuple(sorted((r, int(c.get("calls", 0) or 0), int(c.get("prompt", 0) or 0),
                         int(c.get("completion", 0) or 0))
                        for r, c in by_role.items() if (roles is None or r in roles) and c.get("calls")))


def _review(rd):
    keys = ("verdict", "direction", "should_refine", "should_store", "parse_ok", "n_lessons")
    out = {k: rd.get(k) for k in keys}
    out["feedback"] = rd.get("feedback_full", rd.get("feedback"))
    if "lessons" in rd:
        out["lessons"] = json.dumps(rd["lessons"], sort_keys=True)
    return out


def _memory_state(rec):
    gov = rec.get("governance") or {}
    return {"memory_size": rec.get("memory_size"), "admitted": rec.get("admitted"),
            "consolidated": rec.get("consolidated"), "added_ids": gov.get("added_ids"),
            "rewritten_ids": gov.get("rewritten_ids")}


def _alloc_diff(a, b):
    a, b = a or {}, b or {}
    keys = set(a) | set(b)
    diffs = [abs(float(a.get(k, 0.0)) - float(b.get(k, 0.0))) for k in keys]
    return {"l1_pp": sum(diffs), "max_abs_pp": max(diffs) if diffs else 0.0}


def _dict_diff(a, b):
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


class El:
    __slots__ = ("kind", "round", "a", "b")

    def __init__(self, kind, rnd, a, b):
        self.kind, self.round, self.a, self.b = kind, rnd, a, b

    @property
    def equal(self):
        return self.a == self.b

    def label(self):
        return self.kind + (f" r{self.round}" if self.round else "")

    def detail(self):
        if self.kind in ("proposal", "executed"):
            return _alloc_diff(self.a, self.b)
        if self.kind in ("review", "memory"):
            return {"fields": _dict_diff(self.a or {}, self.b or {})}
        return {"a": self.a, "b": self.b}


def submitted_round(rec):
    """The round whose proposal was executed: governance.submitted_round when
    logged (autogov_v2 systems), else the last round (intra, dual)."""
    k = (rec.get("governance") or {}).get("submitted_round")
    return int(k) if k else len(rec.get("rounds") or [])


def month_elements(spec, ra, rb):
    """Elements of one month in request order, and the by-design differences:
    (els, loop_by_design, store_by_design, slow_by_design, submit_by_design).
    loop: the fast loops ran different rounds (stop rules); store: the storage
    rules can differ (REMO vs AUTOGOV after an accept); slow: the slow loop ran
    in only one cell (freeze, or the memoryless twin); submit: the stop rules
    also changed which proposal was executed (a different submitted round, or
    a submitted round only one cell ran). When the loops differ by design but
    both cells submitted the same compared round, executed is still compared
    as an ordinary element (its inputs: that proposal and the risk params)."""
    els, loop_bd, store_bd, slow_bd = [], [], [], []
    ga, gb = ra.get("governance") or {}, rb.get("governance") or {}
    if spec.memory == "both":
        if (ga.get("mode") == "frozen") != (gb.get("mode") == "frozen"):
            slow_bd.append("freeze: the slow loop ran in only one cell")
        else:
            els.append(El("slow_loop_calls", None, _fp(ra, SLOW_ROLES), _fp(rb, SLOW_ROLES)))
    elif spec.memory == "hidden_a" and _fp(ra, MEMORY_ROLES):
        slow_bd.append(f"{spec.a} made Reflector/Curator calls before the fast loop")
    rounds_a, rounds_b = ra.get("rounds") or [], rb.get("rounds") or []
    n_compared = 0  # round proposals compared in both cells
    for i in range(min(len(rounds_a), len(rounds_b))):
        x, y = rounds_a[i], rounds_b[i]
        els.append(El("proposal", i + 1, x.get("allocations"), y.get("allocations")))
        n_compared = i + 1
        if x.get("reviewed") and y.get("reviewed"):
            els.append(El("review", i + 1, _review(x), _review(y)))
        elif bool(x.get("reviewed")) != bool(y.get("reviewed")):
            loop_bd.append(f"round {i + 1} reviewed in only one cell")
            break
    if len(rounds_a) != len(rounds_b):
        loop_bd.append(f"rounds {len(rounds_a)} vs {len(rounds_b)}")
    submit_bd = False
    if loop_bd:
        ka, kb = submitted_round(ra), submitted_round(rb)
        submit_bd = not (ka == kb and 1 <= ka <= n_compared)
        if not submit_bd:  # same submitted proposal, compared above: executed is not by design
            els.append(El("executed", None, ra.get("executed"), rb.get("executed")))
    if spec.name == "remo-autogov" and (ra.get("admitted") or rb.get("admitted")):
        stores = [r.get("should_store") for r in rounds_a + rounds_b if r.get("reviewed")]
        if any(s is False for s in stores) or ra.get("admitted") != rb.get("admitted"):
            store_bd.append("storage rule: an accept without should_store is stored by REMO only")
    if not loop_bd:
        if not rounds_a and not rounds_b:
            els.append(El("proposal", None, ra.get("pre_harness"), rb.get("pre_harness")))
        els.append(El("executed", None, ra.get("executed"), rb.get("executed")))
        if not store_bd:
            if spec.memory == "both" and not slow_bd:
                els.append(El("memory", None, _memory_state(ra), _memory_state(rb)))
            if spec.memory != "both" or not slow_bd:
                roles = None if spec.memory == "both" else FAST_ROLES
                els.append(El("calls", None, _fp(ra, roles), _fp(rb, roles)))
    return els, loop_bd, store_bd, slow_bd, submit_bd


def _memory_same(spec, ra, rb, prior_same, slow_by_design, slow_equal):
    """True / False / None (unknown) for 'the memory shown was identical' to
    the fast loop (after this month's slow loop). The slow loop's own input
    memory is handled in compare_pair."""
    if spec.memory == "none":
        return True
    if spec.memory == "hidden_a":
        n_vis = (ra.get("governance") or {}).get("n_visible")
        snap = ra.get("playbook_snapshot", _MISSING)
        if snap is not _MISSING and snap is not None:
            return False
        return True if not n_vis else False
    pa, pb = ra.get("playbook_snapshot", _MISSING), rb.get("playbook_snapshot", _MISSING)
    if pa is not _MISSING and pb is not _MISSING:
        return pa == pb
    if slow_by_design:
        return False
    if prior_same and slow_equal:
        return True
    return None


def _classify(inputs, history_same):
    if any(v is False for v in inputs.values()):
        return "explained"
    if any(v is None for v in inputs.values()):
        return "undetermined"
    return "identical_history" if history_same else "history_dependent"


def _window(spec, recs_a):
    """(index of the first month outside the comparison window, its date,
    problem). problem names a missing field when the window cannot be found."""
    if spec.window != "before_visible":
        return len(recs_a), None, None
    if recs_a and not any("n_visible" in (r.get("governance") or {}) for r in recs_a):
        return 0, None, (f"no {spec.a} record carries governance.n_visible, so the months before memory is first "
                         f"shown cannot be found")
    for i, r in enumerate(recs_a):
        if ((r.get("governance") or {}).get("n_visible") or 0) > 0:
            return i, r["date"], None
    return len(recs_a), None, None


def compare_pair(spec, la, lb):
    """Walk the months of two loaded ace cells; returns the comparison dict."""
    ra_all, rb_all = la["decisions"] or [], lb["decisions"] or []
    dates_b = {r["date"]: r for r in rb_all}
    common = [r for r in ra_all if r["date"] in dates_b]
    stop, first_visible, window_problem = _window(spec, common)
    months = common[:stop]
    data_same = None
    ha, hb = (la.get("manifest") or {}).get("data_hash"), (lb.get("manifest") or {}).get("data_hash")
    if ha and hb:
        data_same = ha == hb
    res = {"n_months": len(months), "dates": [r["date"] for r in months], "first_visible": first_visible,
           "dates_only_in_a": sorted(set(r["date"] for r in ra_all) - set(dates_b)),
           "dates_only_in_b": sorted(set(dates_b) - set(r["date"] for r in ra_all)),
           "data_hash_same": data_same, "levels": {lv: None for lv in LEVELS}, "by_design": [],
           "history_differs_from": None, "window_problem": window_problem}
    if window_problem:
        res["n_months"] = len(common)  # the pair has months; which of them to compare is unknown
    prior_same = True  # every earlier month identical, no by-design difference
    for m, ra in enumerate(months):
        rb = dates_b[ra["date"]]
        fmt_a, exact_a = _state(ra)
        fmt_b, exact_b = _state(rb)
        els, loop_bd, store_bd, slow_bd, submit_bd = month_elements(spec, ra, rb)
        slow_el = next((e for e in els if e.kind == "slow_loop_calls"), None)
        slow_equal = slow_el.equal if slow_el is not None else not slow_bd
        mem_same = _memory_same(spec, ra, rb, prior_same, slow_bd, slow_equal)
        if slow_bd and res["history_differs_from"] is None:
            res["history_differs_from"] = {"date": ra["date"], "why": slow_bd[0]}
        month_hist = prior_same and not slow_bd
        first_diff = next((i for i, e in enumerate(els) if not e.equal), None)
        verdict = None
        if first_diff is not None:  # the month's first differing output, classified once
            cause = els[first_diff]
            prev_fb = True
            if cause.kind == "proposal" and cause.round and cause.round > 1:
                pa = (ra.get("rounds") or [])[cause.round - 2]
                pb = (rb.get("rounds") or [])[cause.round - 2]
                prev_fb = (pa.get("feedback_full", pa.get("feedback")), pa.get("direction")) == \
                    (pb.get("feedback_full", pb.get("feedback")), pb.get("direction"))
            memory_in = mem_same
            if cause.kind == "slow_loop_calls":
                # the Reflector reads the memory left by the previous month (compared there while
                # prior_same holds) and last month's targets and prices, not this month's memory
                memory_in = True if prior_same else None
            inputs = {"state_shown": fmt_a == fmt_b, "memory_shown": memory_in, "previous_feedback": prev_fb}
            if data_same is not None:
                inputs["price_data"] = data_same
            if cause.kind == "executed":  # the harness parameters (RiskTuner) are an input of execution
                inputs["risk_params"] = ra.get("risk_params") == rb.get("risk_params")
            hist = month_hist and all(x.equal for x in els[:first_diff])
            verdict = {"date": ra["date"], "month_index": m, "cause": cause.label(),
                       "class": _classify(inputs, hist), "inputs": inputs, "history_same": hist,
                       "state_exactly_equal": exact_a == exact_b, "detail": cause.detail()}
            for e in els[first_diff:]:
                if e.equal:
                    continue
                for lv in _levels_of(e):
                    if res["levels"][lv] is None:
                        res["levels"][lv] = dict(verdict, element=e.label())
        by_design = loop_bd + store_bd
        if by_design:
            res["by_design"].append({"date": ra["date"], "reasons": by_design})
            if res["history_differs_from"] is None:
                res["history_differs_from"] = {"date": ra["date"], "why": by_design[0]}
        ex_a, ex_b = ra.get("executed"), rb.get("executed")
        if submit_bd and ex_a != ex_b and res["levels"]["executed"] is None:
            if verdict is not None:  # a round output differed first in this month
                res["levels"]["executed"] = dict(verdict, element="executed")
            else:
                res["levels"]["executed"] = {"date": ra["date"], "month_index": m, "element": "executed",
                                             "cause": loop_bd[0], "class": "by_design", "inputs": None,
                                             "history_same": month_hist, "detail": _alloc_diff(ex_a, ex_b)}
        if first_diff is not None or by_design or slow_bd:
            if res["history_differs_from"] is None and first_diff is not None:
                res["history_differs_from"] = {"date": ra["date"], "why": "output differs: " + els[first_diff].label()}
            prior_same = False
    return res


def _levels_of(e):
    lv = ["any"]
    if e.kind == "proposal" and e.round == 1:
        lv.append("round1")
    if e.kind in ("proposal", "review") and e.round:
        lv.append("rounds")
    if e.kind == "executed":
        lv.append("executed")
    return lv


# ---------------------------------------------------------------------------
# Request logs
# ---------------------------------------------------------------------------

def compare_requests(reqs_a, reqs_b):
    """Exact comparison of two _requests.jsonl sequences.
    class: identical | identical_history (a reply differs while every earlier
    request and reply and this request are equal) | history_dependent (after
    the requests first differ, a request sent by both got different replies) |
    explained (requests differ; every request sent by both reproduced)."""
    n = min(len(reqs_a), len(reqs_b))
    first_req = first_resp = None
    for i in range(n):
        if reqs_a[i].get("req_sha") != reqs_b[i].get("req_sha"):
            first_req = i
            break
        if reqs_a[i].get("resp_sha") != reqs_b[i].get("resp_sha"):
            first_resp = i
            break
    if first_req is None and first_resp is None and len(reqs_a) != len(reqs_b):
        first_req = n
    out = {"n_a": len(reqs_a), "n_b": len(reqs_b), "first_request_diff": first_req,
           "first_reply_diff_same_history": first_resp, "matched_after": 0, "mismatched_after": 0}
    if first_resp is not None:
        out["class"] = "identical_history"
        out["role"] = reqs_a[first_resp].get("role")
        return out
    if first_req is None:
        out["class"] = "identical"
        return out
    out["role"] = (reqs_a[first_req] if first_req < len(reqs_a) else reqs_b[first_req]).get("role")
    pool = collections.defaultdict(list)
    for r in reqs_b[first_req:]:
        pool[r.get("req_sha")].append(r.get("resp_sha"))
    for r in reqs_a[first_req:]:
        lst = pool.get(r.get("req_sha"))
        if lst:
            out["matched_after"] += 1
            if lst.pop(0) != r.get("resp_sha"):
                out["mismatched_after"] += 1
    out["class"] = "history_dependent" if out["mismatched_after"] else "explained"
    return out


# ---------------------------------------------------------------------------
# Cells, jobs, logs, Stage 1
# ---------------------------------------------------------------------------

def _cell_meta(cell, loaded, env_text):
    man = loaded.get("manifest") or {}
    job = (man.get("env") or {}).get("SLURM_JOB_ID")
    vllm = None
    for line in (env_text.get(str(job)) or "").splitlines():
        if line.lower().startswith("vllm=="):
            vllm = line.strip()
    return {"job": job, "host": man.get("host"), "started_utc": man.get("started_utc"),
            "finished_utc": man.get("finished_utc"), "git_sha": man.get("git_sha"),
            "git_dirty": man.get("git_dirty"), "vllm": vllm, "info_lag": man.get("info_lag", 0),
            "request_log": bool(cell.files.get("requests"))}


_FLAG_RE = re.compile(r"enable_prefix_caching|enable-prefix-caching|prefix.caching|non-default args|"
                      r"vLLM API server version|batch_invariant|VLLM_BATCH_INVARIANT", re.I)
_PREFIX_RE = re.compile(r"enable_prefix_caching['\"]?\s*[=:]\s*['\"]?(\w+)", re.I)
_PREFIX_FLAG_RE = re.compile(r"--(no-)?enable-prefix-caching\b")
_VERSION_RE = re.compile(r"vLLM API server version\s*[:=]?\s*v?([0-9][\w.+-]*)", re.I)
# the server is up and serving: the startup lines (engine config, flags) are all above this
_STARTED_RE = re.compile(r"Application startup complete|Received request|POST /v1/", re.I)
MAX_LOG_LINES = 200000  # per file; logs with every request can be GBs


def _snippet(line, m, before=80, after=160):
    lo, hi = max(0, m.start() - before), min(len(line), m.end() + after)
    return ("..." if lo else "") + line[lo:hi].strip() + ("..." if hi < len(line) else "")


def vllm_flags(log_dir, jobs):
    """{job: {files, enable_prefix_caching, prefix_caching_flag, version, lines}}
    from files in log_dir whose name contains the job id. Only the server's
    startup part of each file is read (up to the first served request, at most
    MAX_LOG_LINES lines). enable_prefix_caching is the value vLLM printed in
    its engine config or non-default args; prefix_caching_flag is a
    --[no-]enable-prefix-caching seen on a command line. lines keeps a window
    around each match, so a setting printed deep inside a long config line is
    kept."""
    out = {}
    if not log_dir or not os.path.isdir(log_dir):
        return out
    files = [p for p in glob.glob(os.path.join(log_dir, "**", "*"), recursive=True) if os.path.isfile(p)]
    for job in sorted({str(j) for j in jobs if j and str(j) != "None"}):
        entry = {"files": [], "enable_prefix_caching": None, "prefix_caching_flag": None, "version": None,
                 "lines": []}
        for p in files:
            if job not in os.path.basename(p):
                continue
            entry["files"].append(os.path.relpath(p, log_dir))
            with open(p, errors="replace") as f:
                for n, line in enumerate(f):
                    if n >= MAX_LOG_LINES or _STARTED_RE.search(line):
                        break
                    m = _PREFIX_RE.search(line)
                    if m and entry["enable_prefix_caching"] is None:
                        entry["enable_prefix_caching"] = m.group(1)
                    m = _PREFIX_FLAG_RE.search(line)
                    if m and entry["prefix_caching_flag"] is None:
                        entry["prefix_caching_flag"] = m.group(0)
                    m = _VERSION_RE.search(line)
                    if m and entry["version"] is None:
                        entry["version"] = m.group(1)
                    for m in _FLAG_RE.finditer(line):
                        if len(entry["lines"]) < 8:
                            entry["lines"].append(_snippet(line, m))
                        break
        out[job] = entry
    return out


def _find_cells(root):
    """Directories under root holding exactly one *_results.json (ace cells)."""
    dirs = sorted({os.path.dirname(p) for p in glob.glob(os.path.join(root, "**", "*_results.json"),
                                                         recursive=True) if ".stale." not in p})
    return dirs


def _read_cell_dir(path):
    res = sorted(p for p in glob.glob(os.path.join(path, "*_results.json")) if ".stale." not in p)
    stem = res[0][:-len("_results.json")]

    def read(suffix, jsonl=False):
        p = stem + suffix
        if not os.path.exists(p):
            return None
        return C.read_jsonl(p) if jsonl else json.load(open(p))
    return {"path": path, "stem": stem, "results": read("_results.json"), "decisions": read("_decisions.jsonl", True),
            "requests": read("_requests.jsonl", True), "manifest": read("_manifest.json")}


def compare_cell_dirs(path_a, path_b, label=None):
    """Built-in bit-identity test (gates.md stage1_pilot) of two cell
    directories: request and reply hashes of every call, executed weights of
    every decision, daily NAV."""
    a, b = _read_cell_dir(path_a), _read_cell_dir(path_b)
    comp = {"label": label, "a": a["path"], "b": b["path"]}
    if a["requests"] is not None and b["requests"] is not None:
        comp["requests"] = compare_requests(a["requests"], b["requests"])
        req_ok = comp["requests"]["class"] == "identical"
    else:
        comp["requests"] = None
        req_ok = False
        comp["note"] = "request log missing (run the pilot with --log_requests)"
    ex_a = [(d["date"], d.get("executed")) for d in a["decisions"] or []]
    ex_b = [(d["date"], d.get("executed")) for d in b["decisions"] or []]
    comp["executed_identical"] = bool(ex_a) and ex_a == ex_b
    nav_a = [(r["date"], r["portfolio_value"]) for r in a["results"] or []]
    nav_b = [(r["date"], r["portfolio_value"]) for r in b["results"] or []]
    comp["nav_identical"] = bool(nav_a) and nav_a == nav_b
    comp["bit_identical"] = req_ok and comp["executed_identical"] and comp["nav_identical"]
    return comp


def compare_pilot(pilot_dir):
    """Built-in bit-identity test of every cell in one directory against the
    first (a pilot directory that holds two or more cells)."""
    cells = _find_cells(pilot_dir)
    out = {"pilot": os.path.basename(os.path.normpath(pilot_dir)), "path": pilot_dir,
           "cells": [os.path.relpath(c, pilot_dir) for c in cells], "comparisons": []}
    if len(cells) < 2:
        out["bit_identical"] = None
        out["note"] = f"{len(cells)} cell(s) found; a pilot needs at least 2"
        return out
    for c in cells[1:]:
        comp = compare_cell_dirs(cells[0], c)
        comp["a"], comp["b"] = os.path.relpath(cells[0], pilot_dir), os.path.relpath(c, pilot_dir)
        out["comparisons"].append(comp)
    out["bit_identical"] = all(c["bit_identical"] for c in out["comparisons"])
    return out


# run_stage1.sh JOB=determinism: one cell per directory, compared in these pairs
# (labels as run_stage1.sh passes them to determinism_compare --label)
STAGE1_PAIRS = (
    ("A1", "A2", "A1 vs A2 (prefix caching on, same server, B1 in between)"),
    ("A3", "A4", "A3 vs A4 (prefix caching off, same server, B3 in between)"),
    ("A1", "A3", "A1 vs A3 (intra cell, prefix caching on vs off)"),
    ("B1", "B3", "B1 vs B3 (memory cell, prefix caching on vs off)"),
)
PILOT_DECISIONS = {
    "off_only": ("the pilot passes with prefix caching off (A3 vs A4 bit-identical; A1 vs A2 with caching on is "
                 "not): a campaign may start with --no-enable-prefix-caching"),
    "both": ("the pilot passes (A3 vs A4 bit-identical with prefix caching off; A1 vs A2 with caching on is too): "
             "a campaign may start with --no-enable-prefix-caching"),
    "off_alone": ("the pilot passes with prefix caching off (A3 vs A4 bit-identical; A1 vs A2 is missing): a "
                  "campaign may start with --no-enable-prefix-caching"),
    "fails": ("the pilot is not bit-identical with prefix caching off (A3 vs A4): do not start the campaign; take "
              "the 0.3 branch for identical-history divergence (a duplicate BASE cell in every study, its gap "
              "reported as the noise floor)"),
}
CONCURRENCY_NOTE = ("concurrent serving: run_stage1.sh runs no alone-vs-alongside-3 pilot, so by the stage1_pilot rule "
                    "concurrent serving is not used")


def _bit_identical(result, ext=None):
    """Bit identity of one pair result: determinism_compare.bit_identical for
    its result format, else the built-in comparison's flag (same test)."""
    if "bit_identical" in result:
        return bool(result["bit_identical"])
    if ext is not None:
        return bool(ext.bit_identical(result))
    d = result.get("decisions") or {}
    return bool(result.get("verdict_code") == "identical" and d.get("n_decisions_a") is not None
                and d.get("n_executed_identical") == d.get("n_decisions_a") == d.get("n_decisions_b")
                and d.get("nav_identical") is True)


def _builtin_pilot_code(results):
    """determinism_compare.pilot_summary's rule, for when that module cannot
    be imported: (code, lines)."""
    by = {str(r.get("label") or "").split(" (")[0]: r for r in results}
    on, off = by.get("A1 vs A2"), by.get("A3 vs A4")
    lines = [f"- {r.get('label')}: bit-identical {'yes' if _bit_identical(r) else 'no'}" for r in results]
    if on is None or off is None:
        return "incomplete", ["Pilot INCOMPLETE: A1 vs A2 and A3 vs A4 are both needed."] + lines
    if _bit_identical(off) and not _bit_identical(on):
        return "off_only", lines
    if _bit_identical(off):
        return "both", lines
    return "fails", lines


def _stage1_named_pairs(base, ext, out):
    """Per-pair results for the run_stage1.sh layout, from determinism/report.json
    when present, else by comparing the cell directories. Returns (results, source)."""
    report_json = os.path.join(base, "report.json")
    if os.path.exists(report_json):
        try:
            with open(report_json) as f:
                results = json.load(f)
            if isinstance(results, list):
                return results, "determinism/report.json (written by run_stage1.sh)"
            out["problems"].append(f"{report_json}: not a list of pair results")
        except (OSError, ValueError) as exc:
            out["problems"].append(f"{report_json}: {exc}")
    results = []
    for a, b, label in STAGE1_PAIRS:
        pa, pb = os.path.join(base, a), os.path.join(base, b)
        if not (os.path.isdir(pa) and os.path.isdir(pb)):
            out["problems"].append(f"{label}: {a if not os.path.isdir(pa) else b} not found")
            continue
        try:
            if ext is not None:
                results.append(ext.compare_files(pa, pb, label=label))
            else:
                results.append(compare_cell_dirs(pa, pb, label=label))
        except (OSError, ValueError, KeyError, IndexError) as exc:
            out["problems"].append(f"{label}: {exc!r}")
    src = ("research.stage1.determinism_compare.compare_files on the cell directories" if ext is not None
           else "built-in comparison of the cell directories (research.stage1.determinism_compare not importable)")
    return results, src


def summarise_stage1(stage1_dir):
    """The stage1_pilot gate from a Stage 1 output directory.

    run_stage1.sh JOB=determinism writes one cell per directory
    (determinism/{A1,B1,A2,A3,B3,A4}/) plus determinism/report.{md,json} and
    report_summary.json. The verdict is research.stage1.determinism_compare
    .pilot_summary on the per-pair results (report.json, or compare_files on
    the pairs when report.json is missing); the stored report_summary.json is
    used only when that module cannot be imported, and is cross-checked
    otherwise. *.stale.* directories (cells moved aside by a rerun) are
    ignored. A directory under determinism/ that itself holds two or more
    cells is compared with the built-in bit-identity test (older layout)."""
    base = os.path.join(stage1_dir, "determinism")
    out = {"dir": os.path.abspath(stage1_dir), "pilots": [], "method": None, "rule": gate_rule("stage1_pilot"),
           "problems": [], "code": None, "lines": [], "concurrency": CONCURRENCY_NOTE}
    if not os.path.isdir(base):
        out["note"] = f"no directory {base}"
        out["decision"] = "not applicable: no Stage 1 determinism pilot outputs"
        return out
    ext = None
    try:
        ext = importlib.import_module("research.stage1.determinism_compare")
        if not all(callable(getattr(ext, n, None)) for n in ("compare_files", "pilot_summary", "bit_identical")):
            out["problems"].append("research.stage1.determinism_compare lacks compare_files / pilot_summary / "
                                   "bit_identical; built-in comparison used")
            ext = None
    except Exception as exc:  # noqa: BLE001  a broken module is reported, the built-in test still runs
        out["external_import_error"] = repr(exc)
        ext = None
    subdirs = sorted(p for p in glob.glob(os.path.join(base, "*")) if os.path.isdir(p) and ".stale." not in p)
    named = [p for p in subdirs if os.path.basename(p) in {x for pair in STAGE1_PAIRS for x in pair[:2]}]
    multi = [p for p in subdirs if p not in named and len(_find_cells(p)) >= 2]
    summary_json = os.path.join(base, "report_summary.json")
    stored = None
    if os.path.exists(summary_json):
        try:
            with open(summary_json) as f:
                stored = json.load(f)
        except (OSError, ValueError) as exc:
            out["problems"].append(f"{summary_json}: {exc}")
    code = None
    if named or os.path.exists(os.path.join(base, "report.json")):
        results, src = _stage1_named_pairs(base, ext, out)
        for r in results:
            out["pilots"].append({"pilot": r.get("label"), "a": r.get("a"), "b": r.get("b"),
                                  "verdict": r.get("verdict") or (r.get("requests") or {}).get("class"),
                                  "bit_identical": _bit_identical(r, ext), "method": src})
        if ext is not None:
            code, lines = ext.pilot_summary(results)
            out["method"] = f"research.stage1.determinism_compare.pilot_summary on {src}"
            if stored and stored.get("code") not in (None, code):
                out["problems"].append(f"report_summary.json says {stored.get('code')!r}, pilot_summary on the "
                                       f"pair results says {code!r}; the latter is used")
        elif stored and stored.get("code"):
            code, lines = stored["code"], list(stored.get("lines") or [])
            out["method"] = "determinism/report_summary.json (research.stage1.determinism_compare not importable)"
        else:
            code, lines = _builtin_pilot_code([r for r in results if r.get("label")])
            out["method"] = f"built-in replica of pilot_summary's rule on {src}"
        out["code"], out["lines"] = code, lines
        if code == "incomplete":  # the gate needs only the caching-off pair
            off = next((p for p in out["pilots"] if str(p["pilot"]).startswith("A3 vs A4")), None)
            if off is not None:
                code = "off_alone" if off["bit_identical"] else "fails"
                out["problems"].append("A1 vs A2 (caching on) missing: the gate is read from A3 vs A4 alone")
    for p in multi:  # older layout: one directory per pilot holding its cells
        entry = compare_pilot(p)
        entry["method"] = "built-in bit-identity test (directory holding two or more cells)"
        out["pilots"].append(entry)
    if code in PILOT_DECISIONS:
        out["decision"] = PILOT_DECISIONS[code]
    elif multi:
        bad = [e["pilot"] for e in out["pilots"] if e.get("bit_identical") is False]
        if bad:
            out["decision"] = (f"pilot(s) {', '.join(bad)} not bit-identical: {PILOT_DECISIONS['fails']}")
        elif all(e.get("bit_identical") for e in out["pilots"]):
            out["decision"] = ("every pilot is bit-identical: a campaign may start with "
                               "--no-enable-prefix-caching")
        else:
            out["decision"] = "undetermined: a pilot has no bit-identity verdict"
    elif code == "incomplete":
        why = [x for x in out["problems"] if x.startswith("A3 vs A4")]
        out["decision"] = ("undetermined: the pilot is incomplete ("
                           + (why[0] if why else "A3 vs A4, prefix caching off, has not run") + ")")
    else:
        out["note"] = f"no pilot cells in {base}"
        out["decision"] = "not applicable: no Stage 1 determinism pilot outputs"
    return out


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def analyse(campaign_dir, log_dir=None):
    campaign_dir = os.path.abspath(campaign_dir)
    missing = []
    cells = list_cells_safe(campaign_dir, missing)
    envs = {r: C.read_run(os.path.join(campaign_dir, r))["env"] for r in C.list_runs(campaign_dir)}
    loaded = {}

    def load(cell):
        if cell.key not in loaded:
            loaded[cell.key] = cell.load()
        return loaded[cell.key]

    comparisons = []
    keys = sorted({(c.run, c.universe) for c in cells},
                  key=lambda k: (k[0], C.UNIVERSE_ORDER.index(k[1]) if k[1] in C.UNIVERSE_ORDER else 99, k[1]))
    for spec in PAIR_SPECS:
        for run, uni in keys:
            ca, cb = C.find_cell(cells, run, uni, spec.a), C.find_cell(cells, run, uni, spec.b)
            if ca is None and cb is None:
                continue
            if ca is None or cb is None:
                if spec.kind != "rerun":
                    missing.append(f"{run}/{uni}: {spec.name} needs both cells "
                                   f"({spec.a if ca is None else spec.b} missing)")
                continue
            la, lb = load(ca), load(cb)
            if not la.get("decisions") or not lb.get("decisions"):
                missing.append(f"{run}/{uni}: {spec.name}: decisions.jsonl missing")
                continue
            comp = {"pair": spec.name, "kind": spec.kind, "run": run, "universe": uni, "a": spec.a, "b": spec.b,
                    "required_levels": list(spec.required),
                    "cells": {"a": _cell_meta(ca, la, envs.get(run, {})), "b": _cell_meta(cb, lb, envs.get(run, {}))}}
            comp.update(compare_pair(spec, la, lb))
            if ca.files.get("requests") and cb.files.get("requests"):
                comp["requests"] = compare_requests(C.read_jsonl(ca.files["requests"]),
                                                    C.read_jsonl(cb.files["requests"]))
            else:
                comp["requests"] = None
            anyl = comp["levels"]["any"]
            if comp.get("window_problem"):
                comp["gate_class"] = "undetermined"
                comp["gate_class_source"] = comp["window_problem"]
            elif comp["requests"] is not None:
                comp["gate_class"] = comp["requests"]["class"]
                comp["gate_class_source"] = "request log"
            else:
                comp["gate_class"] = anyl["class"] if anyl else ("none" if comp["n_months"] else "no_months")
                comp["gate_class_source"] = "decision log"
            comparisons.append(comp)
    jobs = {m["job"] for comp in comparisons for m in comp["cells"].values()}
    return {"campaign": campaign_dir, "comparisons": comparisons, "missing": missing,
            "vllm_flags": vllm_flags(log_dir, jobs), "log_dir": log_dir}


def decide(res):
    comps = [c for c in res["comparisons"] if c["n_months"] and c["kind"] != "rerun"]
    if not comps:
        return {"comparisons": 0}, "not applicable: no logically identical pair with decision logs"
    classes = collections.Counter(c["gate_class"] for c in comps)
    by_pair = {}
    for c in comps:
        by_pair.setdefault(c["pair"], collections.Counter())[c["gate_class"]] += 1
    ih = [f"{c['run']}/{c['universe']}/{c['pair']}" for c in comps if c["gate_class"] == "identical_history"]
    outcome = {"comparisons": len(comps), "classes": dict(classes), "by_pair": {k: dict(v) for k, v in by_pair.items()},
               "identical_history": ih}
    counts = ", ".join(f"{k} {v}" for k, v in sorted(classes.items()))
    if not ih and classes.get("undetermined", 0) == len(comps):
        # the rule's first branch needs evidence that identical histories reproduce; with every comparison
        # undetermined there is none, so the rule cannot be applied in either direction
        outcome["determinable"] = 0
        return outcome, (f"not applicable: all {len(comps)} comparisons are undetermined ({counts}), so there is no "
                         f"evidence either way that identical request histories reproduce. Read the pairs by hand; "
                         f"the Stage 1 pilot (stage1_pilot) is then the only determinism evidence.")
    if not ih:
        decision = (f"No pair shows an identical-history divergence ({counts}). Attribute the noise floor to request "
                    f"history under prefix caching: every new run uses --no-enable-prefix-caching, and the 2-cell "
                    f"bit-identical pilot (stage1_pilot) must pass before any campaign.")
        if classes.get("undetermined"):
            n_win = sum(1 for c in comps if c["gate_class"] == "undetermined" and c.get("window_problem"))
            n_mem = classes["undetermined"] - n_win
            why = []
            if n_mem:
                why.append(f"{n_mem} because the memory shown was not logged")
            if n_win:
                why.append(f"{n_win} because the ADAP records carry no governance.n_visible")
            decision += f" {classes['undetermined']} comparison(s) are undetermined ({'; '.join(why)})."
    else:
        decision = (f"{len(ih)} comparison(s) show an identical-history divergence ({', '.join(ih[:4])}"
                    f"{' ...' if len(ih) > 4 else ''}; {counts}): identical histories also diverge. Add a duplicate "
                    f"BASE cell (same asset order) to every study and report its gap as the noise floor.")
    return outcome, decision


def _fmt_level(lv):
    if not lv:
        return "none"
    return f"{lv['date']} {lv['element']} ({lv['class']})"


def markdown(res, stage1):
    lines = []
    comps = res["comparisons"]
    rows = []
    for spec in PAIR_SPECS:
        for run in sorted({c["run"] for c in comps if c["pair"] == spec.name}):
            cs = [c for c in comps if c["pair"] == spec.name and c["run"] == run]
            firsts = [c["levels"]["any"]["month_index"] + 1 for c in cs if c["levels"]["any"]]
            cls = collections.Counter(c["gate_class"] for c in cs)
            rows.append([spec.name, run, len(cs), sum(c["n_months"] for c in cs),
                         f"{min(firsts)}-{max(firsts)}" if firsts else "-",
                         sum(1 for c in cs if c["levels"]["round1"] is None),
                         ", ".join(f"{k} {v}" for k, v in sorted(cls.items()))])
    lines += md_table(["pair", "run", "universes", "months", "first divergence (month no.)",
                       "universes with no round-1 divergence", "first-divergence class"], rows)
    lines += ["", "First divergence per level (first 12 comparisons in order):", ""]
    rows = []
    for c in comps[:12]:
        rows.append([f"{c['run']}/{c['universe']}", c["pair"], c["n_months"], _fmt_level(c["levels"]["round1"]),
                     _fmt_level(c["levels"]["rounds"]), _fmt_level(c["levels"]["executed"]),
                     (c["history_differs_from"] or {}).get("date", "-"),
                     c["requests"]["class"] if c["requests"] else "-"])
    lines += md_table(["cell", "pair", "months", "round 1", "all rounds", "executed", "histories differ from",
                       "request log"], rows)
    if len(comps) > 12:
        lines.append(f"({len(comps) - 12} more comparisons in the JSON.)")
    flagged = [c for c in comps if c["gate_class"] in ("identical_history", "history_dependent")]
    if flagged:
        lines += ["", "Identical inputs with different outputs:"]
        for c in flagged[:6]:
            lv = c["levels"]["any"] or {}
            lines.append(f"- {c['run']}/{c['universe']} {c['pair']}: {c['gate_class']} at {lv.get('date')} "
                         f"{lv.get('element')} (source: {c['gate_class_source']})")
    jobs = {}
    for c in comps:
        for side in ("a", "b"):
            m = c["cells"][side]
            jobs.setdefault(c["run"], set()).add((m["job"], m["host"], m["vllm"]))
    lines += ["", "Jobs: " + "; ".join(f"{r}: " + ", ".join(f"job {j} on {h}" + (f" ({v})" if v else "")
                                                             for j, h, v in sorted(s, key=str))
                                       for r, s in sorted(jobs.items()))]
    flags = res.get("vllm_flags") or {}
    if flags:
        for job, v in list(flags.items())[:6]:
            if not v["files"]:
                lines.append(f"- vLLM log, job {job}: no log file with this job id in {res.get('log_dir')}")
                continue
            lines.append(f"- vLLM log, job {job}: version {v['version'] or '?'}, enable_prefix_caching="
                         f"{v['enable_prefix_caching'] or 'not printed'}"
                         + (f", command line {v['prefix_caching_flag']}" if v["prefix_caching_flag"] else "")
                         + f" ({', '.join(v['files'][:2])})")
        if len(flags) > 6:
            lines.append(f"- ({len(flags) - 6} more jobs in the JSON)")
    else:
        lines.append("vLLM flags: no --logs directory given; compare the jobs' log/run1_refresh_<job>.out by hand.")
    if stage1:
        lines += ["", f"Stage 1 pilot ({stage1['dir']}, rule stage1_pilot): {stage1['decision']}"
                  + (f" [code {stage1['code']}; {stage1['method']}]" if stage1.get("code") else "")]
        for p in stage1["pilots"][:6]:
            lines.append(f"- {p['pilot']}: bit-identical {p.get('bit_identical')}"
                         + (f"; {p['verdict']}" if p.get("verdict") else ""))
        for item in stage1.get("problems", [])[:3]:
            lines.append(f"- note: {item}")
        lines.append(f"- {stage1['concurrency']}")
    for item in res["missing"][:5]:
        lines.append(f"- missing: {item}")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--stage1", default=None, help="Stage 1 output dir (run_stage1.sh OUT_ROOT) holding determinism/")
    parser.add_argument("--logs", default=None, help="directory with the jobs' SLURM/vLLM logs")
    args = parser.parse_args(argv)
    res = analyse(args.campaign, args.logs)
    outcome, decision = decide(res)
    stage1 = summarise_stage1(args.stage1) if args.stage1 else None
    if stage1:
        outcome["stage1_pilot"] = stage1["decision"]
        res["stage1"] = stage1
    write_check(args.out, CHECK_ID, TITLE, outcome, decision, res, markdown(res, stage1))
    print(f"[{CHECK_ID}] {decision}")


if __name__ == "__main__":
    main()
