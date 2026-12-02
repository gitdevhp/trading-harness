"""Compare two LLM request logs call by call (Stage 1 determinism pilot).

    python3 -m research.stage1.determinism_compare A B [--label TEXT] [--out FILE.md] [--append]

A and B are request logs written by ace_harness.llm_client (run_monthly
--log_requests writes <stem>_requests.jsonl), or cell directories holding
exactly one *_requests.jsonl. Calls are compared by position in the file.
Each line carries req_sha (hash of model, messages, temperature, max_tokens,
stop) and resp_sha (hash of the raw reply).

What is reported:
  first_nondeterministic   first call whose request is identical in A and B
                           but whose reply differs: the server answered the
                           same request differently
  first_diverged           first call whose request differs: from here on the
                           two runs no longer ask the same thing
  counts                   same request and same reply / same request and a
                           different reply / different request, over the calls
                           both logs have
  verdict                  one line, from the rule below

Verdict rule (fixed before any log exists):
  IDENTICAL          both logs have the same length and every request and
                     reply match.
  NONDETERMINISTIC   some call had an identical request and a different reply
                     before any request differed.
  INPUTS DIFFER      a request differs although every earlier call matched in
                     request and reply, so something other than the server's
                     replies changed (prices, code, prompts, state).
  PREFIX             all common calls match but one log has more calls (for
                     example an unfinished run).

When the cell's decisions.jsonl sits next to the log, the call index is mapped
to its decision date (from each record's tokens.calls) and the first decision
date whose executed weights differ is reported, with both final NAVs.

--out writes markdown; a JSON list with the same content goes next to it
(FILE with .json). --append adds a section to an existing report instead of
replacing it.

derive_snapshot() (used by run_stage1.sh) builds the price snapshot for a
shorter backtest window from the campaign snapshot without downloading.
"""
import argparse
import glob
import json
import os

_REQ_SUFFIX = "_requests.jsonl"


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

def resolve_log(path):
    """A request-log file path; a directory must hold exactly one *_requests.jsonl."""
    if os.path.isdir(path):
        cands = sorted(p for p in glob.glob(os.path.join(path, "*" + _REQ_SUFFIX)) if ".stale." not in p)
        if len(cands) != 1:
            raise FileNotFoundError(f"{path}: expected one *{_REQ_SUFFIX}, found {len(cands)}: {cands}")
        return cands[0]
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return path


def read_log(path):
    """Records of a request log, in file order. An unparseable last line (a
    run killed while writing) is dropped; an unparseable line elsewhere raises."""
    with open(path, encoding="utf-8") as f:
        lines = [ln for ln in f.read().split("\n") if ln.strip()]
    out = []
    for k, line in enumerate(lines):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            if k == len(lines) - 1:
                break
            raise ValueError(f"{path}: line {k + 1} is not JSON")
    for k, rec in enumerate(out):
        if "req_sha" not in rec or "resp_sha" not in rec:
            raise ValueError(f"{path}: line {k + 1} has no req_sha/resp_sha (not an llm_client request log)")
    return out


def _sidecar(log_path, suffix):
    if not log_path.endswith(_REQ_SUFFIX):
        return None
    p = log_path[:-len(_REQ_SUFFIX)] + suffix
    return p if os.path.exists(p) else None


def _read_jsonl(path):
    with open(path) as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def call_dates(log_path, n_calls):
    """[decision date of call i] from the decisions.jsonl next to the log
    (cumulative tokens.calls per record), or None when it is missing or the
    counts do not add up to the log's length."""
    dec = _sidecar(log_path, "_decisions.jsonl")
    if not dec:
        return None
    dates = []
    for rec in _read_jsonl(dec):
        calls = int(((rec.get("tokens") or {}).get("calls")) or 0)
        dates.extend([rec.get("date")] * calls)
    return dates if len(dates) == n_calls else None


def _decisions_summary(log_path):
    dec = _sidecar(log_path, "_decisions.jsonl")
    res = _sidecar(log_path, "_results.json")
    out = {"decisions": None, "final_nav": None}
    if dec:
        out["decisions"] = [(r.get("date"), r.get("executed")) for r in _read_jsonl(dec)]
    if res:
        with open(res) as f:
            daily = json.load(f)
        if isinstance(daily, list) and daily:
            out["final_nav"] = float(daily[-1]["portfolio_value"])
    return out


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def _call_info(rec, i, dates):
    info = {"index": i, "role": rec.get("role"), "n_messages": rec.get("n_messages"),
            "finish_reason": rec.get("finish_reason"), "prompt_tokens": rec.get("prompt_tokens"),
            "completion_tokens": rec.get("completion_tokens")}
    if dates is not None:
        info["decision_date"] = dates[i]
    return info


def compare(a, b, dates_a=None, dates_b=None):
    """Compare two lists of request-log records. Returns a dict with n_a,
    n_b, n_compared, counts, first_nondeterministic, first_diverged,
    identical_prefix, verdict_code and verdict."""
    n = min(len(a), len(b))
    same_both = same_req_diff_resp = diff_req = 0
    first_nondet = first_div = None
    prefix = None
    for i in range(n):
        ra, rb = a[i], b[i]
        if ra["req_sha"] == rb["req_sha"]:
            if ra["resp_sha"] == rb["resp_sha"]:
                same_both += 1
            else:
                same_req_diff_resp += 1
                if first_nondet is None:
                    first_nondet = i
        else:
            diff_req += 1
            if first_div is None:
                first_div = i
        if prefix is None and (ra["req_sha"] != rb["req_sha"] or ra["resp_sha"] != rb["resp_sha"]):
            prefix = i
    prefix = n if prefix is None else prefix

    def side(i):
        if i is None:
            return None
        return {"a": _call_info(a[i], i, dates_a), "b": _call_info(b[i], i, dates_b)}

    out = {
        "n_a": len(a), "n_b": len(b), "n_compared": n,
        "counts": {"same_request_same_reply": same_both, "same_request_different_reply": same_req_diff_resp,
                   "different_request": diff_req},
        "identical_prefix": prefix,
        "first_nondeterministic": side(first_nondet),
        "first_diverged": side(first_div),
    }
    code, text = verdict(out)
    out["verdict_code"], out["verdict"] = code, text
    return out


def _where(info):
    s = f"call {info['index']} ({info.get('role')}"
    if info.get("decision_date"):
        s += f", decision {info['decision_date']}"
    return s + ")"


def verdict(result):
    """(code, one-line text) from the rule in the module docstring."""
    nd, dv = result["first_nondeterministic"], result["first_diverged"]
    n_a, n_b, n = result["n_a"], result["n_b"], result["n_compared"]
    if nd is not None and (dv is None or nd["a"]["index"] < dv["a"]["index"]):
        text = (f"NONDETERMINISTIC: the same request got a different reply at {_where(nd['a'])}, after "
                f"{nd['a']['index']} identical calls")
        if dv is not None:
            text += f"; the request histories then diverge from {_where(dv['a'])}"
        return "nondeterministic", text
    if dv is not None:
        return "inputs_differ", (f"INPUTS DIFFER: every earlier call matched in request and reply, but the request "
                                 f"at {_where(dv['a'])} differs (prices, code, prompts or state changed, not the "
                                 f"server's replies)")
    if n_a != n_b:
        longer = "A" if n_a > n_b else "B"
        return "prefix", (f"PREFIX: the first {n} calls match exactly in request and reply; log {longer} has "
                          f"{abs(n_a - n_b)} more calls (an unfinished run?)")
    if n == 0:
        return "empty", "EMPTY: both logs have no calls"
    return "identical", f"IDENTICAL: all {n} requests and replies match"


def compare_decisions(path_a, path_b):
    """First decision date with different executed weights (exact equality),
    and both final NAVs, when decisions.jsonl / results.json sit next to the logs."""
    sa, sb = _decisions_summary(path_a), _decisions_summary(path_b)
    out = {"final_nav_a": sa["final_nav"], "final_nav_b": sb["final_nav"], "first_executed_difference": None,
           "n_decisions_a": None, "n_decisions_b": None, "n_executed_identical": None}
    if sa["decisions"] is None or sb["decisions"] is None:
        return out
    da, db = sa["decisions"], sb["decisions"]
    out["n_decisions_a"], out["n_decisions_b"] = len(da), len(db)
    same = 0
    for (d1, e1), (d2, e2) in zip(da, db):
        if d1 == d2 and e1 == e2:
            same += 1
        elif out["first_executed_difference"] is None:
            out["first_executed_difference"] = d1 if d1 == d2 else f"{d1} vs {d2}"
    out["n_executed_identical"] = same
    if out["first_executed_difference"] is None and len(da) != len(db):
        out["first_executed_difference"] = "length differs"
    return out


def compare_files(path_a, path_b, label=None):
    """compare() on two log files (or cell directories), plus file info and
    the decision-level comparison."""
    pa, pb = resolve_log(path_a), resolve_log(path_b)
    a, b = read_log(pa), read_log(pb)
    out = compare(a, b, call_dates(pa, len(a)), call_dates(pb, len(b)))
    out.update(label=label, a=os.path.abspath(pa), b=os.path.abspath(pb), decisions=compare_decisions(pa, pb))
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _fmt_call(side):
    if side is None:
        return "none"
    a, b = side["a"], side["b"]
    s = _where(a)
    if a.get("completion_tokens") is not None or b.get("completion_tokens") is not None:
        s += f"; completion tokens A {a.get('completion_tokens')}, B {b.get('completion_tokens')}"
    if a.get("finish_reason") != b.get("finish_reason"):
        s += f"; finish_reason A {a.get('finish_reason')}, B {b.get('finish_reason')}"
    return s


def to_markdown(result):
    c, d = result["counts"], result.get("decisions") or {}
    title = result.get("label") or "A vs B"
    lines = [f"## {title}", "", f"- A: `{result.get('a')}` ({result['n_a']} calls)",
             f"- B: `{result.get('b')}` ({result['n_b']} calls)", f"- Verdict: {result['verdict']}", "",
             "| measure | value |", "|---|---|",
             f"| calls compared | {result['n_compared']} |",
             f"| identical leading calls (request and reply) | {result['identical_prefix']} |",
             f"| same request, same reply | {c['same_request_same_reply']} |",
             f"| same request, different reply | {c['same_request_different_reply']} |",
             f"| different request | {c['different_request']} |",
             f"| first call with the same request and a different reply | {_fmt_call(result['first_nondeterministic'])} |",
             f"| first call with a different request | {_fmt_call(result['first_diverged'])} |"]
    if d.get("n_decisions_a") is not None:
        lines.append(f"| decisions with identical executed weights | {d['n_executed_identical']} of "
                     f"{d['n_decisions_a']} (A) / {d['n_decisions_b']} (B) |")
        lines.append(f"| first decision with different executed weights | {d['first_executed_difference'] or 'none'} |")
    if d.get("final_nav_a") is not None and d.get("final_nav_b") is not None:
        lines.append(f"| final NAV A / B | {d['final_nav_a']:,.2f} / {d['final_nav_b']:,.2f} |")
    return "\n".join(lines) + "\n"


def write_report(results, out_path, append=False, title="Determinism pilot (Stage 1, exploratory)"):
    """Write (or append to) the markdown report and its JSON twin."""
    json_path = os.path.splitext(out_path)[0] + ".json"
    previous = []
    if append and os.path.exists(json_path):
        with open(json_path) as f:
            previous = json.load(f)
    md_exists = append and os.path.exists(out_path)
    with open(out_path, "a" if md_exists else "w") as f:
        if not md_exists:
            f.write(f"# {title}\n\nCalls are compared by position in the request logs. The verdict rule is in "
                    f"research/stage1/determinism_compare.py.\n\n")
        for r in results:
            f.write(to_markdown(r) + "\n")
    with open(json_path, "w") as f:
        json.dump(previous + list(results), f, indent=2)
    return out_path, json_path


# ---------------------------------------------------------------------------
# Price snapshot for a shorter window
# ---------------------------------------------------------------------------

def derive_snapshot(src_dir, dst_dir, tickers, start, end, source="ace", full_start="2024-01-01",
                    full_end="2024-12-31"):
    """Write the price_cache files a start..end backtest reads, cut from the
    full_start..full_end snapshot in src_dir: the same frames, keeping rows
    before the shorter window's download end (yfinance's end is exclusive).
    Never downloads. A file already in dst_dir must equal the cut exactly.
    Returns the written (or verified) paths."""
    import pandas as pd
    from research.common.campaign import price_cache_path, price_window
    lo_full, _ = price_window(source, full_start, full_end)
    lo, hi = price_window(source, start, end)
    if lo != lo_full:
        raise ValueError(f"window {start}..{end} starts its download at {lo}, the snapshot at {lo_full}")
    os.makedirs(dst_dir, exist_ok=True)
    out = []
    for t in tickers:
        src = price_cache_path(src_dir, source, t, full_start, full_end)
        if not os.path.exists(src):
            raise FileNotFoundError(f"{src} is not in the snapshot")
        df = pd.read_pickle(src)
        cut = df[df.index < pd.Timestamp(hi)]
        dst = price_cache_path(dst_dir, source, t, start, end)
        if os.path.exists(dst):
            if not pd.read_pickle(dst).equals(cut):
                raise ValueError(f"{dst} exists and differs from the cut of {src}")
        else:
            tmp = dst + ".tmp"
            cut.to_pickle(tmp)
            os.replace(tmp, dst)
        out.append(dst)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description="Compare two LLM request logs call by call.")
    p.add_argument("a", help="request log (*_requests.jsonl) or a cell directory holding one")
    p.add_argument("b", help="request log (*_requests.jsonl) or a cell directory holding one")
    p.add_argument("--label", default=None, help="section title, e.g. 'A1 vs A2 (prefix caching on)'")
    p.add_argument("--out", default=None, help="markdown report; FILE.json gets the same content")
    p.add_argument("--append", action="store_true", help="add a section to an existing --out report")
    args = p.parse_args(argv)
    result = compare_files(args.a, args.b, label=args.label or f"{os.path.basename(os.path.normpath(args.a))} vs "
                                                              f"{os.path.basename(os.path.normpath(args.b))}")
    print(f"[{result['label']}] {result['verdict']}")
    if args.out:
        md, js = write_report([result], args.out, append=args.append)
        print(f"report: {md} ({js})")
    return result


if __name__ == "__main__":
    main()
