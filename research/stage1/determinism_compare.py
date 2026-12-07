"""Compare two LLM request logs call by call (Stage 1 determinism pilot).

    python3 -m research.stage1.determinism_compare A B [--label TEXT] [--out FILE.md] [--append]
    python3 -m research.stage1.determinism_compare pilot-summary FILE.md
    python3 -m research.stage1.determinism_compare derive-snapshot --src DIR --dst DIR
        --tickers T1 T2 ... --start 2024-01-01 --end 2024-06-30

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

pilot-summary appends the outcome of gate stage1_pilot (research/step0/gates.md,
quoted in the report; pilot_summary()) to a report built from the pairs
"A1 vs A2" (on), "A3 vs A4" (off), "A1 vs A3" and "B1 vs B3" (run_stage1.sh
JOB=determinism). Only A3 vs A4 enters the gate; the other pairs are
information only. The pilot does not choose the caching setting for new runs:
gate 0.3_determinism does.

derive-snapshot (derive_snapshot(), used by run_stage1.sh) builds the price
files of a shorter backtest window from the full-year snapshot without
downloading: the same frames, cut at the shorter window's download end.
"""
import argparse
import glob
import json
import os
import sys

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
    out = {"decisions": None, "final_nav": None, "daily_nav": None}
    if dec:
        out["decisions"] = [(r.get("date"), r.get("executed")) for r in _read_jsonl(dec)]
    if res:
        with open(res) as f:
            daily = json.load(f)
        if isinstance(daily, list) and daily:
            out["final_nav"] = float(daily[-1]["portfolio_value"])
            out["daily_nav"] = [(r.get("date"), r.get("portfolio_value")) for r in daily]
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
    both final NAVs and whether the daily NAV is identical on every day, when
    decisions.jsonl / results.json sit next to the logs (None when missing)."""
    sa, sb = _decisions_summary(path_a), _decisions_summary(path_b)
    out = {"final_nav_a": sa["final_nav"], "final_nav_b": sb["final_nav"], "first_executed_difference": None,
           "n_decisions_a": None, "n_decisions_b": None, "n_executed_identical": None,
           "nav_identical": (sa["daily_nav"] == sb["daily_nav"])
           if sa["daily_nav"] is not None and sb["daily_nav"] is not None else None}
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
    if d.get("nav_identical") is not None:
        lines.append(f"| daily NAV identical on every day | {'yes' if d['nav_identical'] else 'no'} |")
    lines.append(f"| bit-identical (hashes, executed weights, daily NAV) | {'yes' if bit_identical(result) else 'no'} |")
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


# ---------------------------------------------------------------------------
# Pilot summary (run_stage1.sh JOB=determinism)
# ---------------------------------------------------------------------------

GATES_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "step0", "gates.md")
PILOT_GATE_ID = "stage1_pilot"
PILOT_NOTE = ("Only A3 vs A4 (the same HARNESS+DEBATER cell twice on one server with prefix caching off, B3 in "
              "between) enters the stage1_pilot rule. A1 vs A2, A1 vs A3 and B1 vs B3 are information only: no "
              "rule uses them. This pilot does not choose the caching setting: gate 0.3_determinism decides "
              "whether new runs use --no-enable-prefix-caching, and stage1_pilot is the precondition for any "
              "campaign that does. The concurrency part of stage1_pilot (one cell alone vs alongside 3 others) is "
              "not run by this job, so by that rule concurrent serving is not used.")
# Pair labels run_stage1.sh uses; the summary looks results up by these prefixes.
PILOT_ON, PILOT_OFF, PILOT_ON_OFF, PILOT_MEMORY = "A1 vs A2", "A3 vs A4", "A1 vs A3", "B1 vs B3"
# pilot_summary codes (research/step0/divergence.py maps them too) -> the gate's outcome
PILOT_GATE = {"off_only": "pass", "both": "pass", "off_alone": "pass", "fails": "fail", "incomplete": "incomplete"}


def gate_rule(gate_id=PILOT_GATE_ID, path=GATES_PATH):
    """The rule of gate_id as registered in research/step0/gates.md: the
    quoted lines ('>') under the heading '## <gate_id>'. None when the file or
    the heading is missing."""
    if not os.path.exists(path):
        return None
    lines, inside = [], False
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("#"):
                inside = line.strip() == f"## {gate_id}"
                continue
            if inside and line.startswith(">"):
                lines.append(line[1:].strip())
    return "\n".join(lines) if lines else None


def bit_identical(result):
    """research/step0/gates.md (stage1_pilot): identical request and reply
    hashes for every call (verdict IDENTICAL), identical executed weights in
    every decision, and identical daily NAV. Missing sidecars count as not
    shown identical."""
    d = result.get("decisions") or {}
    return (result.get("verdict_code") == "identical" and d.get("n_decisions_a") is not None
            and d.get("n_executed_identical") == d.get("n_decisions_a") == d.get("n_decisions_b")
            and d.get("nav_identical") is True)


def pilot_summary(results):
    """(code, lines) for the stage1_pilot gate, from the per-pair results.

    The gate (research/step0/gates.md, stage1_pilot, registered before any
    pilot log exists) reads one pair: A3 vs A4, the same cell run twice on one
    server with prefix caching off. It passes when that pair is bit-identical
    (bit_identical: identical request and reply hashes for every call,
    identical executed weights, identical daily NAV):
      * passes: a campaign may run with --no-enable-prefix-caching;
      * fails: do not start that campaign; take the 0.3 branch for
        identical-history divergence (a duplicate BASE cell in every study,
        its gap reported as the noise floor);
      * A3 vs A4 missing: incomplete.
    The code also names what the information-only pair A1 vs A2 showed
    (off_only: it is not bit-identical; both: it is; off_alone: it is
    missing), so research/step0/divergence.py can map it; PILOT_GATE gives the
    gate outcome of each code. Nothing here picks the caching setting for new
    runs: that is gate 0.3_determinism."""
    def find(prefix):
        hits = [r for r in results if str(r.get("label") or "").startswith(prefix)]
        return hits[-1] if hits else None

    on, off, on_off, mem = find(PILOT_ON), find(PILOT_OFF), find(PILOT_ON_OFF), find(PILOT_MEMORY)
    lines = []
    for name, r in (("the gate's pair: prefix caching off, same history (A3 vs A4)", off),
                    ("information only: prefix caching on, same history (A1 vs A2)", on),
                    ("information only: on vs off, intra cell (A1 vs A3)", on_off),
                    ("information only: on vs off, memory cell (B1 vs B3)", mem)):
        lines.append(f"- {name}: {r['verdict'] if r else 'not run'}"
                     + (f" (bit-identical: {'yes' if bit_identical(r) else 'no'})" if r else ""))
    if off is None:
        return "incomplete", ["stage1_pilot INCOMPLETE: A3 vs A4 (prefix caching off) has not been compared."] + lines
    if bit_identical(off):
        code = "off_alone" if on is None else ("both" if bit_identical(on) else "off_only")
        head = ("stage1_pilot PASSES: A3 vs A4 (prefix caching off) is bit-identical, so a campaign may run with "
                "--no-enable-prefix-caching. Whether new runs use it is decided by gate 0.3_determinism.")
    else:
        code = "fails"
        head = ("stage1_pilot FAILS: A3 vs A4 (prefix caching off) is not bit-identical. Do not start a campaign "
                "with --no-enable-prefix-caching; take the 0.3 branch for identical-history divergence (a duplicate "
                "BASE cell in every study, its gap reported as the noise floor).")
    return code, [head] + lines


def write_pilot_summary(report_md):
    """Append the pilot summary to report_md, reading the pair results from
    its JSON twin; also writes <report>_summary.json (code, gate, lines, the
    quoted rule and the SHA-256 of the gates.md it was read from)."""
    import hashlib
    json_path = os.path.splitext(report_md)[0] + ".json"
    with open(json_path) as f:
        results = json.load(f)
    code, lines = pilot_summary(results)
    rule = gate_rule()
    gates_sha = None
    if os.path.exists(GATES_PATH):
        with open(GATES_PATH, "rb") as f:
            gates_sha = hashlib.sha256(f.read()).hexdigest()
    quoted = "\n".join("> " + ln for ln in rule.split("\n")) if rule else \
        f"> (rule {PILOT_GATE_ID} not found in {GATES_PATH})"
    with open(report_md, "a") as f:
        f.write(f"## Pilot summary (gate {PILOT_GATE_ID})\n\nThe rule as registered in research/step0/gates.md "
                f"(sha256 {gates_sha}):\n\n{quoted}\n\n{PILOT_NOTE}\n\n" + "\n".join(lines) + "\n")
    with open(os.path.splitext(report_md)[0] + "_summary.json", "w") as f:
        json.dump({"code": code, "gate": PILOT_GATE[code], "lines": lines, "note": PILOT_NOTE, "rule": rule,
                   "gates_path": GATES_PATH, "gates_sha256": gates_sha}, f, indent=2)
    return code, lines


def _main_derive(argv):
    p = argparse.ArgumentParser(prog="determinism_compare derive-snapshot",
                                description="Write the price files of a shorter window, cut from a full "
                                            "snapshot (never downloads).")
    p.add_argument("--src", required=True, help="snapshot holding the full-window files")
    p.add_argument("--dst", required=True, help="directory to write the shorter window's files to")
    p.add_argument("--tickers", nargs="+", required=True)
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--full_start", default="2024-01-01")
    p.add_argument("--full_end", default="2024-12-31")
    p.add_argument("--source", default="ace")
    args = p.parse_args(argv)
    out = derive_snapshot(args.src, args.dst, args.tickers, args.start, args.end, source=args.source,
                          full_start=args.full_start, full_end=args.full_end)
    print(f"[derive-snapshot] {len(out)} files for {args.start}..{args.end} in {args.dst}")
    return out


def _main_summary(argv):
    p = argparse.ArgumentParser(prog="determinism_compare pilot-summary",
                                description="Append the prefix-caching pilot summary to a report.")
    p.add_argument("report", help="report.md written by the pair comparisons (its .json twin is read)")
    args = p.parse_args(argv)
    code, lines = write_pilot_summary(args.report)
    print(f"[pilot-summary] {lines[0]}")
    return code


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "derive-snapshot":
        return _main_derive(argv[1:])
    if argv and argv[0] == "pilot-summary":
        return _main_summary(argv[1:])
    p = argparse.ArgumentParser(description="Compare two LLM request logs call by call. Subcommands: "
                                            "derive-snapshot, pilot-summary (see --help of each).")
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
