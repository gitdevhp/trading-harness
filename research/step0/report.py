"""Step 0 output layer: the gates file, the per-check JSON/MD writer every
Step 0 module can use, and the combined report.

    python3 -m research.step0.report OUT [--campaign C]   ->  OUT/REPORT.md

Output convention (shared by every Step 0 module):
    OUT/<id>.json = {"check": id, "title": str,
                     "gate": {"rule": <quoted from gates.md>, "outcome": <measured values>,
                              "decision": <what the rule says now, or "not applicable: ...">},
                     "results": {...}}
    OUT/<id>.md   a human summary of at most about 60 lines.

Helpers for modules:
    gate_rule(check_id)            the quoted rule of a check in gates.md
    gates_info()                   path, sha256, committed?, matches the committed version?
    write_check(out, id, title, outcome, decision, results, md_lines)
    jsonable(obj), fnum(x, nd), md_table(headers, rows)
"""
import argparse
import datetime
import glob
import hashlib
import json
import math
import os
import re
import subprocess

STEP0_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(STEP0_DIR))
GATES_PATH = os.path.join(STEP0_DIR, "gates.md")

# report order; anything else found in OUT is appended after these, sorted
CHECK_ORDER = ("0.1_integrity", "0.2_fallbacks", "0.3_determinism", "0.4_ladder", "0.5_memory",
               "0.5b_lesson_backtest", "0.6_regimes", "0.7_same_state_noise", "0.8_protocol_cost", "power")
# module -> check id it writes (run_step0.sh error logs are named by module)
MODULE_CHECKS = {
    "integrity": "0.1_integrity", "fallback_audit": "0.2_fallbacks", "divergence": "0.3_determinism",
    "ladder": "0.4_ladder", "memory_mechanism": "0.5_memory", "lesson_backtest": "0.5b_lesson_backtest",
    "regime_evidence": "0.6_regimes", "regime_evidence_excl_run1": "0.6_regimes_excl_run1",
    "regime_evidence_lag1": "0.6_regimes_lag1", "same_state_noise": "0.7_same_state_noise",
    "protocol_cost": "0.8_protocol_cost", "power": "power",
}
MISSING_RULE = "MISSING: no quoted rule under this id in research/step0/gates.md"


# ---------------------------------------------------------------------------
# gates.md
# ---------------------------------------------------------------------------

_HEADING = re.compile(r"^##\s+([0-9A-Za-z_.]+)\s*$")


def load_gates(path=GATES_PATH):
    """{check_id: rule text} from gates.md: the '>' lines under each '## <id>'
    heading, one rule sentence group per line."""
    rules, current = {}, None
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            m = _HEADING.match(line)
            if m:
                current = m.group(1)
                continue
            if line.startswith("## ") or line.startswith("# "):
                current = None
                continue
            if current and line.startswith(">"):
                rules.setdefault(current, []).append(line[1:].strip())
    return {k: "\n".join(v) for k, v in rules.items()}


def gate_rule(check_id, path=GATES_PATH):
    """The quoted rule of check_id (a variant id such as 0.6_regimes_lag1
    falls back to its base id 0.6_regimes)."""
    rules = load_gates(path) if os.path.exists(path) else {}
    if check_id in rules:
        return rules[check_id]
    for base in sorted(rules, key=len, reverse=True):
        if check_id.startswith(base + "_"):
            return rules[base]
    return MISSING_RULE


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=False).stdout.strip()
    except OSError:
        return ""


def gates_info(path=GATES_PATH):
    """{path, sha256, commit, commit_time, committed, matches_commit}: whether
    gates.md is committed and the working copy equals the committed version."""
    with open(path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    rel = os.path.relpath(path, REPO_ROOT)
    log = _git("log", "-1", "--format=%H %cI", "--", rel).split()
    committed = bool(log)
    status = _git("status", "--porcelain", "--", rel)
    return {"path": rel, "sha256": sha, "commit": log[0] if log else None,
            "commit_time": log[1] if len(log) > 1 else None, "committed": committed,
            "matches_commit": committed and not status}


def amendments(path=GATES_PATH):
    """Text of the Amendments section ('None.' when there are none)."""
    with open(path) as f:
        text = f.read()
    m = re.search(r"^## Amendments\s*$(.*)", text, re.M | re.S)
    return m.group(1).strip() if m else ""


# ---------------------------------------------------------------------------
# Campaign listing that never crashes on one bad cell
# ---------------------------------------------------------------------------

def list_cells_safe(campaign_dir, problems=None, **filters):
    """research.common.campaign.list_cells, but a cell directory that cannot be
    read (e.g. two results files and no default one) is skipped and named in
    `problems` instead of aborting the whole listing."""
    from research.common import campaign as C
    problems = problems if problems is not None else []
    try:
        return C.list_cells(campaign_dir, **filters)
    except (ValueError, FileNotFoundError):
        pass
    runs, unis, sysdirs = filters.get("runs"), filters.get("universes"), filters.get("sysdirs")
    order_key = list(C.SYSDIRS)
    cells = []
    for run in C.list_runs(campaign_dir):
        if runs is not None and run not in runs:
            continue
        run_dir = os.path.join(campaign_dir, run)
        order = C.read_asset_order(run_dir) if os.path.exists(os.path.join(run_dir, "ASSET_ORDER")) else {}
        names = sorted((u for u in os.listdir(run_dir) if os.path.isdir(os.path.join(run_dir, u))),
                       key=lambda u: (C.UNIVERSE_ORDER.index(u) if u in C.UNIVERSE_ORDER else 99, u))
        for uni in names:
            if unis is not None and uni not in unis:
                continue
            subs = [s for s in os.listdir(os.path.join(run_dir, uni))
                    if s in C.SYSDIRS and os.path.isdir(os.path.join(run_dir, uni, s))]
            for sysdir in sorted(subs, key=order_key.index):
                if sysdirs is not None and sysdir not in sysdirs:
                    continue
                try:
                    cells.append(C.Cell(campaign_dir, run, uni, sysdir, tickers=order.get(uni),
                                        tag=filters.get("tag")))
                except (ValueError, FileNotFoundError) as exc:
                    problems.append(f"{run}/{uni}/{sysdir}: skipped ({exc})")
    return cells


# ---------------------------------------------------------------------------
# JSON / markdown helpers
# ---------------------------------------------------------------------------

def jsonable(obj):
    """Plain JSON types: numpy scalars and arrays converted, NaN and inf -> None,
    tuples -> lists, sets -> sorted lists, other objects -> str."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return [jsonable(v) for v in sorted(obj, key=str)]
    try:
        import numpy as np
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return jsonable(float(obj))
        if isinstance(obj, np.ndarray):
            return jsonable(obj.tolist())
    except ImportError:  # pragma: no cover
        pass
    return str(obj)


def fnum(x, nd=2, signed=False):
    """Rounded number for markdown; '-' for None/NaN."""
    if x is None:
        return "-"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not math.isfinite(v):
        return "-"
    return f"{v:+.{nd}f}" if signed else f"{v:.{nd}f}"


def md_table(headers, rows):
    def cell(v):
        return str(v).replace("|", "/").replace("\n", " ")
    out = ["| " + " | ".join(cell(h) for h in headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows]
    return out


def write_check(out_dir, check_id, title, outcome, decision, results, md_lines, rule=None):
    """Write OUT/<check_id>.json and OUT/<check_id>.md and return the JSON dict.
    rule defaults to gate_rule(check_id). The md gets a title line and a gate
    block in front of md_lines."""
    os.makedirs(out_dir, exist_ok=True)
    rule = gate_rule(check_id) if rule is None else rule
    data = {"check": check_id, "title": title,
            "gate": {"rule": rule, "outcome": outcome, "decision": decision},
            "results": results}
    data = jsonable(data)
    with open(os.path.join(out_dir, f"{check_id}.json"), "w") as f:
        json.dump(data, f, indent=1, sort_keys=False)
        f.write("\n")
    md = [f"## {check_id}: {title}", "", "**Rule (gates.md).** " + " ".join(rule.split("\n")), "",
          f"**Decision.** {decision}", ""] + list(md_lines)
    with open(os.path.join(out_dir, f"{check_id}.md"), "w") as f:
        f.write("\n".join(md).rstrip() + "\n")
    return data


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _order_key(check_id):
    for i, base in enumerate(CHECK_ORDER):
        if check_id == base:
            return (i, 0, check_id)
        if check_id.startswith(base + "_"):
            return (i, 1, check_id)
    return (len(CHECK_ORDER), 0, check_id)


def _rounded(obj, nd=3):
    if isinstance(obj, float):
        return round(obj, nd)
    if isinstance(obj, dict):
        return {k: _rounded(v, nd) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rounded(v, nd) for v in obj]
    return obj


def _short(value, limit=400):
    """One-line text for a table cell (floats rounded to 3 decimals)."""
    if isinstance(value, str):
        text = value
    elif isinstance(value, dict):
        parts = []
        for k, v in value.items():
            if isinstance(v, float):
                v = fnum(v, 3)
            elif isinstance(v, (dict, list)):
                v = json.dumps(_rounded(jsonable(v)), separators=(",", ":"))
            parts.append(f"{k}={v}")
        text = "; ".join(parts)
    else:
        text = json.dumps(_rounded(jsonable(value)), separators=(",", ":"))
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 3] + "..."


def _norm(text):
    return " ".join(str(text).split())


def rule_quoted(rule, check_id):
    """True when every rule text in a check's gate.rule (a string, or the
    values of a dict / items of a list) appears verbatim (up to whitespace) in
    the gates.md rule of that check."""
    official = gate_rule(check_id)
    if official == MISSING_RULE:
        return False
    texts = list(rule.values()) if isinstance(rule, dict) else list(rule) if isinstance(rule, list) else [rule]
    return all(isinstance(t, str) and _norm(t) and _norm(t) in _norm(official) for t in texts)


_LABEL = re.compile(r"(?:^|(?<=\.\s)|(?<=;\s))([A-Z][A-Za-z0-9 ()/+-]{0,40}):\s")


def _action(body):
    """The part of a sub-decision after its last ': ' (what to do, without the numbers before it)."""
    return " ".join(str(body).rsplit(": ", 1)[-1].split()).rstrip(".")


def decision_parts(decision):
    """{label: action} of a decision: dict keys, or 'Label: ...: action.' sentences,
    else {'': action}."""
    if isinstance(decision, dict):
        return {str(k): _action(v) for k, v in decision.items()}
    text = decision if isinstance(decision, str) else json.dumps(jsonable(decision), sort_keys=True)
    marks = [(m.start(1), m.group(1)) for m in _LABEL.finditer(text)]
    if not marks:
        return {"": _action(text)}
    parts = {}
    for i, (pos, label) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        parts[label] = _action(text[pos + len(label) + 1:end].strip().rstrip(";"))
    return parts


def variant_differences(checks):
    """[(base id, variant id, label, base action, variant action)] for every
    sub-decision that differs between a check and its variants (e.g.
    0.6_regimes vs 0.6_regimes_excl_run1)."""
    by_id = {cid: data for cid, data, _ in checks}
    out = []
    for base in CHECK_ORDER:
        if base not in by_id:
            continue
        bparts = decision_parts((by_id[base].get("gate") or {}).get("decision"))
        for cid in sorted(c for c in by_id if c.startswith(base + "_")):
            vparts = decision_parts((by_id[cid].get("gate") or {}).get("decision"))
            for label in [k for k in bparts if k in vparts]:
                if bparts[label] != vparts[label]:
                    out.append((base, cid, label, bparts[label], vparts[label]))
    return out


UNDETERMINED_PRIMARY = ("undetermined: 0.1 could not apply its rule to run1 (dirty manifests without a saved "
                        "patch); read run1 by hand before choosing between 0.6_regimes and 0.6_regimes_excl_run1")


def primary_regime_variant(checks):
    """'0.6_regimes' or '0.6_regimes_excl_run1' from 0.1's verdict on run1
    (gates.md 0.6); UNDETERMINED_PRIMARY when 0.1 found run1 unverifiable;
    None without a 0.1 verdict on run1."""
    for cid, data, _ in checks:
        if cid == "0.1_integrity":
            oc = (data.get("gate") or {}).get("outcome") or {}
            verdict = (oc.get("run1") or {}).get("verdict") if isinstance(oc, dict) else None
            if verdict is None:
                return None
            if verdict == "unverifiable":
                return UNDETERMINED_PRIMARY
            return "0.6_regimes_excl_run1" if verdict == "exclude" else "0.6_regimes"
    return None


def _demote(md):
    """Shift every markdown heading down one level when the summary uses '# '
    headings, so each check nests under the report's own '##' level. A
    summary that starts with its own '## <id>: title' line keeps that line,
    and any later '##' heading in it becomes '###', so a check's sub-sections
    never read as separate checks in REPORT.md."""
    lines = md.splitlines()
    if any(ln.startswith("# ") for ln in lines):
        return "\n".join("#" + ln if ln.startswith("#") else ln for ln in lines)
    if not lines or not lines[0].startswith("## "):
        return md
    return "\n".join([lines[0]] + ["#" + ln if ln.startswith("## ") else ln for ln in lines[1:]])


def collect(out_dir):
    """[(check_id, data, md_text or None)] for every OUT/*.json written by a check."""
    found = []
    for path in glob.glob(os.path.join(out_dir, "*.json")):
        try:
            with open(path) as f:
                data = json.load(f)
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or "gate" not in data:
            continue
        check_id = os.path.splitext(os.path.basename(path))[0]
        md_path = os.path.join(out_dir, check_id + ".md")
        md = None
        if os.path.exists(md_path):
            with open(md_path) as f:
                md = f.read()
        found.append((check_id, data, md))
    found.sort(key=lambda t: _order_key(t[0]))
    return found


def failed_modules(out_dir):
    """{check id: module} for every module with an OUT/errors/<module>.log."""
    out = {}
    for path in glob.glob(os.path.join(out_dir, "errors", "*.log")):
        module = os.path.splitext(os.path.basename(path))[0]
        out[MODULE_CHECKS.get(module, module)] = module
    return out


def failed_note(module):
    return (f"FAILED in this run (see errors/{module}.log): this output is incomplete or left over from an "
            f"earlier run, so its decision does not count.")


def errors(out_dir):
    """[(module, check id, last lines of the log)] from OUT/errors/*.log."""
    out = []
    for path in sorted(glob.glob(os.path.join(out_dir, "errors", "*.log"))):
        module = os.path.splitext(os.path.basename(path))[0]
        with open(path, errors="replace") as f:
            lines = [ln.rstrip() for ln in f.read().splitlines() if ln.strip()]
        out.append((module, MODULE_CHECKS.get(module, module), lines[-6:]))
    return out


def build_report(out_dir, campaign=None):
    checks = collect(out_dir)
    if campaign is None:
        for _, data, _ in checks:
            c = (data.get("results") or {}).get("campaign")
            if c:
                campaign = c
                break
    sha = _git("rev-parse", "HEAD") or "unknown"
    dirty = bool(_git("status", "--porcelain", "--untracked-files=no"))
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        g = gates_info()
    except OSError:
        g = None
    lines = ["# Step 0 report", "",
             f"- Campaign: `{campaign or 'unknown'}`",
             f"- Output directory: `{os.path.abspath(out_dir)}`",
             f"- Analysis code: git `{sha}`" + (" (working tree has uncommitted changes)" if dirty else ""),
             f"- Generated: {now}"]
    if g:
        state = ("committed in " + g["commit"][:12] + f" at {g['commit_time']}, working copy matches"
                 if g["matches_commit"] else
                 "committed, but the working copy DIFFERS from the committed version" if g["committed"] else
                 "NOT COMMITTED: these outputs do not count as pre-registered")
        lines.append(f"- gates.md: sha256 `{g['sha256'][:16]}`, {state}")
        amend = amendments()
        lines.append(f"- gates.md amendments: {amend if amend else 'None.'}"
                     if len(amend) < 200 else "- gates.md amendments: see the end of gates.md")
    lines += ["", "## Gate outcomes", ""]
    rows, unquoted = [], []
    failed = failed_modules(out_dir)
    for check_id, data, _ in checks:
        gate = data.get("gate") or {}
        mark = ""
        if not rule_quoted(gate.get("rule", ""), check_id):
            mark = " (*)"
            unquoted.append(check_id)
        decision = _short(gate.get("decision", ""), 400)
        if check_id in failed:
            decision = failed_note(failed[check_id]) + " " + decision
        rows.append([check_id, _short(gate.get("rule", ""), 300) + mark, _short(gate.get("outcome", ""), 300),
                     decision])
    lines += md_table(["check", "rule", "outcome", "decision"], rows) if rows else ["No check outputs found."]
    if unquoted:
        lines += ["", "(*) The rule this check reports is not quoted verbatim from research/step0/gates.md "
                      f"({', '.join(unquoted)}). The gates.md text is the one that applies; read the decision "
                      "against it."]
    ids = {cid for cid, _, _ in checks}
    if any(cid.startswith("0.6_regimes") for cid in ids):
        primary = primary_regime_variant(checks)
        lines += ["", "Primary 0.6 variant (gates.md 0.6, from 0.1's verdict on run1): "
                  + (f"`{primary}`" if primary and primary.startswith("0.6_") else primary if primary
                     else "unknown (no 0.1_integrity output)") + "."]
    diffs = variant_differences(checks)
    if diffs:
        lines += ["", "Decisions that differ between variants of a check (flagged as gates.md 0.6 requires):", ""]
        lines += md_table(["check", "variant", "rule", "decision (base)", "decision (variant)"],
                          [[b, v, lab or "-", _short(x, 160), _short(y, 160)] for b, v, lab, x, y in diffs])
    for check_id, data, md in checks:
        lines += ["", "---", ""]
        if md:
            lines.append(_demote(md.rstrip()))
        else:
            lines += [f"## {check_id}: {data.get('title', '')}", "", "(no .md summary was written)"]
        if check_id in failed:
            lines += ["", f"**{failed_note(failed[check_id])}**"]
    errs = errors(out_dir)
    lines += ["", "---", "", "## Checks that failed to run", ""]
    if errs:
        for module, check_id, tail in errs:
            lines.append(f"- `{module}` ({check_id}): see `errors/{module}.log`")
            lines += [f"    {t}" for t in tail]
    else:
        lines.append("None.")
    path = os.path.join(out_dir, "REPORT.md")
    with open(path, "w") as f:
        f.write("\n".join(lines).rstrip() + "\n")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Combine Step 0 outputs into OUT/REPORT.md")
    parser.add_argument("out", help="Step 0 output directory")
    parser.add_argument("--campaign", default=None, help="campaign path for the header (default: from the outputs)")
    args = parser.parse_args(argv)
    path = build_report(args.out, args.campaign)
    print(path)


if __name__ == "__main__":
    main()
