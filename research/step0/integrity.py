"""Step 0.1: run integrity.

    python3 -m research.step0.integrity --campaign C --out OUT

Reads every runK/git_diff_<job>.patch, lists the files and lines it changes,
and applies the 0.1 rule of research/step0/gates.md: a run whose patch touches
run code (ace_harness/{agents,memory,governance,autogov_v2,harnesses,
risk_harness,market,engine_monthly}.py or any ReAct/*.py file directly in
ReAct/) is excluded from 2024 inference; otherwise it is kept, flagged. Both
sides of a diff header are classified, so a rename or copy of a run-code file
counts as touching run code.

The rule is applied per SLURM job: the manifests' git_dirty is counted per
env.SLURM_JOB_ID, and a job with dirty manifests but no git_diff_<job>.patch
makes the run 'unverifiable' (read by hand), even when another job of the run
saved a harmless patch. ReAct cells record neither a job id nor git_dirty, so
they are covered only through the run's patches.

Also reports, per run: RUN_CONFIG, COMMIT, ENV files, the manifests' git_sha /
git_dirty / job / host, ReAct PROVENANCE commits, price_cache.sha256 against
the files on disk, and the asset order (canonical or shuffled) with the run-1
label positions.

Writes OUT/0.1_integrity.json and OUT/0.1_integrity.md.
"""
import argparse
import collections
import hashlib
import json
import os

from research.common import campaign as C
from research.step0.report import list_cells_safe, md_table, write_check

CHECK_ID = "0.1_integrity"
TITLE = "Run integrity (dirty-tree patches, commits, asset order)"
RUN_CODE_ACE = ("agents.py", "memory.py", "governance.py", "autogov_v2.py", "harnesses.py", "risk_harness.py",
                "market.py", "engine_monthly.py")
MAX_LINES = 40  # changed lines kept per file in the JSON
_SEVERITY = {"run_code": 2, "other_code": 1, "other": 0}


def classify_file(path):
    """'run_code' (the rule's list: the eight ace_harness files and any
    ReAct/*.py file directly in ReAct/), 'other_code' (any other .py) or 'other'."""
    p = path.replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    if p.startswith("ace_harness/") and p.count("/") == 1 and p.split("/")[1] in RUN_CODE_ACE:
        return "run_code"
    if p.startswith("ReAct/") and p.count("/") == 1 and p.endswith(".py"):
        return "run_code"
    if p.endswith(".py"):
        return "other_code"
    return "other"


def _strip_prefix(p):
    p = p.strip()
    if len(p) >= 2 and p[0] == '"' and p[-1] == '"':
        p = p[1:-1]
    return p[2:] if p.startswith(("a/", "b/")) else p


def _split_header(rest):
    """(a path, b path) of the text after 'diff --git '."""
    rest = rest.strip()
    if rest.startswith('"'):  # git quotes paths with unusual characters
        end = rest.find('" ', 1)
        if end > 0:
            return _strip_prefix(rest[:end + 1]), _strip_prefix(rest[end + 2:])
    cuts = [i for i in range(len(rest)) if rest.startswith(" b/", i)]
    if not cuts:
        parts = rest.split(" ", 1)
        return _strip_prefix(parts[0]), _strip_prefix(parts[1]) if len(parts) > 1 else None
    for i in cuts:  # same path on both sides (the common case), even with ' b/' inside the path
        a, b = rest[:i], rest[i + 1:]
        if _strip_prefix(a) == _strip_prefix(b):
            return _strip_prefix(a), _strip_prefix(b)
    return _strip_prefix(rest[:cuts[-1]]), _strip_prefix(rest[cuts[-1] + 1:])


def parse_patch(patch_path):
    """{file (new path): {"paths": every path the diff header names (a/ and b/
    sides, rename/copy from and to, ---/+++), "lines": changed lines}} of a git
    diff. Lines inside a hunk that start with '---' or '+++' are content."""
    out, cur, in_header = {}, None, False
    with open(patch_path, errors="replace") as f:
        for raw in f:
            line = raw.rstrip("\n")
            if line.startswith("diff --git "):
                a, b = _split_header(line[len("diff --git "):])
                cur = out.setdefault(b or a, {"paths": [], "lines": []})
                for p in (a, b):
                    if p and p not in cur["paths"]:
                        cur["paths"].append(p)
                in_header = True
                continue
            if cur is None:
                continue
            if in_header:
                p = None
                if line.startswith(("rename from ", "rename to ", "copy from ", "copy to ")):
                    p = line.split(" ", 2)[2]
                elif line.startswith(("--- ", "+++ ")):
                    p = None if line[4:].strip() == "/dev/null" else _strip_prefix(line[4:])
                elif line.startswith("@@"):
                    in_header = False
                if p and p not in cur["paths"]:
                    cur["paths"].append(p)
                continue
            if line.startswith(("+", "-")):
                cur["lines"].append(line)
    return out


def classify_paths(paths):
    """The most severe class over every path of one diff entry."""
    return max((classify_file(p) for p in paths), key=_SEVERITY.get, default="other")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _label(i):
    from ace_harness.market import anon_label
    return f"ASSET_{anon_label(i)}"


def audit_patches(run):
    """{job: {path, n_files, files {file: {class, n_changed, lines}}, run_code_touched, other_code_touched}}."""
    out = {}
    for job, path in sorted(run["patches"].items()):
        files = parse_patch(path)
        info = {"path": path, "bytes": os.path.getsize(path), "n_files": len(files), "files": {}}
        for name, entry in files.items():
            lines = entry["lines"]
            info["files"][name] = {"class": classify_paths(entry["paths"] or [name]), "n_changed": len(lines),
                                   "lines": lines[:MAX_LINES]}
            others = [p for p in entry["paths"] if p != name]
            if others:
                info["files"][name]["also_named"] = others  # rename / copy source
        # the run-code paths themselves (for a rename, the run-code side of it)
        info["run_code_touched"] = sorted({p for name, entry in files.items() for p in (entry["paths"] or [name])
                                           if classify_file(p) == "run_code"})
        info["other_code_touched"] = sorted(f for f, v in info["files"].items() if v["class"] == "other_code")
        info["other_touched"] = sorted(f for f, v in info["files"].items() if v["class"] == "other")
        out[job] = info
    return out


def audit_manifests(campaign_dir, run_name):
    """Counts over the run's cells: ace manifests (git_sha, git_dirty, status,
    job, host, data_hash per universe), git_dirty per SLURM job (by_job) and
    ReAct PROVENANCE commits."""
    problems = []
    cells = list_cells_safe(campaign_dir, problems, runs=[run_name])
    sha, dirty, status, jobs, hosts = (collections.Counter() for _ in range(5))
    by_job = collections.OrderedDict()
    data_hash = collections.defaultdict(set)
    prov = collections.Counter()
    n_ace = n_react = 0
    for cell in cells:
        if cell.kind == "react":
            n_react += 1
            if cell.files.get("provenance"):
                p = C.read_provenance(cell.files["provenance"])
                prov[p.get("commit")] += 1
            else:
                problems.append(f"{cell.universe}/{cell.sysdir}: no PROVENANCE")
            continue
        n_ace += 1
        if not cell.files.get("manifest"):
            problems.append(f"{cell.universe}/{cell.sysdir}: no manifest")
            continue
        with open(cell.files["manifest"]) as f:
            m = json.load(f)
        sha[m.get("git_sha")] += 1
        dirty[str(m.get("git_dirty"))] += 1
        status[m.get("status")] += 1
        job = (m.get("env") or {}).get("SLURM_JOB_ID")
        jobs[job] += 1
        bj = by_job.setdefault(str(job), {"cells": 0, "dirty": 0, "dirty_cells": []})
        bj["cells"] += 1
        if m.get("git_dirty") is True:
            bj["dirty"] += 1
            bj["dirty_cells"].append(f"{cell.universe}/{cell.sysdir}")
        hosts[m.get("host")] += 1
        if m.get("data_hash"):
            data_hash[cell.universe].add(m["data_hash"])
    return {
        "n_ace_cells": n_ace, "n_react_cells": n_react,
        "git_sha": dict(sha), "git_dirty": dict(dirty), "status": dict(status),
        "jobs": {str(k): v for k, v in jobs.items()}, "hosts": {str(k): v for k, v in hosts.items()},
        "by_job": dict(by_job),
        "provenance_commits": {str(k): v for k, v in prov.items()},
        "data_hash_consistent": {u: len(v) == 1 for u, v in data_hash.items()},
        "problems": problems,
    }


def audit_price_sha(campaign_dir, run):
    """price_cache.sha256 of the run against the files in C/price_cache."""
    cache = os.path.join(campaign_dir, "price_cache")
    listed = run["price_sha256"]
    out = {"n_listed": len(listed), "n_checked": 0, "missing": [], "mismatch": []}
    if not listed or not os.path.isdir(cache):
        out["note"] = "no price_cache.sha256" if not listed else "no price_cache directory"
        return out
    for name, digest in sorted(listed.items()):
        path = os.path.join(cache, os.path.basename(name))
        if not os.path.exists(path):
            out["missing"].append(name)
            continue
        out["n_checked"] += 1
        if _sha256(path) != digest:
            out["mismatch"].append(name)
    return out


def _env_summary(text):
    keep = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith(("job=", "GPU ", "model_snapshot=", "vllm==", "torch==")):
            keep.append(s)
    return keep


def unpatched_dirty_jobs(patches, manifests):
    """{job: {dirty, cells, dirty_cells}} for every job whose manifests record
    git_dirty=true and that has no git_diff_<job>.patch."""
    return {job: info for job, info in (manifests.get("by_job") or {}).items()
            if info.get("dirty") and job not in patches}


def _jobs_text(unpatched, max_cells=4):
    parts = []
    for job, info in unpatched.items():
        cells = info["dirty_cells"]
        shown = ", ".join(cells[:max_cells]) + (f" and {len(cells) - max_cells} more" if len(cells) > max_cells else "")
        parts.append(f"job {job} ({info['dirty']} dirty manifest(s): {shown})")
    return "; ".join(parts)


def run_verdict(run, patches, manifests):
    """'exclude' | 'unverifiable' | 'keep_flagged' | 'clean' and the reason.
    Applied per job: a dirty job without its own patch is not covered by
    another job's patch."""
    touched = sorted({f for p in patches.values() for f in p["run_code_touched"]})
    unpatched = unpatched_dirty_jobs(patches, manifests)
    if touched:
        reason = f"patch touches run code: {', '.join(touched)}"
        if unpatched:
            reason += f"; also dirty with no saved patch: {_jobs_text(unpatched)}"
        return "exclude", reason
    if unpatched:
        reason = f"git_dirty=true but no git_diff_<job>.patch saved for {_jobs_text(unpatched)}"
        if patches:
            reason += f" (the saved patch(es) of job(s) {', '.join(sorted(patches))} touch no run code)"
        return "unverifiable", reason
    if patches:
        return "keep_flagged", "dirty tree; patches touch no run-code file"
    return "clean", "no patch; no manifest records a dirty tree"


def analyse(campaign_dir):
    campaign_dir = os.path.abspath(campaign_dir)
    runs = C.list_runs(campaign_dir)
    info = {r: C.read_run(os.path.join(campaign_dir, r)) for r in runs}
    # canonical reference: a run with label seed 0 (RUN_CONFIG), else the first run
    ref = next((r for r in runs if info[r]["label_seed"] == 0), runs[0] if runs else None)
    per_run, verdicts = {}, {}
    for r in runs:
        run = info[r]
        patches = audit_patches(run)
        manifests = audit_manifests(campaign_dir, r)
        verdict, reason = run_verdict(run, patches, manifests)
        verdicts[r] = (verdict, reason)
        commits = {c.get("commit") for c in run["commits"]} - {None}
        cfg_commit = run["run_config"].get("commit")
        sha_set = set(manifests["git_sha"]) - {None}
        consistent = {
            "run_config_vs_commit_file": (not commits) or (cfg_commit in commits and len(commits) == 1),
            "manifests_vs_run_config": (not sha_set) or sha_set == {cfg_commit},
            "provenance_vs_run_config": (not manifests["provenance_commits"])
            or set(manifests["provenance_commits"]) == {cfg_commit},
        }
        order = run["asset_order"]
        if r == ref:
            kind = "canonical" if run["label_seed"] == 0 else f"reference (label seed {run['label_seed']})"
        else:
            ref_order = info[ref]["asset_order"]
            same = all(order.get(u) == ref_order.get(u) for u in set(order) | set(ref_order))
            kind = "same as " + ref if same else "shuffled"
        per_run[r] = {
            "label_seed": run["label_seed"], "run_config": run["run_config"], "commits": run["commits"],
            "env": {job: _env_summary(text) for job, text in run["env"].items()},
            "patches": patches, "manifests": manifests, "consistency": consistent,
            "price_sha256": audit_price_sha(campaign_dir, run), "risk_tuner": run["risk_tuner"],
            "asset_order": order, "order_kind": kind, "verdict": verdict, "reason": reason,
        }
    # label positions: for each universe and ticker, its label in every run
    universes = []
    for r in runs:
        for u in info[r]["asset_order"]:
            if u not in universes:
                universes.append(u)
    universes.sort(key=lambda u: (C.UNIVERSE_ORDER.index(u) if u in C.UNIVERSE_ORDER else 99, u))
    positions = {}
    for u in universes:
        tick = list(info[ref]["asset_order"].get(u, [])) if ref else []
        for r in runs:
            tick += [t for t in info[r]["asset_order"].get(u, []) if t not in tick]
        positions[u] = {t: {r: (_label(info[r]["asset_order"][u].index(t))
                                if t in info[r]["asset_order"].get(u, []) else None) for r in runs} for t in tick}
    return {"campaign": campaign_dir, "runs": runs, "reference_run": ref, "per_run": per_run,
            "label_positions": positions, "verdicts": verdicts}


def decide(res):
    verdicts = res["verdicts"]
    if not verdicts:
        return {}, "not applicable: no runK directories found"
    outcome = {}
    for r, (v, _) in verdicts.items():
        pr = res["per_run"][r]
        outcome[r] = {"verdict": v,
                      "run_code_touched": sorted({f for p in pr["patches"].values() for f in p["run_code_touched"]}),
                      "files_touched": sorted({f for p in pr["patches"].values() for f in p["files"]})}
        unpatched = unpatched_dirty_jobs(pr["patches"], pr["manifests"])
        if unpatched:
            outcome[r]["dirty_jobs_without_patch"] = {j: i["dirty"] for j, i in unpatched.items()}
    parts = []
    excluded = [r for r, (v, _) in verdicts.items() if v == "exclude"]
    kept = [r for r, (v, _) in verdicts.items() if v == "keep_flagged"]
    unver = [r for r, (v, _) in verdicts.items() if v == "unverifiable"]
    clean = [r for r, (v, _) in verdicts.items() if v == "clean"]
    if excluded:
        rest = [r for r in res["runs"] if r not in excluded]
        parts.append(f"Exclude {', '.join(excluded)} from all 2024 inference (patch touches run code); "
                     f"report {', '.join(rest) or 'no run'} as the 2024 numbers")
    if kept:
        others = [r for r in res["runs"] if r not in kept and r not in excluded]
        text = f"Keep {', '.join(kept)}, flagged as run on a dirty tree (its patch touches no run code)"
        if others:
            text += f", and show the {', '.join(others)} results alongside"
        parts.append(text)
    if unver:
        parts.append("Rule cannot be applied to " + "; ".join(
            f"{r} ({_jobs_text(unpatched_dirty_jobs(res['per_run'][r]['patches'], res['per_run'][r]['manifests']))}"
            f", no patch saved)" for r in unver) + ": read by hand before use")
    if clean and not (excluded or kept or unver):
        parts.append("No run has a dirty-tree patch: keep every run")
    for r in kept + unver:  # gates.md: every other file a patch touches is read by hand
        pr = res["per_run"][r]
        code = sorted({f for p in pr["patches"].values() for f in p["other_code_touched"]})
        rest = sorted({f for p in pr["patches"].values() for f in p["other_touched"]})
        if code or rest:
            parts.append(f"{r}'s patches also touch, to read by hand: "
                         + ", ".join([f"{f} (code)" for f in code] + rest))
    return outcome, "; ".join(parts) + "."


def markdown(res):
    lines = []
    rows = []
    for r in res["runs"]:
        p = res["per_run"][r]
        files = sorted({f for x in p["patches"].values() for f in x["files"]})
        rc = sorted({f for x in p["patches"].values() for f in x["run_code_touched"]})
        m = p["manifests"]
        rows.append([r, p["label_seed"], p["order_kind"], len(p["patches"]), ", ".join(files) or "-",
                     ", ".join(rc) or "none", ",".join(f"{k}:{v}" for k, v in m["git_dirty"].items()) or "-",
                     p["verdict"]])
    lines += md_table(["run", "seed", "order", "patches", "files touched", "run code touched", "git_dirty",
                       "verdict"], rows)
    lines.append("")
    for r in res["runs"]:
        for job, pinfo in res["per_run"][r]["patches"].items():
            lines.append(f"Patch {r}/git_diff_{job}.patch ({pinfo['n_files']} file(s)):")
            for name, f in list(pinfo["files"].items())[:6]:
                shown = "; ".join(f["lines"][:4]) + (" ..." if f["n_changed"] > 4 else "")
                also = f" (also named: {', '.join(f['also_named'])})" if f.get("also_named") else ""
                lines.append(f"- `{name}`{also} [{f['class']}], {f['n_changed']} changed line(s): `{shown}`")
        pr = res["per_run"][r]
        jobs = pr["manifests"].get("by_job") or {}
        if len(jobs) > 1 or any(v["dirty"] for v in jobs.values()):
            lines.append(f"{r} manifests by job: " + ", ".join(
                f"{j}: {v['dirty']}/{v['cells']} dirty" + (" (patch saved)" if j in pr["patches"] else
                                                           " (NO patch)" if v["dirty"] else "")
                for j, v in jobs.items()))
    lines.append("")
    rows = []
    for r in res["runs"]:
        p = res["per_run"][r]
        c, m, ps = p["consistency"], p["manifests"], p["price_sha256"]
        rows.append([r, p["run_config"].get("commit", "-")[:10],
                     ",".join(f"{(k or 'None')[:10]}:{v}" for k, v in m["git_sha"].items()) or "-",
                     "yes" if all(c.values()) else "NO: " + ",".join(k for k, v in c.items() if not v),
                     f"{m['n_ace_cells']}/{m['n_react_cells']}",
                     ",".join(f"{k}:{v}" for k, v in m["jobs"].items()) or "-",
                     f"{ps['n_checked']}/{ps['n_listed']}" + (f", {len(ps['mismatch'])} mismatch" if ps["mismatch"]
                                                              else "") + (f", {len(ps['missing'])} missing"
                                                                          if ps["missing"] else "")])
    lines += md_table(["run", "RUN_CONFIG commit", "manifest git_sha:n", "commits agree", "ace/react cells",
                       "jobs:n", "price sha256 ok/listed"], rows)
    lines.append("")
    lines.append(f"Label positions (first three labels, reference run {res['reference_run']}):")
    rows = []
    for u, pos in res["label_positions"].items():
        firsts = []
        for r in res["runs"]:
            order = res["per_run"][r]["asset_order"].get(u, [])
            firsts.append(" ".join(order[:3]) or "-")
        rows.append([u] + firsts)
    lines += md_table(["universe"] + [f"{r} A B C" for r in res["runs"]], rows)
    probs = [f"{r}: {x}" for r in res["runs"] for x in res["per_run"][r]["manifests"]["problems"]]
    if probs:
        lines += ["", "Problems: " + "; ".join(probs[:10]) + (" ..." if len(probs) > 10 else "")]
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    res = analyse(args.campaign)
    outcome, decision = decide(res)
    results = {k: v for k, v in res.items() if k != "verdicts"}
    write_check(args.out, CHECK_ID, TITLE, outcome, decision, results, markdown(res))
    print(f"[{CHECK_ID}] {decision}")


if __name__ == "__main__":
    main()
