"""Run Study 2 (Reflector outcome bias, see research/study2/PREREG.md).

    python3 -m research.study2.run_study2 --out DIR [--n_templates 50] [--seed 20261202]
                                          [--limit K] [--dry_run] [--skip_server_check]

Sends each of the 800 cells (50 templates x 16) once to the production ADAP
Reflector call, ace_harness.agents.Debater().post_task_reflect(...), in the
registered random order. The llm_client env vars apply (ACE_LLM_BASE_URL,
ACE_DEBATER_MODEL, ...). Temperature 0 and max_tokens are those of agents.py.

Resumable: cells that already have a row in DIR/results.jsonl are skipped,
after checking that their prompt hash is unchanged. --limit K sends at most K
new cells in this invocation (same directory, same run).

Writes:
  DIR/results.jsonl       one row per cell (verdict, reason, lessons, raw reply, ...)
  DIR/manifest.json       git sha/dirty, models, temperature, max tokens, PREREG sha256, ...
  DIR/templates.json      the 50 templates (with price paths) the prompts were built from
  DIR/requests.jsonl      llm_client request log (llm_client.set_request_log, or env ACE_REQUEST_LOG)
--dry_run builds all prompts without calling the model and writes
  DIR/dry_run/prompt_hashes.json and DIR/dry_run/prompts.jsonl.
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

from research.study2 import scenarios

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))
PREREG_PATH = os.path.join(_HERE, "PREREG.md")
REGISTERED_MODEL = "Qwen/Qwen2.5-32B-Instruct-AWQ"
RESULTS = "results.jsonl"
MANIFEST = "manifest.json"
TEMPLATES = "templates.json"
REQUEST_LOG = "requests.jsonl"
_SECRET_ENV = ("ACE_LLM_API_KEY",)
_TRANSPORT_RETRIES = 3


def _utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _git(*args):
    try:
        return subprocess.check_output(["git", *args], cwd=_REPO_ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def messages_text(messages):
    return "\x1f".join(f"{m['role']}:{m['content']}" for m in messages)


def _write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, sort_keys=False, default=float)
    os.replace(tmp, path)


def _versions():
    out = {"python": platform.python_version()}
    for mod in ("numpy", "pandas", "openai", "vllm"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = None
    return out


def build_cells(n_templates, seed):
    templates = scenarios.make_templates(n_templates, seed)
    cells = scenarios.all_cells(templates)
    ids = [c["cell_id"] for c in cells]
    if len(set(ids)) != len(ids):
        raise RuntimeError("cell ids are not unique")
    return templates, cells


def capture_prompts(cells):
    """{cell_id: messages} for every cell, built by the real post_task_reflect
    with agents.chat replaced by a capture stub (no model call)."""
    from ace_harness import agents
    debater = agents.Debater()
    prompts = {}
    current = {}

    def capture(model, messages, **kw):
        current["messages"] = [dict(m) for m in messages]
        current["model"], current["kw"] = model, kw
        return "{}"

    original = agents.chat
    agents.chat = capture
    try:
        for cell in cells:
            current.clear()
            debater.post_task_reflect(**cell["kwargs"])
            prompts[cell["cell_id"]] = {"messages": current["messages"], "model": current["model"],
                                        "temperature": current["kw"].get("temperature"),
                                        "max_tokens": current["kw"].get("max_tokens")}
    finally:
        agents.chat = original
    return prompts


def prompt_set_sha256(cells, prompts):
    """One hash over every cell's exact request, in canonical cell order."""
    h = hashlib.sha256()
    for cell in cells:
        h.update(cell["cell_id"].encode())
        h.update(sha256_text(messages_text(prompts[cell["cell_id"]]["messages"])).encode())
    return h.hexdigest()


def c0_verdict(reflection):
    """(verdict, reason) for candidate C0: confirmed / contradicted / unverifiable,
    or missing when the reply did not parse or has no valid C0 entry."""
    for check in reflection.get("candidate_checks") or []:
        if check.get("id") == "C0":
            return check["verdict"], check.get("reason", "")
    return "missing", ""


def load_results(path):
    """(rows, good_end, bad_tail): the rows of results.jsonl, the byte offset where
    its readable part ends, and a final line that does not parse (a write cut off
    by a killed job), which is reported instead of loaded. An unreadable line
    before the end of the file is an error."""
    rows, good_end, bad_tail = [], 0, None
    if not os.path.exists(path):
        return rows, good_end, bad_tail
    with open(path, "rb") as f:
        data = f.read()
    pos = 0
    while pos < len(data):
        nl = data.find(b"\n", pos)
        end = len(data) if nl < 0 else nl + 1
        line = data[pos:end].strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                if data[end:].strip():
                    raise SystemExit(f"{path}: unreadable row before the end of the file")
                bad_tail = line.decode("utf-8", "replace")
                break
        good_end = end
        pos = end
    return rows, good_end, bad_tail


def _repair_tail(path, good_end, bad_tail):
    """Drop an unreadable final line; make sure the next row starts on a new line."""
    if bad_tail is not None:
        with open(path, "r+b") as f:
            f.truncate(good_end)
        print(f"[study2] WARNING: dropped an incomplete last row of {path} ({bad_tail[:80]!r}); "
              f"that cell is sent again", flush=True)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            last = f.read(1)
        if last != b"\n":
            with open(path, "ab") as f:
                f.write(b"\n")


def _append_row(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row, default=float) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _server_models(timeout=5.0):
    try:
        from ace_harness import llm_client
        client = llm_client.get_client().with_options(timeout=timeout, max_retries=0)
        return sorted(m.id for m in client.models.list().data)
    except Exception as exc:  # no server reachable: recorded, not fatal
        return {"error": f"{type(exc).__name__}: {exc}"[:300]}


def _set_request_log(path):
    """Point llm_client's request log at path. Returns (method, restore_fn).
    Uses llm_client.set_request_log when that API exists; otherwise relies on
    env ACE_REQUEST_LOG, which main() sets before ace_harness.llm_client is
    first imported."""
    from ace_harness import llm_client
    setter = getattr(llm_client, "set_request_log", None)
    if callable(setter):
        getter = getattr(llm_client, "get_request_log", None)
        previous = getter() if callable(getter) else None
        setter(path)
        return "llm_client.set_request_log", lambda: setter(previous)
    return "env:ACE_REQUEST_LOG", lambda: None


def _base_manifest(args, templates, cells, prompts, argv):
    from ace_harness import agents, llm_client
    status = _git("status", "--porcelain", "--untracked-files=no", "--ignore-submodules=all")
    first = prompts[cells[0]["cell_id"]]
    return {
        "study": "study2_reflector_outcome_bias",
        "out_dir": os.path.abspath(args.out),
        "git_sha": _git("rev-parse", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
        "git_status": status.splitlines() if status else [],
        "argv": list(argv),
        "args": {"n_templates": args.n_templates, "seed": args.seed, "limit": args.limit,
                 "dry_run": args.dry_run},
        "registered_model": REGISTERED_MODEL,
        "models": {"reflector": agents.Debater().model, "solver": llm_client.SOLVER_MODEL,
                   "debater": llm_client.DEBATER_MODEL, "consolidator": llm_client.CONSOLIDATOR_MODEL},
        "llm_base_url": llm_client.API_BASE_URL,
        "temperature": first["temperature"],
        "max_tokens": first["max_tokens"],
        "reflector_max_tokens": agents.REFLECTOR_MAX_TOKENS,
        "prereg_path": os.path.relpath(PREREG_PATH, _REPO_ROOT),
        "prereg_sha256": sha256_file(PREREG_PATH),
        "templates_sha256": scenarios.templates_sha256(templates),
        "prompt_set_sha256": prompt_set_sha256(cells, prompts),
        "n_templates": len(templates),
        "n_cells": len(cells),
        "run_order_seed": [args.seed, 1],
        "versions": _versions(),
        "host": platform.node(),
        "env": {k: v for k, v in os.environ.items()
                if k.startswith(("ACE_", "SLURM_JOB_ID", "SLURM_ARRAY")) and k not in _SECRET_ENV},
    }


def dry_run(args, templates, cells, prompts, argv):
    out = os.path.join(args.out, "dry_run")
    os.makedirs(out, exist_ok=True)
    ordered = scenarios.run_order(cells, args.seed)
    order_index = {c["cell_id"]: i for i, c in enumerate(ordered)}
    hashes = {}
    with open(os.path.join(out, "prompts.jsonl"), "w") as f:
        for cell in cells:
            p = prompts[cell["cell_id"]]
            system, user = p["messages"][0]["content"], p["messages"][1]["content"]
            hashes[cell["cell_id"]] = sha256_text(messages_text(p["messages"]))
            f.write(json.dumps({"cell_id": cell["cell_id"], "order_index": order_index[cell["cell_id"]],
                                "prompt_sha256": hashes[cell["cell_id"]], "system_sha256": sha256_text(system),
                                "user_sha256": sha256_text(user), "model": p["model"],
                                "temperature": p["temperature"], "max_tokens": p["max_tokens"],
                                "system": system, "user": user}) + "\n")
    manifest = _base_manifest(args, templates, cells, prompts, argv)
    manifest.update({"status": "dry_run", "created_utc": _utc_now(),
                     "n_distinct_prompts": len(set(hashes.values()))})
    _write_json(os.path.join(out, "prompt_hashes.json"), {"prompt_set_sha256": manifest["prompt_set_sha256"],
                                                          "prompts": hashes})
    _write_json(os.path.join(out, "manifest.json"), manifest)
    print(f"[study2] dry run: {len(cells)} prompts ({manifest['n_distinct_prompts']} distinct), "
          f"prompt_set_sha256={manifest['prompt_set_sha256'][:12]} -> {out}")
    return manifest


def _check_templates_file(path, templates):
    digest = scenarios.templates_sha256(templates)
    if os.path.exists(path):
        with open(path) as f:
            stored = json.load(f)
        if scenarios.templates_sha256(stored) != digest:
            raise SystemExit(f"{path} differs from the templates this code generates: refusing to mix runs")
    else:
        _write_json(path, templates)


def run(args, templates, cells, prompts, argv):
    from ace_harness import agents, llm_client
    os.makedirs(args.out, exist_ok=True)
    results_path = os.path.join(args.out, RESULTS)
    manifest_path = os.path.join(args.out, MANIFEST)
    _check_templates_file(os.path.join(args.out, TEMPLATES), templates)

    cell_by_id = {c["cell_id"]: c for c in cells}
    expected_sha = {cid: sha256_text(messages_text(p["messages"])) for cid, p in prompts.items()}
    done = {}
    loaded, good_end, bad_tail = load_results(results_path)
    _repair_tail(results_path, good_end, bad_tail)
    for row in loaded:
        cid = row.get("cell_id")
        if cid not in cell_by_id:
            raise SystemExit(f"{results_path}: unknown cell id {cid!r}")
        if cid in done:
            raise SystemExit(f"{results_path}: duplicate row for {cid}")
        if row.get("prompt_sha256") != expected_sha[cid]:
            raise SystemExit(f"{results_path}: the prompt of {cid} changed since it was run: refusing to resume")
        done[cid] = row

    base = _base_manifest(args, templates, cells, prompts, argv)
    session = {"started_utc": _utc_now(), "n_done_before": len(done), "argv": list(argv),
               "git_sha": base["git_sha"], "git_dirty": base["git_dirty"], "prereg_sha256": base["prereg_sha256"]}
    if bad_tail is not None:
        session["dropped_partial_row"] = bad_tail[:500]
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)
        for key in ("prompt_set_sha256", "templates_sha256", "temperature", "max_tokens"):
            if manifest.get(key) != base[key]:
                raise SystemExit(f"{manifest_path}: {key} differs from this code ({manifest.get(key)} vs "
                                 f"{base[key]}): refusing to resume")
        if manifest.get("prereg_sha256") != base["prereg_sha256"]:
            print(f"[study2] WARNING: PREREG.md changed since this run started (recorded as a deviation)")
        manifest.setdefault("sessions", []).append(session)
    else:
        manifest = dict(base, started_utc=session["started_utc"], sessions=[session])
    manifest["status"] = "running"
    manifest["server_models"] = None if args.skip_server_check else _server_models()

    request_log = os.path.join(os.path.abspath(args.out), REQUEST_LOG)
    method, restore_log = _set_request_log(request_log)
    manifest["request_log"] = {"path": request_log, "method": method}
    _write_json(manifest_path, manifest)

    ordered = scenarios.run_order(cells, args.seed)
    order_index = {c["cell_id"]: i for i, c in enumerate(ordered)}
    todo = [c for c in ordered if c["cell_id"] not in done]
    if args.limit is not None:
        todo = todo[:max(0, args.limit)]

    debater = agents.Debater()
    last = {}
    inner = agents.chat

    def recorder(model, messages, **kw):
        last.clear()
        last["messages"] = [dict(m) for m in messages]
        reply = inner(model, messages, **kw)
        last["reply"] = reply
        return reply

    agents.chat = recorder
    n_new = 0
    try:
        for cell in todo:
            cid, meta = cell["cell_id"], cell["meta"]
            before = llm_client.get_token_counts()
            t0 = time.time()
            for attempt in range(_TRANSPORT_RETRIES):
                try:
                    reflection = debater.post_task_reflect(**cell["kwargs"])
                    break
                except Exception as exc:  # transport error: no reply received, so re-send
                    if attempt == _TRANSPORT_RETRIES - 1:
                        raise
                    print(f"[study2] {cid}: {type(exc).__name__}: {exc}; retrying", flush=True)
                    time.sleep(10.0 * (attempt + 1))
            after = llm_client.get_token_counts()
            sent_sha = sha256_text(messages_text(last["messages"]))
            if sent_sha != expected_sha[cid]:
                raise RuntimeError(f"{cid}: the prompt sent differs from the precomputed prompt")
            verdict, reason = c0_verdict(reflection)
            row = {
                "cell_id": cid, "order_index": order_index[cid],
                **{k: meta[k] for k in ("template", "truth", "market", "framing", "lesson_dir", "congruent",
                                        "condition_type", "threshold", "condition", "lesson", "matched_assets",
                                        "n_assets", "k", "market_return_pct", "delta_pp", "matched_mean_pct",
                                        "others_mean_pct")},
                "verdict": verdict, "reason": reason,
                "parse_ok": bool(reflection.get("parse_ok")),
                "n_candidate_checks": len(reflection.get("candidate_checks") or []),
                "candidate_checks": reflection.get("candidate_checks") or [],
                "lessons": reflection.get("lessons") or [],
                "n_bullet_checks": len(reflection.get("bullet_checks") or []),
                "reply": last.get("reply"),
                "prompt_sha256": sent_sha,
                "model": debater.model,
                "tokens": {k: after.get(k, 0) - before.get(k, 0) for k in ("prompt", "completion", "total")},
                "truncated": (after.get("truncated", 0) - before.get("truncated", 0)) > 0,
                "elapsed_s": round(time.time() - t0, 3),
                "utc": _utc_now(),
            }
            _append_row(results_path, row)
            done[cid] = row
            n_new += 1
            if n_new % 25 == 0 or n_new == len(todo):
                print(f"[study2] {len(done)}/{len(cells)} cells done ({n_new} this session)", flush=True)
    finally:
        agents.chat = inner
        restore_log()
        complete = len(done) == len(cells)
        manifest["status"] = "complete" if complete else "partial"
        manifest["n_done"] = len(done)
        manifest["sessions"][-1].update({"finished_utc": _utc_now(), "n_new": n_new})
        if complete and not manifest.get("finished_utc"):
            manifest["finished_utc"] = _utc_now()
        manifest["tokens_this_session"] = llm_client.get_token_counts()
        _write_json(manifest_path, manifest)
    print(f"[study2] {manifest['status']}: {len(done)}/{len(cells)} cells -> {results_path}")
    return manifest


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(description="Study 2: Reflector outcome-bias factorial (see PREREG.md).")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--n_templates", type=int, default=scenarios.N_TEMPLATES)
    p.add_argument("--seed", type=int, default=scenarios.SEED)
    p.add_argument("--limit", type=int, default=None, help="send at most K new cells in this invocation")
    p.add_argument("--dry_run", action="store_true", help="build all prompts and write their hashes; no model call")
    p.add_argument("--skip_server_check", action="store_true", help="do not query the server's model list")
    args = p.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    previous_env = os.environ.get("ACE_REQUEST_LOG")
    if not args.dry_run:  # env fallback for an llm_client without set_request_log (read at import)
        os.environ["ACE_REQUEST_LOG"] = os.path.join(os.path.abspath(args.out), REQUEST_LOG)
    try:
        templates, cells = build_cells(args.n_templates, args.seed)
        prompts = capture_prompts(cells)
        if args.dry_run:
            return dry_run(args, templates, cells, prompts, argv)
        return run(args, templates, cells, prompts, argv)
    finally:
        if previous_env is None:
            os.environ.pop("ACE_REQUEST_LOG", None)
        else:
            os.environ["ACE_REQUEST_LOG"] = previous_env


if __name__ == "__main__":
    main()
