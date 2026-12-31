"""tau calibration for the calibrated rubric critic (AUTOGOV-cal, REMO-cal).

    python -m research.stage1.calibrate_critic --campaign CAMPAIGN --out OUT_DIR
        [--runs run1 run2 run3] [--universes ...] [--price_cache DIR] [--max_rounds 3] [--limit K]
        [--prefix_caching on|off] [--vllm_log_prefix_caching VALUE] [--finalize_only] [--check_only]

Registered in research/docs/autogov_cal_prereg.md (tag autogov-cal-prereg).

What it scores. The round-1 proposals that the 2024 campaign logged for
HARNESS+DEBATER (sysdir debater), DEBATER+STOP (debater_stop) and ADAP (adap),
ADAP only where governance.n_visible == 0 (its critic was shown no memory):
about 549 records (198 + 198 + about 153). Each is rescored once by
ace_harness.critic_cal.RubricCritic(calibration=True), through the same
intra_task_review code path the live arms use, with no memory text, at
temperature 0.0 and RUBRIC_MAX_TOKENS. tau is then the threshold whose accept
share over the parsed rows is closest to 50% (ties to the higher threshold,
choose_tau).

Outcome-free by construction. Per cell it opens only the decisions.jsonl
records and the manifest JSON (and the price snapshot, read through the
universe the live arms use, whose views are cut at each decision's date). It
never opens a cell's daily results, its token sidecar, a ReAct results file,
or any return after a decision date; no row field depends on a price after
the decision's date. Run 1 of campaign_2024 has no ASSET_ORDER: its ticker
order is rebuilt from the run's ace cell manifests only (every one must
agree).

Checks before any LLM call (section 4.3 of the spec; --check_only runs them
alone, on the CPU): complete cell; manifest system, campaign Solver settings
(shadows.EXPECTED_ARGS), max_tokens 800, no RiskTuner, info_lag 0, max_rounds
equal to --max_rounds, debater model equal to this process's; universe built
on the snapshot with the manifest's anon_map and data_hash; engine calendar
equal to the record dates; default harness parameters; the logged
pre_harness replays to the logged executed weights (1e-6 pp L1); the logged
round-1 harnessed weights equal explain(p)["executed"]; every selected
record's messages render.

Outputs (OUT):
  selection.json                          the selected (run, universe, sysdir, task_idx, date) and each
                                          decisions file's sha256, written at the first session
  rows/<run>/<universe>__<sysdir>.jsonl   one row per selected record (ROW_KEYS)
  rows/<run>/<universe>__<sysdir>_requests.jsonl   llm_client request log (run_stage1.sh sets
                                          ACE_REQUEST_LOG_FULL=1)
  manifest.json                           one entry per session (git, host, SLURM job, argv, model,
                                          base url, temperature, max_tokens, template sha, serving, limit)
  tau.json                                exactly critic_cal.REQUIRED_TAU_KEYS, written once (atomically);
                                          a repeated finalize must reproduce every deterministic key
  calibration.md                          counts and rates only
  progress.json                           when stopped by --limit or incomplete (no tau.json)
  check.json                              --check_only: counts per sysdir and run, every check's result

Resume: submit the same command again. Stored rows are kept after checking
that each one's messages_sha256 equals a rebuild; a different selection,
prefix-caching setting, template sha, model, max_rounds or git commit than an
earlier session's is refused (use a new --out).

Exit codes: 0 tau.json complete (or --check_only passed); 3 finalized with
parse rate < 0.90 (status "failed", tau null); 4 stopped by --limit or rows
incomplete (progress.json, no tau.json); 1 any error or a failed check.
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import uuid

from ace_harness import critic_cal as CC
from ace_harness import llm_client
from ace_harness.risk_harness import ConvictionHarness
from research.common import campaign as C
from research.stage1 import asset_order as AO
from research.stage1 import shadows as SH

SELECT_SYSDIRS = ("debater", "debater_stop", "adap")
assert SELECT_SYSDIRS == CC.CALIBRATION_SYSDIRS   # load_tau checks the cells against the registered set
CAMPAIGN_MAX_TOKENS = 800
HARNESS_REPLAY_TOL_PP = 1e-6
EXIT_OK, EXIT_ERROR, EXIT_PARSE_FAILED, EXIT_INCOMPLETE = 0, 1, 3, 4
ROW_KEYS = ("run", "universe", "sysdir", "task_idx", "date", "n_assets", "proposal_sha256", "messages_sha256",
            "parse_ok", "parse_error", "scores", "total", "deviation", "evidence_rule_ok", "store_llm", "refine_llm",
            "n_lessons", "direction", "view", "logged_2024", "calls", "prompt_tokens", "completion_tokens",
            "truncated", "finish_reason", "elapsed_s", "session_id", "utc")
NEW_OUT = "use a new --out"


class CheckFailed(ValueError):
    """A section 4.3 check failed (strict mode)."""


def _utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _sha_file(path):
    with open(path, "rb") as f:
        return _sha_bytes(f.read())


def _canon(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def proposal_sha256(alloc):
    """sha256 of a proposal dict, keys sorted (the logged rounds[0].allocations)."""
    return _sha_bytes(_canon(alloc).encode("utf-8"))


def _git(*args, repo=None):
    """git output (stripped), or None when git fails."""
    try:
        return subprocess.check_output(["git", *args], cwd=repo or C.REPO_ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def _git_ok(*args, repo=None):
    try:
        return subprocess.run(["git", *args], cwd=repo or C.REPO_ROOT, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL).returncode == 0
    except Exception:
        return False


def git_state(repo=None):
    """{"git_sha", "git_dirty"} of the checkout running this code (tracked files only)."""
    status = _git("status", "--porcelain", "--untracked-files=no", "--ignore-submodules=all", repo=repo)
    return {"git_sha": _git("rev-parse", "HEAD", repo=repo),
            "git_dirty": bool(status) if status is not None else None}


def prereg_state(repo=None):
    """The registration as git sees it: the tag exists (tag, tag_commit), HEAD
    contains it, the prereg doc is in the tagged commit (doc_at_tag), the doc is
    unchanged between the tag, HEAD and the working tree (doc_unchanged), the
    doc's template_sha256 line at the tag is this code's template_sha256()
    (doc_template_sha_matches), and every critic_cal.REGISTERED_CODE_PATHS file
    is unchanged between the tag, HEAD and the working tree (code_unchanged_since_tag)."""
    repo = repo or C.REPO_ROOT
    doc = CC.PREREG_DOC
    tag_commit = _git("rev-parse", "-q", "--verify", f"refs/tags/{CC.PREREG_TAG}^{{commit}}", repo=repo) or None
    out = {"tag": CC.PREREG_TAG if tag_commit else None, "tag_commit": tag_commit, "head_contains_tag": False,
           "doc_at_tag": False, "doc_unchanged": False, "doc_template_sha_matches": False,
           "code_unchanged_since_tag": False}
    if not tag_commit:
        return out
    out["head_contains_tag"] = _git_ok("merge-base", "--is-ancestor", CC.PREREG_TAG, "HEAD", repo=repo)
    out["doc_at_tag"] = _git_ok("cat-file", "-e", f"{CC.PREREG_TAG}:{doc}", repo=repo)
    out["doc_unchanged"] = bool(out["doc_at_tag"] and os.path.isfile(os.path.join(repo, doc))
                                and _git_ok("diff", "--quiet", CC.PREREG_TAG, "HEAD", "--", doc, repo=repo)
                                and _git_ok("diff", "--quiet", CC.PREREG_TAG, "--", doc, repo=repo))
    tagged_doc = _git("show", f"{CC.PREREG_TAG}:{doc}", repo=repo) if out["doc_at_tag"] else None
    out["doc_template_sha_matches"] = bool(tagged_doc) and CC.template_sha256() in CC.PREREG_SHA_RE.findall(tagged_doc)
    paths = list(CC.REGISTERED_CODE_PATHS)
    out["code_unchanged_since_tag"] = bool(_git_ok("diff", "--quiet", CC.PREREG_TAG, "HEAD", "--", *paths, repo=repo)
                                           and _git_ok("diff", "--quiet", CC.PREREG_TAG, "--", *paths, repo=repo))
    return out


def usability_warnings(git, prereg):
    """Why load_tau would refuse a tau.json written from this checkout, each with the command that fixes it."""
    out = []
    if git.get("git_dirty") is not False:
        out.append("the checkout has uncommitted changes to tracked files (or git is unavailable), so tau.json "
                   "gets git_dirty and load_tau refuses it: commit or stash them (git status) and calibrate again")
    if not prereg.get("tag"):
        out.append(f"tag {CC.PREREG_TAG} not found: if it is on GitHub, run git fetch --tags origin; otherwise "
                   f"register on the commit you run: {CC.TAG_COMMANDS}")
    else:
        if not prereg.get("head_contains_tag"):
            out.append(f"HEAD does not contain the tag {CC.PREREG_TAG}: check out the tagged commit (git checkout "
                       f"--detach {CC.PREREG_TAG}) or, if no calibration has used the tag yet, {CC.RETAG}")
        if not prereg.get("doc_at_tag"):
            out.append(f"{CC.PREREG_DOC} is not in the tagged commit: commit the doc, then (before any calibration) "
                       f"move the tag: git tag -f -a {CC.PREREG_TAG} -m \"AUTOGOV-cal registration: {CC.PREREG_DOC} "
                       f"at this commit\" HEAD; git push -f origin {CC.PREREG_TAG}")
        elif not prereg.get("doc_unchanged"):
            out.append(f"{CC.PREREG_DOC} differs from the tagged version: see git diff {CC.PREREG_TAG} -- "
                       f"{CC.PREREG_DOC}; restore it with git checkout {CC.PREREG_TAG} -- {CC.PREREG_DOC}")
        if prereg.get("doc_at_tag") and not prereg.get("doc_template_sha_matches"):
            out.append(f"the template_sha256 line of {CC.PREREG_DOC} at the tag is not this code's "
                       f"({CC.TEMPLATE_SHA_COMMAND} prints it): put that line in the doc, commit, then {CC.RETAG}")
        if not prereg.get("code_unchanged_since_tag"):
            out.append(f"registered code changed since the tag (git diff {CC.PREREG_TAG} HEAD -- "
                       f"{' '.join(CC.REGISTERED_CODE_PATHS)}; uncommitted changes count too): {CC.RETAG}")
    return out


def scope_warnings(cells):
    """[reason] when the selected cells are not the registered calibration set (load_tau refuses that tau)."""
    names = sorted(_cell_name(c) for c in cells)
    want = sorted(CC.registered_cells())
    if names == want:
        return []
    return [f"the selected cells ({len(names)}) are not the registered calibration set ({len(want)} cells: runs "
            f"{' '.join(CC.CALIBRATION_RUNS)} x {' '.join(CC.CALIBRATION_UNIVERSES)} x {' '.join(SELECT_SYSDIRS)}), "
            f"so load_tau refuses the tau.json: calibrate with the default --runs/--universes (run_stage1.sh: "
            f"UNIVERSES and LABEL_SEEDS unset)"]


# ---------------------------------------------------------------------------
# Selection (section 4.2; no outcomes)
# ---------------------------------------------------------------------------

def select_round1(sysdir, decisions):
    """(selected records, [(record, reason)] skipped). A record qualifies iff
    rounds[0] is round 1 and was reviewed; an adap record additionally needs
    governance.n_visible == 0 (its critic saw no memory: autogov_v2 block C,
    memory.format_bullets([]) is None). An adap record without n_visible raises:
    the 2024 schema has no other record of what its critic saw."""
    if sysdir not in SELECT_SYSDIRS:
        raise ValueError(f"sysdir {sysdir!r} is not calibrated on; choose from {SELECT_SYSDIRS}")
    selected, skipped = [], []
    for rec in decisions:
        if sysdir == "adap":
            gov = rec.get("governance")
            if not isinstance(gov, dict) or "n_visible" not in gov:
                raise ValueError(f"adap record {rec.get('date')} (task {rec.get('task_idx')}) has no "
                                 f"governance.n_visible: cannot tell whether its critic was shown memory")
            if gov["n_visible"] != 0:
                skipped.append((rec, "saw_memory"))
                continue
        rounds = rec.get("rounds") or []
        r0 = rounds[0] if rounds else {}
        if r0.get("round") == 1 and r0.get("reviewed") is True:
            selected.append(rec)
        else:
            skipped.append((rec, "round1_not_reviewed"))
    return selected, skipped


def _cell_name(cell):
    return f"{cell.run}/{cell.universe}/{cell.sysdir}"


def discover_cells(campaign, runs=None, universes=None):
    """(cells in run, universe, SELECT_SYSDIRS order; ["run/universe/sysdir" missing]). Every requested
    run, and every universe of it (--universes, else each universe directory with campaign cells), must
    hold all three sysdirs."""
    all_runs = C.list_runs(campaign)
    if not all_runs:
        raise FileNotFoundError(f"no runK directories under {campaign}")
    runs = list(runs) if runs else all_runs
    unknown = [r for r in runs if r not in all_runs]
    if unknown:
        raise FileNotFoundError(f"{campaign} has no run(s) {unknown}; it has {all_runs}")
    cells, missing = [], []
    order = {s: i for i, s in enumerate(SELECT_SYSDIRS)}
    for run in runs:
        run_dir = os.path.join(campaign, run)
        present = [u for u in os.listdir(run_dir) if os.path.isdir(os.path.join(run_dir, u))
                   and any(s in C.SYSDIRS for s in os.listdir(os.path.join(run_dir, u)))]
        unis = list(universes) if universes else sorted(
            present, key=lambda u: (C.UNIVERSE_ORDER.index(u) if u in C.UNIVERSE_ORDER else len(C.UNIVERSE_ORDER), u))
        found = {c.key: c for c in C.list_cells(campaign, runs=[run], sysdirs=SELECT_SYSDIRS)}
        for u in unis:
            for s in sorted(SELECT_SYSDIRS, key=order.get):
                c = found.get((run, u, s))
                if c is None:
                    missing.append(f"{run}/{u}/{s}")
                else:
                    cells.append(c)
    return cells, missing


def ace_ticker_orders(campaign, run):
    """{universe: tickers} for a run without ASSET_ORDER (campaign_2024/run1), from
    every ace cell manifest of the run, which must all agree: the rule of
    research.stage1.asset_order.orders_for_run restricted to ace manifests, so
    no ReAct results file is opened."""
    out, src = {}, {}
    for cell in C.list_cells(campaign, runs=[run]):
        if cell.kind != "ace":
            continue
        for path in AO._manifests(cell.path):
            tickers = AO._manifest_order(path)
            if not tickers:
                continue
            rel = os.path.relpath(path, campaign)
            if cell.universe in out and out[cell.universe] != tickers:
                raise ValueError(f"{run}/{cell.universe}: {rel} lists {' '.join(tickers)}, but "
                                 f"{src[cell.universe]} lists {' '.join(out[cell.universe])}")
            out.setdefault(cell.universe, tickers)
            src.setdefault(cell.universe, rel)
    return out


# ---------------------------------------------------------------------------
# Reconstruction and checks (section 4.3)
# ---------------------------------------------------------------------------

class Checks:
    """Check results of one cell. strict: a failed check raises CheckFailed naming the cell."""

    def __init__(self, where, strict):
        self.where, self.strict, self.items = where, strict, []

    def add(self, name, ok, detail=""):
        ok = bool(ok)
        self.items.append({"check": name, "ok": ok, "detail": "" if ok else str(detail)})
        if not ok and self.strict:
            raise CheckFailed(f"{self.where}: check {name} failed: {detail}")
        return ok

    @property
    def ok(self):
        return all(x["ok"] for x in self.items)


def manifest_checks(cell, manifest, max_rounds):
    """[(name, ok, detail)] for the cell's manifest."""
    args = manifest.get("args") or {}
    want_system = C.SYSDIRS[cell.sysdir].system
    bad_args = {k: (args.get(k), v) for k, v in SH.EXPECTED_ARGS.items() if args.get(k) != v}
    info_lag = int(manifest.get("info_lag") or args.get("info_lag") or 0)  # legacy manifests lack the key
    rounds = args.get("max_rounds", 3)
    model = (manifest.get("models") or {}).get("debater")
    return [
        ("manifest.system", manifest.get("system") == want_system,
         f"system {manifest.get('system')!r}, expected {want_system!r}"),
        ("manifest.campaign_args", not bad_args, f"settings differ from the campaign's (got, expected): {bad_args}"),
        ("manifest.max_tokens", args.get("max_tokens") == CAMPAIGN_MAX_TOKENS,
         f"max_tokens {args.get('max_tokens')!r}, expected {CAMPAIGN_MAX_TOKENS}"),
        ("manifest.risk_tuner", not manifest.get("risk_tuner"), "the cell ran with the RiskTuner"),
        ("manifest.info_lag", info_lag == 0, f"info_lag {info_lag}, calibration is at lag 0"),
        ("manifest.max_rounds", rounds == max_rounds, f"max_rounds {rounds!r}, this calibration uses {max_rounds}"),
        ("manifest.debater_model", model == llm_client.DEBATER_MODEL,
         f"the cell's debater model is {model!r}, this process uses {llm_client.DEBATER_MODEL!r} "
         f"(ACE_DEBATER_MODEL / ACE_SOLVER_MODEL)"),
    ]


def build_messages_for_record(critic, universe, rec, playbook_text=None):
    """(messages, view) the critic is shown for the record's round-1 proposal,
    at the record's date and drifted holdings (shadows.decision_state)."""
    state = SH.decision_state(rec)
    critic.begin_task(rec["date"], state)
    return critic.build_messages(rec["date"], universe.get_market_screener(rec["date"]), state,
                                 rec["rounds"][0]["allocations"], playbook_text, round_num=1)


def prepare_cell(cell, cache_dir, max_rounds, checks, orders):
    """Everything calibration needs from one cell, checked. orders(run) ->
    {universe: tickers} for runs without ASSET_ORDER. Returns None when a
    check failed in non-strict mode and the rest could not be checked."""
    try:
        cell.require_complete()
        checks.add("complete", True)
    except ValueError as exc:
        checks.add("complete", False, exc)
        return None
    dec_path, man_path = cell.files.get("decisions"), cell.files.get("manifest")
    records = C.read_jsonl(dec_path) if dec_path else []
    if not checks.add("decisions", bool(records), f"no decisions.jsonl records in {cell.path}"):
        return None
    with open(man_path) as f:
        manifest = json.load(f)
    for name, ok, detail in manifest_checks(cell, manifest, max_rounds):
        checks.add(name, ok, detail)
    if not cell.tickers:
        try:
            tickers = orders(cell.run).get(cell.universe)
        except ValueError as exc:
            checks.add("tickers", False, exc)
            return None
        if not checks.add("tickers", tickers is not None,
                          f"{cell.run} has no ASSET_ORDER and no ace manifest of {cell.universe} records its order"):
            return None
        cell.tickers = list(tickers)
    else:
        checks.add("tickers", True)
    try:
        u, start, end, _ = SH.build_cell_universe(cell, manifest, cache_dir)
    except (ValueError, FileNotFoundError, RuntimeError, KeyError) as exc:
        checks.add("universe", False, exc)
        return None
    checks.add("universe", True)
    dates = [r.get("date") for r in records]
    cal = C.decision_dates(u, start, end)
    checks.add("calendar", cal == dates, f"engine calendar ({len(cal)} dates, first {cal[:2]}) != record dates "
                                         f"({len(dates)}, first {dates[:2]})")

    harness = ConvictionHarness(u)
    bad_params, bad_replay, replay_max = [], [], 0.0
    for rec in records:
        if (rec.get("risk_params") or ConvictionHarness.DEFAULT_PARAMS) != ConvictionHarness.DEFAULT_PARAMS:
            bad_params.append(rec.get("date"))
        pre = rec.get("pre_harness")
        if not isinstance(pre, dict) or not isinstance(rec.get("executed"), dict):
            bad_replay.append(f"{rec.get('date')}: no pre_harness/executed")
            continue
        l1 = C.l1_pp(harness.apply(pre, rec["date"]), rec["executed"])
        replay_max = max(replay_max, l1)
        if l1 > HARNESS_REPLAY_TOL_PP:
            bad_replay.append(f"{rec['date']}: {l1:.2e} pp L1")
    checks.add("risk_params", not bad_params, f"non-default harness parameters on {bad_params}")
    checks.add("harness_replay", not bad_replay,
               f"ConvictionHarness on the logged pre_harness does not give the logged executed weights: {bad_replay}")

    try:
        selected, skipped = select_round1(cell.sysdir, records)
    except ValueError as exc:
        checks.add("selection", False, exc)
        return None
    checks.add("selection", True)

    critic = CC.RubricCritic(ConvictionHarness(u), calibration=True, max_rounds=max_rounds)
    msg_sha, bad_harnessed, render_errors = {}, [], []
    for rec in selected:
        try:
            msgs, view = build_messages_for_record(critic, u, rec)
        except Exception as exc:  # noqa: BLE001  recorded as a failed check
            render_errors.append(f"{rec.get('date')}: {type(exc).__name__}: {exc}")
            continue
        msg_sha[rec["task_idx"]] = CC.messages_sha256(msgs)
        logged = rec["rounds"][0].get("harnessed")
        if logged is not None and C.l1_pp(view["h_p"], logged) > HARNESS_REPLAY_TOL_PP:
            bad_harnessed.append(f"{rec['date']}: {C.l1_pp(view['h_p'], logged):.2e} pp L1")
    checks.add("render", not render_errors, f"messages could not be built: {render_errors}")
    checks.add("harnessed_round1", not bad_harnessed,
               f"logged rounds[0].harnessed != explain(p)['executed']: {bad_harnessed}")
    reasons = {}
    for _, why in skipped:
        reasons[why] = reasons.get(why, 0) + 1
    meta = {"cell": _cell_name(cell), "run": cell.run, "universe": cell.universe, "sysdir": cell.sysdir,
            "decisions": os.path.relpath(dec_path, cell.campaign_dir), "decisions_sha256": _sha_file(dec_path),
            "manifest_sha256": _sha_file(man_path), "data_hash": manifest.get("data_hash"),
            "tickers": list(cell.tickers), "start": start, "end": end, "n_records": len(records),
            "n_selected": len(selected), "skipped": reasons, "harness_replay_max_l1_pp": replay_max}
    return {"cell": cell, "manifest": manifest, "records": records, "selected": selected, "universe": u,
            "critic": critic, "msg_sha": msg_sha, "meta": meta}


def selection_payload(preps):
    """selection.json content for prepared cells (the record list and each decisions file's sha256)."""
    records, dsha, skipped = [], {}, {}
    for p in preps:
        c = p["cell"]
        records += [[c.run, c.universe, c.sysdir, r["task_idx"], r["date"]] for r in p["selected"]]
        dsha[_cell_name(c)] = p["meta"]["decisions_sha256"]
        skipped[_cell_name(c)] = p["meta"]["skipped"]
    sha = _sha_bytes(_canon({"records": records, "decisions_sha256": dsha}).encode("utf-8"))
    return {"kind": "critic_cal_selection", "sysdirs": list(SELECT_SYSDIRS), "n": len(records),
            "selection_sha256": sha, "records": records, "decisions_sha256": dsha, "skipped": skipped}


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def _write_json_atomic(path, data):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def rows_paths(out_dir, cell):
    d = os.path.join(out_dir, "rows", cell.run)
    stem = os.path.join(d, f"{cell.universe}__{cell.sysdir}")
    return stem + ".jsonl", stem + "_requests.jsonl"


def _read_new_lines(path, offset):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        f.seek(offset)
        return [json.loads(ln) for ln in f.read().split("\n") if ln.strip()]


def _sessions(out_dir):
    path = os.path.join(out_dir, "manifest.json")
    return _read_json(path).get("sessions", []) if os.path.exists(path) else []


def _write_manifest(out_dir, session):
    """OUT/manifest.json: one entry per session (replaced in place by session_id), shadows' pattern."""
    path = os.path.join(out_dir, "manifest.json")
    data = _read_json(path) if os.path.exists(path) else {
        "kind": "critic_cal", "rubric_version": CC.RUBRIC_VERSION, "sysdirs": list(SELECT_SYSDIRS), "sessions": []}
    data["sessions"] = [s for s in data.get("sessions", []) if s.get("session_id") != session["session_id"]]
    data["sessions"].append(session)
    _write_json_atomic(path, data)


def check_resume(out_dir, prefix_caching, template_sha, model, max_rounds, git_sha):
    """Refuse to add to out_dir under settings other than its earlier sessions' (unknown values are not compared)."""
    sessions = _sessions(out_dir)

    def seen(get):
        return {v for v in (get(s) for s in sessions) if v is not None}
    for name, now, get in (
            ("prefix caching", prefix_caching, lambda s: (s.get("serving") or {}).get("prefix_caching")),
            ("template_sha256", template_sha, lambda s: s.get("template_sha256")),
            ("model", model, lambda s: s.get("model")),
            ("max_rounds", max_rounds, lambda s: s.get("max_rounds")),
            ("git commit", git_sha, lambda s: s.get("git_sha"))):
        before = seen(get)
        if now is not None and before and before != {now}:
            raise ValueError(f"{out_dir} holds sessions run with {name} {sorted(before)}; this session has {now!r}. "
                             f"One calibration comes from one setting: {NEW_OUT} (or rerun with the earlier one)")


def check_selection(out_dir, payload):
    """Write OUT/selection.json at the first session; refuse a different one later."""
    path = os.path.join(out_dir, "selection.json")
    if os.path.exists(path):
        stored = _read_json(path)
        if stored.get("selection_sha256") != payload["selection_sha256"] or stored.get("records") != payload["records"]:
            raise ValueError(f"{path} lists {stored.get('n')} records (sha {str(stored.get('selection_sha256'))[:12]}); "
                             f"this session selects {payload['n']} (sha {payload['selection_sha256'][:12]}): the "
                             f"campaign's decisions files, --runs or --universes changed. {NEW_OUT}")
        return
    _write_json_atomic(path, payload)


def stored_rows(prep, out_dir):
    """{task_idx: row} already written for this cell, each checked against a rebuild."""
    rows_path, _ = rows_paths(out_dir, prep["cell"])
    by_task = {r["task_idx"]: r for r in prep["selected"]}
    out = {}
    for row in SH.load_rows(rows_path):
        k = row.get("task_idx")
        where = f"{rows_path}: stored row task {k} ({row.get('date')})"
        if k in out:
            raise ValueError(f"{where} appears twice. {NEW_OUT}")
        if k not in by_task or row.get("date") != by_task[k]["date"]:
            raise ValueError(f"{where} is not in this session's selection. {NEW_OUT}")
        if set(row) != set(ROW_KEYS):
            raise ValueError(f"{where} has keys {sorted(set(row) ^ set(ROW_KEYS))} beyond/without the row schema. "
                             f"{NEW_OUT}")
        if row.get("messages_sha256") != prep["msg_sha"].get(k):
            raise ValueError(f"{where} has messages_sha256 {str(row.get('messages_sha256'))[:12]}, but a rebuild "
                             f"gives {str(prep['msg_sha'].get(k))[:12]}: the inputs or the critic prompt changed. "
                             f"{NEW_OUT}")
        out[k] = row
    return out


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score_record(prep, rec, req_path, session_id):
    """One critic call on the record's round-1 proposal -> row (ROW_KEYS)."""
    cell, critic, u = prep["cell"], prep["critic"], prep["universe"]
    msgs, _ = build_messages_for_record(critic, u, rec)   # begin_task + the messages the call below sends
    want = CC.messages_sha256(msgs)
    if want != prep["msg_sha"][rec["task_idx"]]:
        raise RuntimeError(f"{_cell_name(cell)} {rec['date']}: the messages render differently from the check pass")
    state = SH.decision_state(rec)
    status = f"Portfolio Value: ${state['portfolio_value']:,.2f} | Cash: {state['cash_pct']:.1f}%"
    tok0 = llm_client.get_token_counts()
    offset = os.path.getsize(req_path) if os.path.exists(req_path) else 0
    t0 = time.time()
    review = critic.intra_task_review(rec["date"], u.get_market_screener(rec["date"]), status,
                                      rec["rounds"][0]["allocations"], playbook_text=None, round_num=1)
    elapsed = time.time() - t0
    tok1 = llm_client.get_token_counts()
    rb = review["rubric"]
    if rb["messages_sha256"] != want:
        raise RuntimeError(f"{_cell_name(cell)} {rec['date']}: the critic sent other messages than the rebuild")
    logged = _read_new_lines(req_path, offset)
    r0 = rec["rounds"][0]
    row = {"run": cell.run, "universe": cell.universe, "sysdir": cell.sysdir, "task_idx": rec["task_idx"],
           "date": rec["date"], "n_assets": len(u.anon_universe),
           "proposal_sha256": proposal_sha256(r0["allocations"]), "messages_sha256": want,
           "parse_ok": rb["parse_ok"], "parse_error": rb["parse_error"], "scores": rb["scores"], "total": rb["total"],
           "deviation": rb["deviation"], "evidence_rule_ok": rb["evidence_rule_ok"], "store_llm": rb["store_llm"],
           "refine_llm": rb["refine_llm"], "n_lessons": len(review.get("lessons") or []),
           "direction": review["direction"], "view": rb["view"],
           "logged_2024": {"verdict": r0.get("verdict"), "direction": r0.get("direction"),
                           "parse_ok": r0.get("parse_ok")},
           "calls": tok1["calls"] - tok0["calls"], "prompt_tokens": tok1["prompt"] - tok0["prompt"],
           "completion_tokens": tok1["completion"] - tok0["completion"],
           "truncated": tok1["truncated"] - tok0["truncated"],
           "finish_reason": logged[-1].get("finish_reason") if logged else None,
           "elapsed_s": round(elapsed, 3), "session_id": session_id, "utc": _utc_now()}
    return row


def score_cell(prep, out_dir, done, budget, session_id, cache_dir, log):
    """Score the cell's selected records not in done. Returns (new rows, calls, stopped_by_limit)."""
    rows_path, req_path = rows_paths(out_dir, prep["cell"])
    os.makedirs(os.path.dirname(rows_path), exist_ok=True)
    todo = [r for r in prep["selected"] if r["task_idx"] not in done]
    n_new = n_calls = 0
    if not todo:
        return 0, 0, False
    with SH.snapshot_only(cache_dir), llm_client.request_log(req_path, truncate=False), \
            open(rows_path, "a", encoding="utf-8") as out:
        for rec in todo:
            if budget is not None and budget[0] <= 0:
                return n_new, n_calls, True
            row = score_record(prep, rec, req_path, session_id)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            done[rec["task_idx"]] = row
            n_new += 1
            n_calls += row["calls"]
            if budget is not None:
                budget[0] -= 1
    log(f"[critic_cal] {_cell_name(prep['cell'])}: {n_new} new rows, {n_calls} critic calls -> {rows_path}")
    return n_new, n_calls, False


# ---------------------------------------------------------------------------
# tau
# ---------------------------------------------------------------------------

def choose_tau(totals, max_total=CC.MAX_TOTAL) -> dict:
    """tau whose accept share (total >= tau) over the parsed totals is closest to
    50%, ties to the higher tau. With every total equal, every t <= total gives
    share 1 and every t > total share 0, all equally far from 50%: the rule
    then picks t = max_total + 1 (accept rate 0; a degenerate calibration)."""
    totals = list(totals)
    n = len(totals)
    if n == 0:
        raise ValueError("choose_tau needs at least one parsed total")
    count = {t: sum(x >= t for x in totals) for t in range(0, max_total + 2)}
    share = {t: count[t] / n for t in count}
    # |share - 1/2| compared exactly as |2 * count - n| (same order), so a tie such as 2/3 vs 1/3 is a tie
    # and goes to the higher t; float rounding of k/n - 0.5 would otherwise break it either way
    tau = min(count, key=lambda t: (abs(2 * count[t] - n), -t))
    return {"tau": tau, "accept_rate": share[tau], "shares": share,
            "median_low": statistics.median_low(totals), "median_high": statistics.median_high(totals)}


def _share(rows, pred):
    return sum(1 for r in rows if pred(r)) / len(rows) if rows else None


def _groups(rows, key, order, tau):
    out = {}
    for g in order:
        mine = [r for r in rows if r[key] == g]
        if not mine:
            continue
        parsed = [r for r in mine if r["parse_ok"]]
        out[g] = {"n": len(mine), "n_parsed": len(parsed), "parse_rate": len(parsed) / len(mine),
                  "accept_rate_at_tau": (_share(parsed, lambda r: r["total"] >= tau)
                                         if tau is not None and parsed else None)}
    return out


def _direction_at(row, tau):
    return CC.decide({"parse_ok": True, "scores": row["scores"], "deviation": row["deviation"],
                      "refine_llm": row["refine_llm"], "evidence_rule_ok": row["evidence_rule_ok"],
                      "store_llm": row["store_llm"]}, tau)["direction"]


def _one(values, mixed="mixed"):
    vals = sorted({str(v) for v in values if v is not None})
    if not vals:
        return None
    return vals[0] if len(vals) == 1 else f"{mixed}:{','.join(vals)}"


def tau_record(rows, n_expected, max_rounds, sessions, git, prereg, inputs):
    """The tau.json record (exactly critic_cal.REQUIRED_TAU_KEYS, in that order)."""
    n_rows = len(rows)
    parsed = [r for r in rows if r["parse_ok"]]
    n_parsed = len(parsed)
    parse_rate = n_parsed / n_rows if n_rows else 0.0
    status = "complete" if (n_rows and parse_rate >= CC.MIN_PARSE_RATE) else "failed"
    totals = [r["total"] for r in parsed]
    chosen = choose_tau(totals) if parsed else None
    tau = chosen["tau"] if (chosen and status == "complete") else None
    direction_mix = {}
    for r in parsed:
        d = _direction_at(r, tau)
        direction_mix[d] = direction_mix.get(d, 0) + 1
    direction_mix = {k: direction_mix[k] / n_parsed for k in sorted(direction_mix)}
    row_sessions = [s for s in sessions if s.get("session_id") in {r["session_id"] for r in rows}]
    vlog = [(s.get("serving") or {}).get("vllm_log_prefix_caching") for s in row_sessions]
    serving = {"prefix_caching": _one((s.get("serving") or {}).get("prefix_caching") for s in row_sessions),
               "vllm_log_prefix_caching": "True" if "True" in {str(v) for v in vlog} else _one(vlog),
               "llm_base_url": _one(s.get("llm_base_url") for s in row_sessions)}
    accepted = [r for r in parsed if tau is not None and r["total"] >= tau]
    universes = sorted({r["universe"] for r in rows}, key=lambda u: (
        C.UNIVERSE_ORDER.index(u) if u in C.UNIVERSE_ORDER else len(C.UNIVERSE_ORDER), u))
    rec = {
        "status": status, "tau": tau, "tau_rule": CC.TAU_RULE, "rubric_version": CC.RUBRIC_VERSION,
        "template_sha256": CC.template_sha256(), "items": list(CC.RUBRIC_ITEMS), "item_max": CC.ITEM_MAX,
        "max_rounds": max_rounds, "max_tokens": CC.RUBRIC_MAX_TOKENS, "model": llm_client.DEBATER_MODEL,
        "temperature": 0.0, "info_lag": 0, "serving": serving, "n_expected": n_expected, "n_rows": n_rows,
        "n_parsed": n_parsed, "parse_rate": parse_rate,
        "truncation_rate": _share(rows, lambda r: (r["truncated"] or 0) > 0) or 0.0,
        "distribution": {str(t): sum(1 for x in totals if x == t) for t in range(0, CC.MAX_TOTAL + 1)},
        "item_distributions": {k: {str(v): sum(1 for r in parsed if r["scores"][k] == v)
                                   for v in range(CC.ITEM_MIN, CC.ITEM_MAX + 1)} for k in CC.RUBRIC_ITEMS},
        "by_sysdir": _groups(rows, "sysdir", SELECT_SYSDIRS, tau),
        "by_universe": _groups(rows, "universe", universes, tau),
        "median_low": chosen["median_low"] if chosen else None,
        "median_high": chosen["median_high"] if chosen else None,
        "shares": {str(t): v for t, v in chosen["shares"].items()} if chosen else {},
        "accept_rate_at_tau": {"parsed": len(accepted) / n_parsed if tau is not None and n_parsed else None,
                               "all_rows": len(accepted) / n_rows if tau is not None and n_rows else None},
        "direction_mix": direction_mix,
        "deviation_null_share": _share(parsed, lambda r: r["deviation"] is None),
        "refine_true_share": _share(parsed, lambda r: r["refine_llm"] is True),
        "store_true_share": _share(parsed, lambda r: r["store_llm"] is True),
        "uses_outcomes": False, "prereg": prereg, "inputs": inputs,
        "git_sha": git["git_sha"], "git_dirty": git["git_dirty"],
        "sessions": sessions, "created_utc": _utc_now(),
    }
    assert tuple(rec) == CC.REQUIRED_TAU_KEYS
    return rec


def write_tau(out_dir, rec):
    """Write OUT/tau.json once; a later finalize must reproduce every deterministic key."""
    path = os.path.join(out_dir, "tau.json")
    if os.path.exists(path):
        old = _read_json(path)
        diff = [k for k in CC.REQUIRED_TAU_KEYS if k not in CC.NONDETERMINISTIC_TAU_KEYS and old.get(k) != rec[k]]
        if diff:
            raise ValueError(f"{path} exists and this finalize gives other values for {diff}; tau.json is written "
                             f"once. {NEW_OUT}")
        return old, False
    _write_json_atomic(path, rec)
    return rec, True


def write_calibration_md(out_dir, rec):
    """OUT/calibration.md: counts and rates only."""
    def pct(x):
        return "n/a" if x is None else f"{100 * x:.1f}%"
    lines = ["# Critic calibration (tau)", "",
             f"Exploratory 2024 calibration of {CC.RUBRIC_VERSION}, registered in {CC.PREREG_DOC}. "
             f"Counts and rates only; no outcome was read.", "",
             f"- status: **{rec['status']}**; tau = **{rec['tau']}** (rule {rec['tau_rule']}: accept share closest "
             f"to 50%, ties to the higher tau)",
             f"- rows: {rec['n_rows']} of {rec['n_expected']} selected; parsed {rec['n_parsed']} "
             f"({pct(rec['parse_rate'])}, needs >= {pct(CC.MIN_PARSE_RATE)}); truncated {pct(rec['truncation_rate'])}",
             f"- accept rate at tau: {pct(rec['accept_rate_at_tau']['parsed'])} of parsed rows, "
             f"{pct(rec['accept_rate_at_tau']['all_rows'])} of all rows",
             f"- median total: low {rec['median_low']}, high {rec['median_high']}",
             f"- deviation null {pct(rec['deviation_null_share'])}; should_refine true "
             f"{pct(rec['refine_true_share'])}; should_store true {pct(rec['store_true_share'])}",
             f"- direction mix at tau: " + (", ".join(f"{k} {pct(v)}" for k, v in rec["direction_mix"].items())
                                            or "n/a"),
             f"- model {rec['model']}, temperature {rec['temperature']}, max_tokens {rec['max_tokens']}, "
             f"max_rounds {rec['max_rounds']}; serving {rec['serving']}",
             f"- template_sha256 {rec['template_sha256']}; git {rec['git_sha']} (dirty: {rec['git_dirty']}); "
             f"prereg {rec['prereg']}", "",
             "| group | n | parsed | parse rate | accept rate at tau |", "|---|---|---|---|---|"]
    for kind in ("by_sysdir", "by_universe"):
        for g, v in rec[kind].items():
            lines.append(f"| {g} | {v['n']} | {v['n_parsed']} | {pct(v['parse_rate'])} | "
                         f"{pct(v['accept_rate_at_tau'])} |")
    lines += ["", "| total | rows | share with total >= t |", "|---|---|---|"]
    for t in range(0, CC.MAX_TOTAL + 2):
        n = rec["distribution"].get(str(t), 0) if t <= CC.MAX_TOTAL else 0
        lines.append(f"| {t} | {n} | {pct(rec['shares'].get(str(t)))} |")
    lines += ["", "| item | " + " | ".join(str(v) for v in range(CC.ITEM_MIN, CC.ITEM_MAX + 1)) + " |",
              "|---|" + "---|" * (CC.ITEM_MAX - CC.ITEM_MIN + 1)]
    for k, dist in rec["item_distributions"].items():
        lines.append(f"| {k} | " + " | ".join(str(dist[str(v)]) for v in range(CC.ITEM_MIN, CC.ITEM_MAX + 1)) + " |")
    path = os.path.join(out_dir, "calibration.md")
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(tmp, path)
    return path


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def _orders_cache(campaign):
    cache = {}

    def get(run):
        if run not in cache:
            cache[run] = ace_ticker_orders(campaign, run)
        return cache[run]
    return get


def run_checks(campaign, out_dir, runs=None, universes=None, price_cache=None, max_rounds=3, log=print):
    """--check_only: sections 4.2-4.3 on every cell, every selected record's messages
    rendered, no LLM call. Writes OUT/check.json; returns its content."""
    campaign, out_dir = os.path.abspath(campaign), os.path.abspath(out_dir)
    cache_dir = os.path.abspath(price_cache or os.path.join(campaign, "price_cache"))
    os.makedirs(out_dir, exist_ok=True)
    cells, missing = discover_cells(campaign, runs, universes)
    orders = _orders_cache(campaign)
    results, preps, failed = [], [], [f"{m}: missing cell" for m in missing]
    with SH.snapshot_only(cache_dir):
        for cell in cells:
            checks = Checks(_cell_name(cell), strict=False)
            try:
                prep = prepare_cell(cell, cache_dir, max_rounds, checks, orders)
            except Exception as exc:  # noqa: BLE001  any failure is a failed check here
                checks.add("error", False, f"{type(exc).__name__}: {exc}")
                prep = None
            if prep is not None and checks.ok:
                preps.append(prep)
            failed += [f"{_cell_name(cell)}: {x['check']}: {x['detail']}" for x in checks.items if not x["ok"]]
            results.append({"cell": _cell_name(cell), "ok": checks.ok and prep is not None, "checks": checks.items,
                            **({"meta": prep["meta"]} if prep else {})})
            log(f"[critic_cal] check {_cell_name(cell)}: {'ok' if results[-1]['ok'] else 'FAILED'}"
                + (f" ({len(prep['selected'])} selected)" if prep else ""))
    payload = selection_payload(preps)
    by_sysdir, by_run, by_cell = {}, {}, {}
    for run, uni, sysdir, _, _ in payload["records"]:
        by_sysdir[sysdir] = by_sysdir.get(sysdir, 0) + 1
        by_run[run] = by_run.get(run, 0) + 1
        by_cell[f"{run}/{sysdir}"] = by_cell.get(f"{run}/{sysdir}", 0) + 1
    ok = not failed and len(preps) == len(cells) and bool(cells)
    report = {"kind": "critic_cal_check", "ok": ok, "campaign": campaign, "price_cache": cache_dir,
              "max_rounds": max_rounds, "model": llm_client.DEBATER_MODEL, "rubric_version": CC.RUBRIC_VERSION,
              "template_sha256": CC.template_sha256(), "n_cells": len(cells), "n_cells_ok": len(preps),
              "missing_cells": missing, "n_selected": payload["n"], "n_rendered": sum(len(p["msg_sha"]) for p in preps),
              "counts": {"by_sysdir": by_sysdir, "by_run": by_run, "by_run_sysdir": by_cell},
              "selection_sha256": payload["selection_sha256"], "selection": payload["records"],
              "skipped": payload["skipped"], "failed": failed, "cells": results,
              "git": git_state(), "prereg": prereg_state(), "created_utc": _utc_now()}
    _write_json_atomic(os.path.join(out_dir, "check.json"), report)
    log(f"[critic_cal] check_only: {'all checks pass' if ok else f'{len(failed)} failed check(s)'}; "
        f"{payload['n']} records selected ({by_sysdir}); -> {os.path.join(out_dir, 'check.json')}")
    for f in failed[:20]:
        log(f"  FAILED {f}")
    return report


def run(campaign, out_dir, runs=None, universes=None, price_cache=None, max_rounds=3, limit=None,
        prefix_caching=None, vllm_log_prefix_caching=None, finalize_only=False, log=print):
    """Score (unless finalize_only), then finalize when every selected row exists.
    Returns {"exit_code", "status", "tau", "n_expected", "n_rows", "session", "out"}."""
    if prefix_caching not in (None, "on", "off"):
        raise ValueError(f"prefix_caching must be on or off, not {prefix_caching!r}")
    if not isinstance(max_rounds, int) or max_rounds < 1:
        raise ValueError(f"max_rounds must be an int >= 1, got {max_rounds!r}")
    if limit is not None and int(limit) < 0:
        raise ValueError("--limit must be >= 0")
    campaign, out_dir = os.path.abspath(campaign), os.path.abspath(out_dir)
    cache_dir = os.path.abspath(price_cache or os.path.join(campaign, "price_cache"))
    template_sha, model = CC.template_sha256(), llm_client.DEBATER_MODEL
    git = git_state()
    os.makedirs(out_dir, exist_ok=True)
    check_resume(out_dir, prefix_caching, template_sha, model, max_rounds, git["git_sha"])

    cells, missing = discover_cells(campaign, runs, universes)
    if missing:
        raise ValueError(f"missing cell(s) under {campaign}: {missing}")
    if not cells:
        raise FileNotFoundError(f"no {SELECT_SYSDIRS} cells under {campaign} for runs={runs} universes={universes}")
    orders = _orders_cache(campaign)
    with SH.snapshot_only(cache_dir):   # every check before any LLM call
        preps = [prepare_cell(c, cache_dir, max_rounds, Checks(_cell_name(c), strict=True), orders) for c in cells]
    payload = selection_payload(preps)
    check_selection(out_dir, payload)
    done = {_cell_name(p["cell"]): stored_rows(p, out_dir) for p in preps}

    prereg = prereg_state()
    for w in usability_warnings(git, prereg) + scope_warnings(cells):
        log(f"[critic_cal] WARNING: {w}")
    session = {"session_id": f"{_utc_now()}-{os.getpid()}-{uuid.uuid4().hex[:8]}",
               "mode": "finalize_only" if finalize_only else "score", "status": "running", "started_utc": _utc_now(),
               "git_sha": git["git_sha"], "git_dirty": git["git_dirty"], "host": platform.node(),
               "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "argv": list(sys.argv), "campaign": campaign,
               "price_cache": cache_dir, "model": model, "llm_base_url": llm_client.API_BASE_URL,
               "temperature": 0.0, "max_tokens": CC.RUBRIC_MAX_TOKENS, "max_rounds": max_rounds,
               "rubric_version": CC.RUBRIC_VERSION, "template_sha256": template_sha,
               "serving": {"prefix_caching": prefix_caching, "vllm_log_prefix_caching": vllm_log_prefix_caching},
               "limit": limit, "selection_sha256": payload["selection_sha256"],
               "request_log_full": llm_client.request_log_full(), "n_new_rows": 0, "n_calls": 0, "cells": []}
    _write_manifest(out_dir, session)

    stopped = False
    try:
        if not finalize_only:
            budget = [int(limit)] if limit is not None else None
            for prep in preps:
                name = _cell_name(prep["cell"])
                n_new, n_calls, stopped = score_cell(prep, out_dir, done[name], budget, session["session_id"],
                                                     cache_dir, log)
                session["n_new_rows"] += n_new
                session["n_calls"] += n_calls
                session["cells"].append({"cell": name, "new_rows": n_new, "calls": n_calls,
                                         "rows": len(done[name]), "selected": len(prep["selected"])})
                _write_manifest(out_dir, session)
                if stopped:
                    log(f"[critic_cal] --limit {limit} reached; submit the same command again to continue")
                    break
        rows, n_expected = [], payload["n"]
        for prep in preps:
            mine = done[_cell_name(prep["cell"])]
            rows += [mine[r["task_idx"]] for r in prep["selected"] if r["task_idx"] in mine]
        if len(rows) < n_expected or stopped:
            progress = {"status": "stopped_by_limit" if stopped else "incomplete", "n_expected": n_expected,
                        "n_rows": len(rows), "n_missing": n_expected - len(rows), "limit": limit,
                        "by_cell": {_cell_name(p["cell"]): {"selected": len(p["selected"]),
                                                            "rows": len(done[_cell_name(p["cell"])])}
                                    for p in preps},
                        "session_id": session["session_id"], "updated_utc": _utc_now(),
                        "resume": "submit the same command again (same --out); stored rows are kept"}
            _write_json_atomic(os.path.join(out_dir, "progress.json"), progress)
            session.update(status=progress["status"], finished_utc=_utc_now())
            _write_manifest(out_dir, session)
            log(f"[critic_cal] {len(rows)} of {n_expected} rows; no tau.json yet -> {out_dir}/progress.json")
            return {"exit_code": EXIT_INCOMPLETE, "status": progress["status"], "tau": None,
                    "n_expected": n_expected, "n_rows": len(rows), "session": session, "out": out_dir}

        session.update(status="finalizing")
        _write_manifest(out_dir, session)
        sessions = _sessions(out_dir)
        row_sessions = [s for s in sessions if s.get("session_id") in {r["session_id"] for r in rows}
                        or s.get("session_id") == session["session_id"]]
        dirty = [s.get("git_dirty") for s in row_sessions]
        tau_git = {"git_sha": git["git_sha"],
                   "git_dirty": True if True in dirty else (None if None in dirty else False)}
        inputs = {"campaign": campaign, "price_cache": cache_dir, "selection_sha256": payload["selection_sha256"],
                  "cells": [p["meta"] for p in preps]}
        rec = tau_record(rows, n_expected, max_rounds, sessions, tau_git, prereg, inputs)
        rec, written = write_tau(out_dir, rec)
        write_calibration_md(out_dir, rec)
        if os.path.exists(os.path.join(out_dir, "progress.json")):
            os.remove(os.path.join(out_dir, "progress.json"))
        session.update(status=rec["status"], finished_utc=_utc_now(), tau=rec["tau"])
        _write_manifest(out_dir, session)
        log(f"[critic_cal] {'wrote' if written else 'reproduced'} {out_dir}/tau.json: status {rec['status']}, "
            f"tau {rec['tau']}, parse rate {rec['parse_rate']:.3f}, {rec['n_rows']} rows")
        for w in usability_warnings(tau_git, prereg) + scope_warnings(cells):
            log(f"[critic_cal] WARNING: load_tau will refuse this tau.json: {w}")
        code = EXIT_OK if rec["status"] == "complete" else EXIT_PARSE_FAILED
        return {"exit_code": code, "status": rec["status"], "tau": rec["tau"], "n_expected": n_expected,
                "n_rows": len(rows), "session": session, "out": out_dir}
    except BaseException as exc:
        session.update(status="error", finished_utc=_utc_now(), error=f"{type(exc).__name__}: {exc}")
        _write_manifest(out_dir, session)
        raise


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m research.stage1.calibrate_critic",
                                description="Calibrate the rubric critic's tau on the logged 2024 round-1 proposals.")
    p.add_argument("--campaign", required=True, help="campaign directory (campaign_2024); only read")
    p.add_argument("--out", required=True, help="output directory, e.g. OUT_ROOT/critic_cal")
    p.add_argument("--runs", nargs="+", default=None)
    p.add_argument("--universes", nargs="+", default=None)
    p.add_argument("--price_cache", default=None, help="price snapshot (default CAMPAIGN/price_cache)")
    p.add_argument("--max_rounds", type=int, default=3)
    p.add_argument("--limit", type=int, default=None, help="at most K new critic calls in this invocation")
    p.add_argument("--prefix_caching", choices=("on", "off"), default=None,
                   help="the server's prefix-caching setting (recorded; a resume with another one is refused)")
    p.add_argument("--vllm_log_prefix_caching", default=None,
                   help="enable_prefix_caching as the vLLM startup log reported it (recorded)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--finalize_only", action="store_true", help="no critic call; finalize if every row exists")
    mode.add_argument("--check_only", action="store_true", help="CPU checks and renders only; writes OUT/check.json")
    args = p.parse_args(argv)
    try:
        if args.check_only:
            report = run_checks(args.campaign, args.out, runs=args.runs, universes=args.universes,
                                price_cache=args.price_cache, max_rounds=args.max_rounds)
            return EXIT_OK if report["ok"] else EXIT_ERROR
        result = run(args.campaign, args.out, runs=args.runs, universes=args.universes,
                     price_cache=args.price_cache, max_rounds=args.max_rounds, limit=args.limit,
                     prefix_caching=args.prefix_caching, vllm_log_prefix_caching=args.vllm_log_prefix_caching,
                     finalize_only=args.finalize_only)
    except (ValueError, FileNotFoundError, OSError) as exc:
        print(f"calibrate_critic: ERROR: {exc}", file=sys.stderr)
        return EXIT_ERROR
    return result["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
