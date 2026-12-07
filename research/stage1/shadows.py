"""Open-loop memory shadows at every logged HARNESS+MEMORY state (Stage 1, exploratory).

    python3 -m research.stage1.shadows --stage1 OUT_ROOT --out OUT_ROOT/shadows
        [--runs run1 run2 run3] [--universes mag7 ...] [--price_cache DIR] [--limit K]
        [--prefix_caching on|off] [--vllm_log_prefix_caching VALUE]

Input: the logged rerun cells OUT_ROOT/<run>/<universe>/memlog/ (run_stage1.sh
JOB=memlog), whose decisions.jsonl records carry playbook_snapshot, the exact
memory text the Solver saw.

For every decision of every memlog cell the Solver is asked again, open loop,
at the logged state, with three memory variants:
  none     playbook_text=None (no memory block at all, as BASE sees it)
  real     the logged playbook_snapshot
  placebo  the playbook_snapshot logged at the SAME date in the SAME run by a
           donor universe, cut at a bullet boundary to at most the real
           snapshot's length (build_placebo). When the real snapshot is the
           empty-memory line, the placebo is that same line.
Each proposal goes through the ace ConvictionHarness at the decision date and
is held to the next decision date (the last decision to the last trading day):
one-month net return after the fee on the turnover from the logged pre-trade
weights. Nothing here changes the logged trajectory: the shadows are never
executed.

Construction, matching run_monthly.run_system:
  * universe: ace_harness.run_monthly.build_universe(tickers in the run's
    ASSET_ORDER order, start, end) on the snapshot (ACE_PRICE_CACHE; never
    downloads); its anon_map must equal the cell manifest's and its data_hash
    the manifest's data_hash;
  * Solver(universe, include_screener_tool=True, fallback_mode="equal_weight",
    max_tokens=<manifest, 800 in the campaign>, truncate_context=False,
    prompt_style="monthly"), with the manifest's rebalance_days; the cell's
    manifest must show these settings, the conviction harness and no RiskTuner;
  * portfolio_state from the record: portfolio_value, allocations_pct =
    pre_weights (key order kept), cash_pct = pre_weights["CASH"],
    cash = value * cash_pct / 100 (info_* fields when the cell ran at info_lag 1);
  * harness: ConvictionHarness(universe, params=record risk_params); replaying
    the logged pre_harness must give the logged executed weights.

Donors: the fixed rotation tech18 -> mag7 -> balanced15 -> sp30 ->
diversified40 -> volatile25 -> tech18 (other universe names follow, sorted).
The donor is the next universe in the rotation with a memlog cell in the same
run; when it has no snapshot with a bullet at the same date, or none of its
bullets fits in the length, the following universe is tried. A donor
snapshot dated after the decision is never used: only records whose date
equals the decision date qualify. If no donor has a bullet that fits, the
first bullet of the first donor with a same-date snapshot is used and the row
says length_ok=false; with no same-date donor at all the placebo is
unavailable for that decision. A later donor (donor_rank > 1) and an
over-length placebo are construction deviations from the specified placebo
(next universe, at most the real length): analyze_shadows keeps them out of
its primary set and reports them only in a sensitivity row.

Serving: --prefix_caching (what the job asked vLLM for; run_stage1.sh passes
PREFIX_CACHING) and --vllm_log_prefix_caching (the enable_prefix_caching
value the vLLM startup log reported) are recorded in OUT/manifest.json. A
resume whose --prefix_caching differs from an earlier session's is refused:
the rows of one output directory come from one serving setting.

Outputs (resumable: rows already written are skipped, after checking their
memory text hash is unchanged; an incomplete last line is dropped):
  OUT/<run>/<universe>.jsonl            one row per (decision, variant)
  OUT/<run>/<universe>_requests.jsonl   llm_client request log of the shadow calls (appended per session)
  OUT/<run>/<universe>.cell.json        what the rows were built from (paths, hashes, checks)
  OUT/manifest.json                     sessions: git sha, host, model, args, serving
Row fields: run, universe, task_idx, date, next_date, month, variant, text_sha256,
chars, n_bullets, empty_memory_line, placebo (rule, donor, donor_rank, donor_date,
donor_chars, length_ok, real_chars), proposal, harnessed, turnover, net_return,
logged_net_return, equal_weight, reused_from, calls, prompt_tokens,
completion_tokens, truncated, trace_sha256, elapsed_s, utc; the real variant
adds reproduces_pre_harness, pre_harness_l1 and, when the memlog cell has a
request log, first_request_matches_log, requests_match_log, replies_match_log.
Returns are decimals; weights are percent keyed by anonymous label + CASH.
"""
import argparse
import contextlib
import datetime
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
import uuid

from ace_harness import accounting, llm_client
from ace_harness import market as market_mod
from ace_harness import run_monthly
from ace_harness.agents import Solver
from ace_harness.memory import ExperienceMemory
from ace_harness.risk_harness import ConvictionHarness
from research.common import campaign as C

VARIANTS = ("none", "real", "placebo")
ROTATION = tuple(C.UNIVERSE_ORDER)
SYSDIR = "memlog"
EMPTY_MEMORY_LINE = ExperienceMemory().format_for_prompt()
# run_monthly.run_system settings the campaign's memory cells used (checked against each manifest)
EXPECTED_ARGS = {"use_risk_harness": True, "risk_harness_type": "conviction", "include_screener_tool": True,
                 "fallback_mode": "equal_weight", "truncate_context": False}
CAMPAIGN_MAX_TOKENS = 800
HARNESS_REPLAY_TOL_PP = 1e-6
_BULLET_RE = re.compile(r"^\[[^\]]+\]")
_HEADER_RE = re.compile(r"^## ")


def _utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest() if text is not None else None


def _git(*args):
    try:
        return subprocess.check_output(["git", *args], cwd=C.REPO_ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Playbook text: bullets, cuts, placebo
# ---------------------------------------------------------------------------

def bullet_cuts(text):
    """[(prefix, n_bullets)] for every bullet boundary of a playbook text in
    ExperienceMemory.format_for_prompt's format ("## SECTION" headers, bullets
    starting "[id] ..."; a bullet's continuation lines belong to it). Each
    prefix ends right after a complete bullet."""
    if not text:
        return []
    lines = text.split("\n")
    starts = [i for i, ln in enumerate(lines) if _BULLET_RE.match(ln)]
    cuts = []
    for k, s in enumerate(starts):
        e = s + 1
        while e < len(lines) and not _BULLET_RE.match(lines[e]) and not _HEADER_RE.match(lines[e]):
            e += 1
        cuts.append(("\n".join(lines[:e]).rstrip("\n"), k + 1))
    return cuts


def n_bullets(text):
    return len(bullet_cuts(text))


def has_bullets(text):
    return bool(text) and any(_BULLET_RE.match(ln) for ln in text.split("\n"))


def truncate_at_bullet(text, max_chars):
    """(longest prefix ending at a bullet boundary with len <= max_chars, its
    number of bullets), or (None, 0) when not even the first bullet fits."""
    best = (None, 0)
    for prefix, k in bullet_cuts(text):
        if len(prefix) <= max_chars:
            best = (prefix, k)
        else:
            break
    return best


def rotation_for(universe, present):
    """Donor order for universe: the universes after it in the fixed rotation
    (wrapping round), restricted to those present."""
    rot = list(ROTATION) + sorted(set(present) - set(ROTATION))
    if universe not in rot:
        rot.append(universe)
    i = rot.index(universe)
    return [u for u in rot[i + 1:] + rot[:i] if u in present]


def build_placebo(real_text, date, donors):
    """Placebo memory text for a decision on `date`.

    donors: [(universe, {date: playbook_snapshot})] in rotation order (see
    rotation_for). Only a donor snapshot logged at exactly `date` is used, so a
    snapshot dated after the decision can never enter. Returns a dict: text
    (None when unavailable), rule (empty_memory_line | same_date | over_length |
    unavailable | no_real_snapshot), donor, donor_rank (1 = next in rotation),
    donor_date, donor_chars, n_bullets, length_ok, real_chars."""
    base = {"text": None, "rule": None, "donor": None, "donor_rank": None, "donor_date": None,
            "donor_chars": None, "n_bullets": 0, "length_ok": None,
            "real_chars": len(real_text) if real_text is not None else None}
    if real_text is None:
        return dict(base, rule="no_real_snapshot")
    if not has_bullets(real_text):
        return dict(base, text=real_text, rule="empty_memory_line", length_ok=True)
    first_over = None
    for rank, (uni, by_date) in enumerate(donors, 1):
        snap = by_date.get(date)
        if snap is None or not has_bullets(snap):
            continue
        cut, k = truncate_at_bullet(snap, len(real_text))
        if k:
            return dict(base, text=cut, rule="same_date", donor=uni, donor_rank=rank, donor_date=date,
                        donor_chars=len(snap), n_bullets=k, length_ok=True)
        if first_over is None:
            first_over = (rank, uni, snap)
    if first_over is not None:
        rank, uni, snap = first_over
        cut, k = bullet_cuts(snap)[0]
        return dict(base, text=cut, rule="over_length", donor=uni, donor_rank=rank, donor_date=date,
                    donor_chars=len(snap), n_bullets=k, length_ok=len(cut) <= len(real_text))
    return dict(base, rule="unavailable")


# ---------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------

def load_memlog(cell):
    """(decisions, manifest) of a complete logged-rerun cell; raises if the
    cell is incomplete or its records carry no playbook_snapshot."""
    if not cell.complete:
        raise ValueError(f"{cell.path}: not a complete cell (manifest status != complete)")
    loaded = C.load_ace_cell(cell)
    man, decs = loaded["manifest"] or {}, loaded["decisions"] or []
    if man.get("system") != "memory_only":
        raise ValueError(f"{cell.path}: system {man.get('system')!r}, expected memory_only")
    if not decs:
        raise ValueError(f"{cell.path}: no decisions")
    missing = [r.get("date") for r in decs if "playbook_snapshot" not in r]
    if missing:
        raise ValueError(f"{cell.path}: {len(missing)} decision(s) without playbook_snapshot (first {missing[0]}); "
                         f"shadows need the logged rerun (JOB=memlog), not a campaign memory cell")
    return decs, man


@contextlib.contextmanager
def snapshot_only(cache_dir):
    """ACE_PRICE_CACHE=cache_dir, and any download attempt raises."""
    saved_env, saved_dl = os.environ.get("ACE_PRICE_CACHE"), market_mod._download_ticker

    def no_download(ticker, *args, **kwargs):
        raise RuntimeError(f"{ticker}: not in the price snapshot {cache_dir}; shadows never download")

    os.environ["ACE_PRICE_CACHE"] = cache_dir
    market_mod._download_ticker = no_download
    try:
        yield
    finally:
        market_mod._download_ticker = saved_dl
        if saved_env is None:
            os.environ.pop("ACE_PRICE_CACHE", None)
        else:
            os.environ["ACE_PRICE_CACHE"] = saved_env


def build_cell_universe(cell, manifest, cache_dir):
    """run_monthly.build_universe over the run's ASSET_ORDER tickers on the
    snapshot; checks anon_map and data_hash against the manifest."""
    args = manifest.get("args") or {}
    start, end = args.get("start"), args.get("end")
    tickers = cell.tickers
    if not tickers:
        raise ValueError(f"{cell.path}: no ASSET_ORDER line for {cell.universe} in {cell.run}")
    missing = [p for p in (C.price_cache_path(cache_dir, "ace", t, start, end) for t in tickers)
               if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} price file(s) missing from {cache_dir}: {missing}")
    info_lag = int(manifest.get("info_lag") or args.get("info_lag") or 0)
    with snapshot_only(cache_dir):
        u = (run_monthly.build_universe(list(tickers), start, end, info_lag=info_lag) if info_lag
             else run_monthly.build_universe(list(tickers), start, end))
    m_map = {str(k).upper(): v for k, v in (manifest.get("anon_map") or {}).items()}
    if dict(u.anon_map) != m_map:
        raise ValueError(f"{cell.path}: anon_map {dict(u.anon_map)} != manifest {m_map}")
    C.check_anon_map(u, manifest)
    want = manifest.get("data_hash")
    got = accounting.data_hash(u)
    if want and got != want:
        raise ValueError(f"{cell.path}: prices in {cache_dir} are not the frames this cell read "
                         f"(data_hash {got[:12]} != manifest {want[:12]})")
    return u, start, end, info_lag


def make_solver(universe, manifest):
    """(Solver, rebalance_days) exactly as run_monthly.run_system built it for this cell."""
    args = manifest.get("args") or {}
    bad = {k: (args.get(k), v) for k, v in EXPECTED_ARGS.items() if args.get(k) != v}
    if manifest.get("risk_tuner"):
        bad["risk_tuner"] = (True, False)
    if bad:
        raise ValueError(f"cell settings differ from the campaign's (got, expected): {bad}")
    model = (manifest.get("models") or {}).get("solver")
    if model and model != llm_client.SOLVER_MODEL:
        raise ValueError(f"the cell's Solver model is {model}, this process would use {llm_client.SOLVER_MODEL} "
                         f"(set ACE_SOLVER_MODEL)")
    max_tokens = int(args.get("max_tokens", CAMPAIGN_MAX_TOKENS))
    if max_tokens != CAMPAIGN_MAX_TOKENS:
        print(f"[shadows] WARNING: the cell ran with max_tokens={max_tokens}, not the campaign's "
              f"{CAMPAIGN_MAX_TOKENS}; the shadows use the cell's value")
    solver = Solver(universe, include_screener_tool=True, fallback_mode="equal_weight", max_tokens=max_tokens,
                    truncate_context=False, prompt_style="monthly")
    return solver, int(args.get("rebalance_days", 20))


def decision_state(rec):
    """portfolio_state the decision saw, rebuilt from its record."""
    lagged = bool(rec.get("info_lag"))
    value = rec["info_portfolio_value"] if lagged else rec["portfolio_value"]
    weights = dict(rec["info_pre_weights"] if lagged else rec["pre_weights"])
    cash_pct = weights["CASH"]
    return {"cash": value * cash_pct / 100.0, "cash_pct": cash_pct, "portfolio_value": value,
            "allocations_pct": weights}


def logged_solver_calls(cell, decs):
    """{task_idx: [request-log records of the Solver calls]} from the memlog
    cell's own request log, or None when the log is missing or its length does
    not match the decisions' call counts."""
    path = cell.files.get("requests")
    if not path:
        return None
    log = C.read_jsonl(path)
    counts = [int(((r.get("tokens") or {}).get("calls")) or 0) for r in decs]
    if sum(counts) != len(log):
        return None
    out, pos = {}, 0
    for rec, k in zip(decs, counts):
        out[rec["task_idx"]] = [x for x in log[pos:pos + k] if x.get("role") == "solver"]
        pos += k
    return out


# ---------------------------------------------------------------------------
# Rows (resumable)
# ---------------------------------------------------------------------------

def load_rows(path):
    """Rows already written. An unterminated last line (a run killed while
    writing) or an unparseable last line is dropped and the file rewritten
    without it; corruption anywhere else raises."""
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        raw = f.read()
    lines = raw.split("\n")
    body, tail = lines[:-1], lines[-1]  # tail is "" when the file ends with a newline
    rows, dirty = [], bool(tail.strip())
    for k, line in enumerate(body):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if any(x.strip() for x in body[k + 1:]) or tail.strip():
                raise ValueError(f"{path}: line {k + 1} is corrupt")
            dirty = True
    if dirty:
        print(f"[shadows] {path}: dropped an incomplete last line")
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, default=float) + "\n")
    return rows


def _read_new_lines(path, offset):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        f.seek(offset)
        return [json.loads(ln) for ln in f.read().split("\n") if ln.strip()]


# ---------------------------------------------------------------------------
# One cell
# ---------------------------------------------------------------------------

def run_cell(cell, donors, out_dir, cache_dir, budget=None, log=print):
    """Shadows for one memlog cell. donors: [(universe, {date: snapshot})].
    budget: optional [remaining Solver decisions] shared across cells (--limit).
    Returns a summary dict."""
    decs, man = load_memlog(cell)
    u, start, end, info_lag = build_cell_universe(cell, man, cache_dir)
    solver, rebalance_days = make_solver(u, man)
    periods = C.holding_periods(u, start, end)
    if [d for d, _ in periods] != [r["date"] for r in decs]:
        raise ValueError(f"{cell.path}: decision dates differ from the engine calendar on this snapshot")
    nxt = dict(periods)
    logged_calls = logged_solver_calls(cell, decs)

    run_dir = os.path.join(out_dir, cell.run)
    os.makedirs(run_dir, exist_ok=True)
    rows_path = os.path.join(run_dir, f"{cell.universe}.jsonl")
    req_path = os.path.join(run_dir, f"{cell.universe}_requests.jsonl")
    rows = load_rows(rows_path)
    done = {(r["date"], r["variant"]): r for r in rows}

    replay_max = 0.0
    texts = {}
    for rec in decs:
        state = decision_state(rec)
        harness = ConvictionHarness(u, params=rec.get("risk_params"))
        again = harness.apply(rec["pre_harness"], rec["date"], state["portfolio_value"])
        l1 = C.l1_pp(again, rec["executed"])
        replay_max = max(replay_max, l1)
        if l1 > HARNESS_REPLAY_TOL_PP:
            raise ValueError(f"{cell.path} {rec['date']}: ConvictionHarness on the logged pre_harness gives "
                             f"{l1:.2e} pp L1 from the logged executed weights; harness or prices changed")
        real = rec.get("playbook_snapshot")
        texts[rec["date"]] = {"none": {"text": None}, "real": {"text": real},
                              "placebo": build_placebo(real, rec["date"], donors)}
    for (date, variant), r in done.items():
        want = texts.get(date, {}).get(variant)
        if want is None or r.get("text_sha256") != _sha(want["text"]):
            raise ValueError(f"{rows_path}: stored row ({date}, {variant}) has a different memory text than "
                             f"the inputs give now; use a new --out")

    meta = {"run": cell.run, "universe": cell.universe, "cell": cell.path, "decisions": cell.files["decisions"],
            "manifest": cell.files["manifest"], "requests_logged": cell.files.get("requests"),
            "tickers": list(u.raw_universe), "anon_map": dict(u.anon_map), "data_hash": man.get("data_hash"),
            "start": start, "end": end, "info_lag": info_lag, "n_decisions": len(decs),
            "dates": [r["date"] for r in decs], "harness_replay_max_l1_pp": replay_max,
            "solver": {"model": solver.model, "max_tokens": solver.max_tokens, "include_screener_tool": True,
                       "fallback_mode": "equal_weight", "truncate_context": False, "prompt_style": "monthly",
                       "rebalance_days": rebalance_days},
            "price_cache": os.path.abspath(cache_dir), "rows": rows_path, "request_log": req_path,
            "empty_memory_line": EMPTY_MEMORY_LINE, "updated_utc": _utc_now()}
    with open(os.path.join(run_dir, f"{cell.universe}.cell.json"), "w") as f:
        json.dump(meta, f, indent=2)

    n_new = n_calls = 0
    with snapshot_only(cache_dir), llm_client.request_log(req_path, truncate=False), \
            open(rows_path, "a", encoding="utf-8") as out:
        for rec in decs:
            date, d1 = rec["date"], nxt[rec["date"]]
            state = decision_state(rec)
            harness = ConvictionHarness(u, params=rec.get("risk_params"))
            rets = C.period_returns(u, date, d1)
            logged_r = C.net_return(rec["executed"], rec["pre_weights"], rets)
            this = {}
            for variant in VARIANTS:
                spec = texts[date][variant]
                if (date, variant) in done:
                    this[variant] = done[(date, variant)]
                    continue
                text = spec["text"]
                if variant == "placebo" and spec["rule"] in ("unavailable", "no_real_snapshot"):
                    row = _row(cell, rec, d1, variant, None, spec)
                    row.update(proposal=None, harnessed=None, turnover=None, net_return=None,
                               logged_net_return=logged_r, reused_from=None, calls=0)
                    out.write(json.dumps(row, default=float) + "\n")
                    out.flush()
                    this[variant] = row
                    continue
                reuse = next((v for v in VARIANTS[:VARIANTS.index(variant)]
                              if v in this and this[v].get("text_sha256") == _sha(text)
                              and this[v].get("proposal") is not None), None)
                row = _row(cell, rec, d1, variant, text, spec if variant == "placebo" else None)
                if reuse is not None:
                    src = this[reuse]
                    row.update({k: src[k] for k in ("proposal", "harnessed", "turnover", "net_return",
                                                    "equal_weight", "trace_sha256")})
                    row.update(logged_net_return=logged_r, reused_from=reuse, calls=0, prompt_tokens=0,
                               completion_tokens=0, truncated=0, elapsed_s=0.0)
                else:
                    if budget is not None and budget[0] <= 0:
                        return _summary(cell, rows_path, n_new, n_calls, replay_max, stopped=True)
                    tok0 = llm_client.get_token_counts()
                    offset = os.path.getsize(req_path) if os.path.exists(req_path) else 0
                    t0 = time.time()
                    proposal, trace = solver.decide(date, state, rebalance_days, playbook_text=text)
                    elapsed = time.time() - t0
                    tok1 = llm_client.get_token_counts()
                    harnessed = harness.apply(proposal, date, state["portfolio_value"])
                    row.update(proposal=proposal, harnessed=harnessed,
                               turnover=C.turnover(harnessed, rec["pre_weights"], u.anon_universe),
                               net_return=C.net_return(harnessed, rec["pre_weights"], rets),
                               logged_net_return=logged_r,
                               equal_weight=C.is_equal_weight(proposal, u.anon_universe, 1e-4),
                               reused_from=None, calls=tok1["calls"] - tok0["calls"],
                               prompt_tokens=tok1["prompt"] - tok0["prompt"],
                               completion_tokens=tok1["completion"] - tok0["completion"],
                               truncated=tok1["truncated"] - tok0["truncated"],
                               trace_sha256=_sha(trace), elapsed_s=round(elapsed, 3))
                    if variant == "real":
                        row.update(reproduces_pre_harness=proposal == rec["pre_harness"],
                                   pre_harness_l1=C.l1_pp(proposal, rec["pre_harness"]))
                        if logged_calls is not None:
                            mine = [x for x in _read_new_lines(req_path, offset) if x.get("role") == "solver"]
                            theirs = logged_calls.get(rec["task_idx"]) or []
                            row.update(
                                first_request_matches_log=bool(mine and theirs)
                                and mine[0]["req_sha"] == theirs[0]["req_sha"],
                                requests_match_log=[x["req_sha"] for x in mine] == [x["req_sha"] for x in theirs],
                                replies_match_log=[x["resp_sha"] for x in mine] == [x["resp_sha"] for x in theirs])
                    n_calls += row["calls"]
                    if budget is not None:
                        budget[0] -= 1
                if variant == "real" and reuse is not None:
                    row.update(reproduces_pre_harness=row["proposal"] == rec["pre_harness"],
                               pre_harness_l1=C.l1_pp(row["proposal"], rec["pre_harness"]))
                row["utc"] = _utc_now()
                out.write(json.dumps(row, default=float) + "\n")
                out.flush()
                this[variant] = row
                n_new += 1
    log(f"[shadows] {cell.run}/{cell.universe}: {n_new} new rows, {n_calls} LLM calls -> {rows_path}")
    return _summary(cell, rows_path, n_new, n_calls, replay_max, stopped=False)


def _row(cell, rec, d1, variant, text, placebo):
    row = {"run": cell.run, "universe": cell.universe, "task_idx": rec["task_idx"], "date": rec["date"],
           "next_date": d1, "month": rec["date"][:7], "variant": variant, "text_sha256": _sha(text),
           "chars": len(text) if text is not None else 0, "n_bullets": n_bullets(text),
           "empty_memory_line": text == EMPTY_MEMORY_LINE}
    if placebo is not None:
        row["placebo"] = {k: placebo.get(k) for k in ("rule", "donor", "donor_rank", "donor_date", "donor_chars",
                                                      "length_ok", "real_chars")}
    return row


def _summary(cell, rows_path, n_new, n_calls, replay_max, stopped):
    return {"run": cell.run, "universe": cell.universe, "rows": rows_path, "new_rows": n_new, "calls": n_calls,
            "harness_replay_max_l1_pp": replay_max, "stopped_by_limit": stopped}


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def donor_snapshots(cells):
    """{run: {universe: {date: playbook_snapshot}}} from every memlog cell
    that has decisions (complete or not: only same-date records are used)."""
    out = {}
    for cell in cells:
        if not cell.files.get("decisions"):
            continue
        recs = C.read_jsonl(cell.files["decisions"])
        out.setdefault(cell.run, {})[cell.universe] = {r["date"]: r.get("playbook_snapshot") for r in recs}
    return out


def _write_manifest(out_dir, session):
    path = os.path.join(out_dir, "manifest.json")
    data = {"variants": list(VARIANTS), "rotation": list(ROTATION), "empty_memory_line": EMPTY_MEMORY_LINE,
            "sessions": []}
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
    sessions = [s for s in data.get("sessions", []) if s.get("session_id") != session["session_id"]]
    data["sessions"] = sessions + [session]
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, default=float)
    os.replace(tmp, path)


def check_serving(out_dir, prefix_caching):
    """Refuse to add rows to out_dir under a prefix-caching setting other than
    the one an earlier session recorded (unknown settings are not compared)."""
    path = os.path.join(out_dir, "manifest.json")
    if prefix_caching is None or not os.path.exists(path):
        return
    with open(path) as f:
        sessions = json.load(f).get("sessions", [])
    seen = {(s.get("serving") or {}).get("prefix_caching") for s in sessions} - {None}
    if seen and seen != {prefix_caching}:
        raise ValueError(f"{out_dir} holds rows served with prefix caching {sorted(seen)}; this session asks for "
                         f"{prefix_caching}. Use a new --out")


def run(stage1, out_dir, runs=None, universes=None, price_cache=None, limit=None, log=print,
        prefix_caching=None, vllm_log_prefix_caching=None):
    stage1, out_dir = os.path.abspath(stage1), os.path.abspath(out_dir)
    cache_dir = os.path.abspath(price_cache or os.path.join(stage1, "price_cache"))
    if prefix_caching not in (None, "on", "off"):
        raise ValueError(f"prefix_caching must be on or off, not {prefix_caching!r}")
    os.makedirs(out_dir, exist_ok=True)
    check_serving(out_dir, prefix_caching)
    cells = C.list_cells(stage1, sysdirs=(SYSDIR,))
    if not cells:
        raise FileNotFoundError(f"no {SYSDIR} cells under {stage1}")
    targets = [c for c in cells if (runs is None or c.run in runs) and (universes is None or c.universe in universes)]
    if not targets:
        raise FileNotFoundError(f"no {SYSDIR} cells under {stage1} for runs={runs} universes={universes}")
    status = _git("status", "--porcelain", "--untracked-files=no", "--ignore-submodules=all")
    session = {"session_id": f"{_utc_now()}-{os.getpid()}-{uuid.uuid4().hex[:8]}", "status": "running",
               "started_utc": _utc_now(),
               "git_sha": _git("rev-parse", "HEAD"), "git_dirty": bool(status) if status is not None else None,
               "host": platform.node(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "argv": list(sys.argv),
               "stage1": stage1, "price_cache": cache_dir, "solver_model": llm_client.SOLVER_MODEL,
               "llm_base_url": llm_client.API_BASE_URL, "temperature": 0.0, "limit": limit,
               "serving": {"prefix_caching": prefix_caching, "vllm_log_prefix_caching": vllm_log_prefix_caching},
               "cells": []}
    _write_manifest(out_dir, session)
    snaps = donor_snapshots(cells)
    budget = [int(limit)] if limit is not None else None
    for cell in targets:
        present = snaps.get(cell.run, {})
        donors = [(v, present[v]) for v in rotation_for(cell.universe, [x for x in present if x != cell.universe])]
        summary = run_cell(cell, donors, out_dir, cache_dir, budget=budget, log=log)
        session["cells"].append(summary)
        _write_manifest(out_dir, session)
        if summary["stopped_by_limit"]:
            log(f"[shadows] --limit {limit} reached; resubmit with the same --out to continue")
            break
    session.update(status="complete" if not (budget is not None and budget[0] <= 0) else "stopped_by_limit",
                   finished_utc=_utc_now())
    _write_manifest(out_dir, session)
    return session


def main(argv=None):
    p = argparse.ArgumentParser(description="Open-loop none/real/placebo memory shadows of the memlog cells.")
    p.add_argument("--stage1", required=True, help="Stage 1 output root (holds runK/<universe>/memlog)")
    p.add_argument("--out", required=True, help="output directory, e.g. OUT_ROOT/shadows")
    p.add_argument("--runs", nargs="+", default=None)
    p.add_argument("--universes", nargs="+", default=None)
    p.add_argument("--price_cache", default=None, help="snapshot directory (default STAGE1/price_cache)")
    p.add_argument("--limit", type=int, default=None, help="at most K new Solver decisions in this invocation")
    p.add_argument("--prefix_caching", choices=("on", "off"), default=None,
                   help="the server's prefix-caching setting (recorded; a resume with another one is refused)")
    p.add_argument("--vllm_log_prefix_caching", default=None,
                   help="enable_prefix_caching as the vLLM startup log reported it (recorded)")
    args = p.parse_args(argv)
    session = run(args.stage1, args.out, runs=args.runs, universes=args.universes, price_cache=args.price_cache,
                  limit=args.limit, prefix_caching=args.prefix_caching,
                  vllm_log_prefix_caching=args.vllm_log_prefix_caching)
    n_rows = sum(c["new_rows"] for c in session["cells"])
    n_calls = sum(c["calls"] for c in session["cells"])
    print(f"[shadows] {session['status']}: {n_rows} new rows, {n_calls} LLM calls -> {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
