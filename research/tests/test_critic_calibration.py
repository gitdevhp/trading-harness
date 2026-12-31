"""Tests for research/stage1/calibrate_critic.py (the tau calibration of the
rubric critic) and ace_harness/vllm_port.py. Spec section 7, owner B.

    python3 -m research.tests.test_critic_calibration

Builds a fixture campaign in the 2024 log schema (research.common.fixture,
legacy_schema=True; run1 is a dirty run and its ASSET_ORDER is deleted, as in
campaign_2024) with the debater, debater_stop and adap cells, then calibrates
on it with a rubric stub behind the real llm_client.chat (token accounting
and the request log run for real). No GPU, no network, no real prices.
"""
import ast
import builtins
import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time

from ace_harness import critic_cal as CC
from ace_harness import llm_client
from ace_harness import vllm_port
from ace_harness.risk_harness import ConvictionHarness
from ace_harness.tests import cal_util
from ace_harness.tests import golden_util as gu
from ace_harness.tests.test_core import CappedFakeOpenAI, with_real_chat
from research.common import campaign as C
from research.common import fixture as F
from research.stage1 import calibrate_critic as CAL
from research.stage1 import shadows as SH

# section B.2 of the spec: names that would put outcome data in the calibration process
FORBIDDEN_NAMES = ("load_ace_cell", "period_returns", "net_return", "holding_periods", "raw_metrics",
                   "compare_results", "replay_nav", "simulate_nav")
FORBIDDEN_TEXT = FORBIDDEN_NAMES + ('files["results"]', "files['results']", 'files["tokens"]', "files['tokens']")
# files the calibration process must never open
OUTCOME_SUFFIXES = ("_results.json", "_tokens.json", "_results_raw.json", "_evidence.json", "_playbook.txt",
                    "_riskparams.json")
_ROW_RE = re.compile(r"^(ASSET_[A-Z]+|CASH) \| (-?[0-9.]+) \| (-?[0-9.]+) \| (-?[0-9.]+) \| (-?[0-9.]+) \| ([-+][0-9.]+)$")


def _quiet(*a, **k):
    pass


@contextlib.contextmanager
def _env(**values):
    saved = {k: os.environ.get(k) for k in values}
    for k, v in values.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@contextlib.contextmanager
def _patched(obj, name, value):
    saved = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, saved)


@contextlib.contextmanager
def opened_files():
    """Record every path opened with open() inside the block."""
    seen, real = [], builtins.open

    def spy(file, *args, **kwargs):
        if isinstance(file, (str, bytes, os.PathLike)):
            seen.append(os.fsdecode(file))
        return real(file, *args, **kwargs)
    builtins.open = spy
    try:
        yield seen
    finally:
        builtins.open = real


class RubricStub:
    """Critic replies derived from the request hash: rubric JSON; garbage for 1
    in garbage_every; for 1 in 50 an over-long reply that the capped client cuts
    at max_tokens (finish_reason "length", so it does not parse). Checks the
    decoding of every request and counts the calls."""

    def __init__(self, garbage_every=20):
        self.garbage_every = garbage_every
        self.calls = 0

    def __call__(self, model, messages, temperature=0.0, max_tokens=700, stop=None):
        assert temperature == 0.0 and max_tokens == CC.RUBRIC_MAX_TOKENS == 800, (temperature, max_tokens)
        assert model == llm_client.DEBATER_MODEL and gu.role_of(messages[0]["content"]) == "debater"
        self.calls += 1
        bits = int(gu.sha("\x1f".join(m["role"] + ":" + m["content"] for m in messages)), 16)
        if bits % self.garbage_every == 0:
            return "I cannot score this proposal."
        assets = re.findall(r"^(ASSET_[A-Z]+) \|", messages[1]["content"], re.MULTILINE)
        dev = None if bits % 4 == 0 else {"asset": assets[(bits >> 3) % len(assets)],
                                          "direction": ("overweight", "underweight")[(bits >> 5) % 2],
                                          "metric": ("6M-Mom", "1M-Vol", "Volume")[(bits >> 6) % 3],
                                          "value": f"{(bits >> 8) % 30 - 10}.00%"}
        reply = {"C1": (bits >> 9) % 5, "C3": (bits >> 12) % 5, "C4": (bits >> 15) % 5, "deviation": dev,
                 "feedback": f"Adjust per screener ({bits % 997}).",
                 "lessons": [{"lesson": f"When 6M-Mom > {(bits >> 18) % 20}% size up", "confidence": "medium"}],
                 "should_store": bool((bits >> 28) & 1), "cited_id": "", "should_refine": bool((bits >> 30) & 1)}
        if bits % 50 == 1:
            reply["feedback"] = "x" * 4000
        return json.dumps(reply)


def no_llm(*args, **kwargs):
    raise AssertionError("an LLM call was made")


def calibrate(campaign, out, stub=None, **kw):
    stub = stub or RubricStub()
    kw.setdefault("prefix_caching", "off")
    kw.setdefault("vllm_log_prefix_caching", "False")
    with with_real_chat(stub, client=CappedFakeOpenAI), _env(ACE_REQUEST_LOG_FULL="1"):
        res = CAL.run(campaign, out, log=_quiet, **kw)
    return res, stub


def refused(fn, needle):
    try:
        fn()
    except ValueError as exc:
        assert needle in str(exc), f"expected {needle!r} in: {exc}"
        return str(exc)
    raise AssertionError(f"not refused (expected {needle!r})")


def _rows(out):
    rows = []
    for dp, _, fn in sorted(os.walk(os.path.join(out, "rows"))):
        for n in sorted(fn):
            if n.endswith(".jsonl") and not n.endswith("_requests.jsonl"):
                rows += [json.loads(x) for x in open(os.path.join(dp, n), encoding="utf-8") if x.strip()]
    return rows


def _deterministic(tau):
    return {k: v for k, v in tau.items() if k not in CC.NONDETERMINISTIC_TAU_KEYS}


def _records(campaign):
    """{(run, universe, sysdir): decisions records} read directly."""
    return {c.key: C.read_jsonl(c.files["decisions"]) for c in C.list_cells(campaign, sysdirs=CAL.SELECT_SYSDIRS)}


def _clean_registered():
    """Patch the calibration's view of git: a clean checkout at a commit containing a valid registration."""
    stack = contextlib.ExitStack()
    stack.enter_context(_patched(CAL, "git_state", lambda repo=None: {"git_sha": "a" * 40, "git_dirty": False}))
    stack.enter_context(_patched(CAL, "prereg_state", lambda repo=None: {
        "tag": CC.PREREG_TAG, "tag_commit": "b" * 40, "head_contains_tag": True, "doc_at_tag": True,
        "doc_unchanged": True, "doc_template_sha_matches": True, "code_unchanged_since_tag": True}))
    return stack


# ---------------------------------------------------------------------------
# 1-3. end to end on the 2024 schema
# ---------------------------------------------------------------------------

def test_end_to_end(fx, out):
    with opened_files() as seen, _clean_registered():
        res, stub = calibrate(fx, out)
    assert res["exit_code"] == CAL.EXIT_OK and res["status"] == "complete", res
    bad = [p for p in seen if p.endswith(OUTCOME_SUFFIXES)]
    assert not bad, f"outcome files opened: {bad}"
    assert any(p.endswith("_decisions.jsonl") for p in seen) and any(p.endswith("_manifest.json") for p in seen)

    # the selection equals an independent count of the logged records
    recs = _records(fx)
    want = []
    for (run, uni, sysdir), decs in recs.items():
        for r in decs:
            if sysdir == "adap" and r["governance"]["n_visible"] != 0:
                continue
            if r["rounds"][0]["round"] == 1 and r["rounds"][0]["reviewed"] is True:
                want.append((run, uni, sysdir, r["task_idx"], r["date"]))
    sel = json.load(open(os.path.join(out, "selection.json")))
    got = [tuple(x) for x in sel["records"]]
    assert sorted(got) == sorted(want) and len(got) == len(set(got)) == sel["n"]
    n_adap = sum(1 for x in got if x[2] == "adap")
    n_cells_runs = {(x[0], x[1]) for x in got}
    assert sum(1 for x in got if x[2] == "debater") == 11 * len(n_cells_runs) and 0 < n_adap < 11 * len(n_cells_runs)
    for key, sha in sel["decisions_sha256"].items():
        run, uni, sysdir = key.split("/")
        cell = C.find_cell(C.list_cells(fx), run, uni, sysdir)
        assert sha == hashlib.sha256(open(cell.files["decisions"], "rb").read()).hexdigest()
    assert stub.calls == len(got), "one critic call per selected record"

    # rows: the whitelist, the logged proposal, one call each, the rendered request
    rows = _rows(out)
    assert len(rows) == len(got) and {(r["run"], r["universe"], r["sysdir"], r["task_idx"]) for r in rows} == \
        {x[:4] for x in got}
    by_key = {(run, uni, sysdir, r["task_idx"]): r for (run, uni, sysdir), decs in recs.items() for r in decs}
    for row in rows:
        assert tuple(row) == CAL.ROW_KEYS, sorted(set(row) ^ set(CAL.ROW_KEYS))
        rec = by_key[(row["run"], row["universe"], row["sysdir"], row["task_idx"])]
        alloc = rec["rounds"][0]["allocations"]
        assert row["proposal_sha256"] == hashlib.sha256(
            json.dumps(alloc, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        assert row["calls"] == 1 and row["date"] == rec["date"] and row["n_assets"] == len(rec["pre_weights"]) - 1
        assert row["logged_2024"] == {k: rec["rounds"][0][k] for k in ("verdict", "direction", "parse_ok")}
        assert row["parse_ok"] == (row["total"] is not None) and row["finish_reason"] in ("stop", "length")
        if row["parse_ok"]:
            assert row["total"] == sum(row["scores"].values()) and row["direction"] in (
                "well_calibrated", "decrease_risk", "increase_conviction")
    n_trunc = sum(r["truncated"] > 0 for r in rows)
    assert n_trunc > 0 and all(not r["parse_ok"] for r in rows if r["truncated"]), "truncated replies do not parse"
    assert any(r["parse_error"] == "no_json" for r in rows) and any(r["deviation"] is None and r["parse_ok"]
                                                                    for r in rows)

    n_req = 0
    for cell in C.list_cells(fx, sysdirs=CAL.SELECT_SYSDIRS):
        rows_path, req_path = CAL.rows_paths(out, cell)
        cell_rows = [json.loads(x) for x in open(rows_path) if x.strip()]
        log = C.read_jsonl(req_path)
        assert len(log) == len(cell_rows)
        for row, req in zip(cell_rows, log):
            rec = by_key[(cell.run, cell.universe, cell.sysdir, row["task_idx"])]
            msgs = req["messages"]
            assert req["role"] == "debater" and req["temperature"] == 0.0 and req["max_tokens"] == 800
            assert CC.messages_sha256(msgs) == row["messages_sha256"]
            assert "Experience memory context" not in msgs[0]["content"], "calibration shows no memory"
            assert msgs[0]["content"].startswith(CC.SYSTEM_PREFIX) and "(round 1 of at most 3)" in msgs[0]["content"]
            user = msgs[1]["content"]
            assert user.startswith(f"Date: {rec['date']}\nMarket screener:\n") and "Previous round" not in user
            table = {m.group(1): m.groups()[1:] for m in map(_ROW_RE.match, user.split("\n")) if m}
            p = rec["rounds"][0]["allocations"]
            assert set(table) == set(rec["pre_weights"]), "every asset and CASH once"
            for a, (hold, pp, hp, hew, d) in table.items():
                assert hold == f"{rec['pre_weights'][a]:.1f}", (a, hold, rec["pre_weights"][a])
                assert pp == f"{float(p.get(a, 0.0)):.1f}", (a, pp, p.get(a))
                if rec["rounds"][0].get("harnessed"):
                    assert hp == f"{rec['rounds'][0]['harnessed'][a]:.1f}"
            n_req += 1
    assert n_req == len(rows)

    # tau.json: the schema, choose_tau on the parsed totals, the distribution
    tau = json.load(open(os.path.join(out, "tau.json")))
    assert tuple(tau) == CC.REQUIRED_TAU_KEYS
    parsed = [r["total"] for r in rows if r["parse_ok"]]
    chosen = CAL.choose_tau(parsed)
    assert tau["tau"] == chosen["tau"] and tau["status"] == "complete" and tau["uses_outcomes"] is False
    assert tau["n_parsed"] == len(parsed) and sum(tau["distribution"].values()) == tau["n_parsed"]
    assert all(sum(d.values()) == tau["n_parsed"] for d in tau["item_distributions"].values())
    assert tau["n_expected"] == tau["n_rows"] == len(rows) and tau["parse_rate"] == len(parsed) / len(rows) >= 0.9
    assert tau["truncation_rate"] == n_trunc / len(rows)
    assert tau["shares"] == {str(t): v for t, v in chosen["shares"].items()}
    assert tau["accept_rate_at_tau"]["parsed"] == sum(x >= tau["tau"] for x in parsed) / len(parsed)
    assert tau["accept_rate_at_tau"]["all_rows"] == sum(x >= tau["tau"] for x in parsed) / len(rows)
    assert sum(v["n"] for v in tau["by_sysdir"].values()) == len(rows) == sum(v["n"] for v in tau["by_universe"].values())
    assert list(tau["by_sysdir"]) == list(CAL.SELECT_SYSDIRS)
    assert abs(sum(tau["direction_mix"].values()) - 1.0) < 1e-12
    assert tau["serving"] == {"prefix_caching": "off", "vllm_log_prefix_caching": "False",
                              "llm_base_url": llm_client.API_BASE_URL}
    assert tau["inputs"]["selection_sha256"] == sel["selection_sha256"] and len(tau["inputs"]["cells"]) == 12
    assert tau["model"] == llm_client.DEBATER_MODEL and tau["template_sha256"] == CC.template_sha256()
    assert len(tau["sessions"]) == 1 and tau["sessions"][0]["serving"]["prefix_caching"] == "off"
    # load_tau refuses any calibration set but the registered one (runs 1-3 x six universes x three sysdirs);
    # the fixture has fewer runs and universes, so it is accepted only with the registered set narrowed to it
    try:
        CC.load_tau(os.path.join(out, "tau.json"), max_rounds=3)
        raise AssertionError("load_tau accepted a calibration on a narrower set than the registered one")
    except ValueError as exc:
        assert "inputs.cells is not the registered calibration set" in str(exc) and "missing" in str(exc), exc
        assert "no UNIVERSES or LABEL_SEEDS override" in str(exc) and "research/RUNBOOK.md section 8.5" in str(exc)
    fx_runs = tuple(sorted({c["run"] for c in tau["inputs"]["cells"]}))
    fx_unis = tuple(u for u in C.UNIVERSE_ORDER if u in {c["universe"] for c in tau["inputs"]["cells"]})
    with _patched(CC, "CALIBRATION_RUNS", fx_runs), _patched(CC, "CALIBRATION_UNIVERSES", fx_unis):
        loaded = CC.load_tau(os.path.join(out, "tau.json"), max_rounds=3)   # what run_monthly will accept
    assert loaded["tau"] == tau["tau"]
    assert CC.CALIBRATION_UNIVERSES == C.UNIVERSE_ORDER and CC.CALIBRATION_SYSDIRS == CAL.SELECT_SYSDIRS
    assert len(CC.registered_cells()) == 54
    assert os.path.exists(os.path.join(out, "calibration.md")) and not os.path.exists(os.path.join(out, "progress.json"))
    md = open(os.path.join(out, "calibration.md")).read()
    assert f"tau = **{tau['tau']}**" in md and "| debater |" in md
    man = json.load(open(os.path.join(out, "manifest.json")))
    s = man["sessions"][0]
    assert s["status"] == "complete" and s["template_sha256"] == CC.template_sha256() and s["temperature"] == 0.0
    assert s["max_tokens"] == 800 and s["model"] == llm_client.DEBATER_MODEL and s["n_calls"] == len(rows)
    assert s["request_log_full"] is True and s["limit"] is None
    print(f"[calibrate_critic] end to end on the 2024 schema (run1 without ASSET_ORDER, dirty run1 accepted): "
          f"{len(rows)} rows ({n_adap} adap), selection = independent count, rows = logged proposals and "
          f"holdings, no memory, tau {tau['tau']} = choose_tau, load_tau accepts it; no outcome file opened")
    return tau


# ---------------------------------------------------------------------------
# 4. no outcomes
# ---------------------------------------------------------------------------

def test_no_outcomes(fx):
    path = CAL.__file__
    src = open(path, encoding="utf-8").read()
    for name in FORBIDDEN_TEXT:
        assert name not in src, f"{path} mentions {name}"
    tree = ast.parse(src)
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | \
        {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | \
        {a.name.split(".")[-1] for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    assert not names & set(FORBIDDEN_NAMES), names & set(FORBIDDEN_NAMES)
    keys = {n.slice.value for n in ast.walk(tree) if isinstance(n, ast.Subscript)
            and isinstance(n.slice, ast.Constant) and isinstance(n.slice.value, str)}
    assert not keys & {"results", "tokens", "results_raw", "evidence"}, keys
    assert "\"tokens\"" not in src.replace('"tokens" sidecar', ""), "no record tokens field is read"

    # a universe whose prices after the decision date are noise gives byte-identical messages
    from ace_harness.tests.test_protocol import _poisoned
    cell = C.find_cell(C.list_cells(fx), "run2", "mag7", "debater")
    man = json.load(open(cell.files["manifest"]))
    with SH.snapshot_only(os.path.join(fx, "price_cache")):
        u, _, _, _ = SH.build_cell_universe(cell, man, os.path.join(fx, "price_cache"))
    critic = CC.RubricCritic(ConvictionHarness(u), calibration=True, max_rounds=3)
    recs = C.read_jsonl(cell.files["decisions"])
    n_changed = 0
    for rec in recs:
        msgs, _ = CAL.build_messages_for_record(critic, u, rec)
        after = _poisoned(u, rec["date"], inclusive=False)
        m2, _ = CAL.build_messages_for_record(CC.RubricCritic(ConvictionHarness(after), calibration=True), after, rec)
        assert m2 == msgs, f"{rec['date']}: a price after the decision date changed the critic's messages"
        on = _poisoned(u, rec["date"], inclusive=True)
        m3, _ = CAL.build_messages_for_record(CC.RubricCritic(ConvictionHarness(on), calibration=True), on, rec)
        n_changed += m3 != msgs
    assert n_changed == len(recs), "the check can see a change on the decision date itself"
    print(f"[calibrate_critic] no outcomes: row whitelist, no B.2 name in the source (AST and text), poisoned "
          f"future prices leave all {len(recs)} renders byte-identical (poisoning the date itself changes each)")


# ---------------------------------------------------------------------------
# 5. live identity: what autogov_cal sends is what calibration rebuilds
# ---------------------------------------------------------------------------

def test_live_identity(tmp):
    from ace_harness import accounting, run_monthly
    from ace_harness.tests.test_critic_cal import _rubric_override
    if "autogov_cal" not in getattr(run_monthly, "_V2_PRESETS", {}):
        raise AssertionError("run_monthly has no autogov_cal system yet (owner C); the live identity test needs it")
    u0 = gu.make_universe()
    tau_path = os.path.join(tmp, "tau.json")
    cal_util.write_tau_file(tau_path, 7)
    out_dir = os.path.join(tmp, "live")
    os.makedirs(out_dir)
    chat = gu.HashChat(u0.anon_universe, debater_override=_rubric_override)
    with _patched(run_monthly, "build_universe", lambda *a, **k: gu.make_universe()), \
            with_real_chat(chat), _env(ACE_REQUEST_LOG_FULL="1"), contextlib.redirect_stdout(io.StringIO()):
        out = run_monthly.run_system("autogov_cal", ["A", "B", "C", "D", "E"], "2024-01-02", "2024-12-31", out_dir,
                                     adaptive_risk=False, log_requests=True, critic_tau_file=tau_path)
    paths = accounting.sidecar_paths(out)
    recs = accounting.read_decisions(paths["decisions"])
    log = C.read_jsonl(paths["requests"])
    counts = [int(r["tokens"]["calls"]) for r in recs]
    assert sum(counts) == len(log) and all("messages" in x for x in log)
    u = gu.make_universe()
    critic = CC.RubricCritic(ConvictionHarness(u), calibration=True, max_rounds=3)
    pos = n = n_memory = 0
    for rec, k in zip(recs, counts):
        calls = log[pos:pos + k]
        pos += k
        debater = [x for x in calls if x["role"] == "debater"]
        assert debater and "critic_playbook" in rec
        msgs, _ = CAL.build_messages_for_record(critic, u, rec, playbook_text=rec["critic_playbook"])
        assert debater[0]["messages"] == msgs, f"{rec['date']}: the calibration rebuild differs from the live request"
        n += 1
        n_memory += "Experience memory context" in msgs[0]["content"]
    assert n == len(recs) == 11 and n_memory == n, "the live critic sees memory from month 1 (the empty-memory line)"
    print(f"[calibrate_critic] live identity: build_messages_for_record(rec, critic_playbook) equals the logged "
          f"round-1 autogov_cal debater request in all {n} months")


# ---------------------------------------------------------------------------
# 6. resume and refusals
# ---------------------------------------------------------------------------

def test_resume_and_refusals(fx, tmp, full_out, full_tau):
    n = full_tau["n_expected"]
    out = os.path.join(tmp, "out_limit")
    with _clean_registered():
        res, stub = calibrate(fx, out, limit=5)
    assert res["exit_code"] == CAL.EXIT_INCOMPLETE and res["status"] == "stopped_by_limit" and stub.calls == 5
    prog = json.load(open(os.path.join(out, "progress.json")))
    assert prog["n_rows"] == 5 and prog["n_missing"] == n - 5 and not os.path.exists(os.path.join(out, "tau.json"))
    # finalize_only on incomplete rows: no call, exit 4
    with with_real_chat(no_llm), _clean_registered():
        res = CAL.run(fx, out, finalize_only=True, log=_quiet)
    assert res["exit_code"] == CAL.EXIT_INCOMPLETE
    with _clean_registered():
        res, stub = calibrate(fx, out)
    assert res["exit_code"] == CAL.EXIT_OK and stub.calls == n - 5, "the resume makes only the remaining calls"
    rows = _rows(out)
    keys = [(r["run"], r["universe"], r["sysdir"], r["task_idx"]) for r in rows]
    assert len(keys) == len(set(keys)) == n, "no duplicate rows"
    tau = json.load(open(os.path.join(out, "tau.json")))
    assert _deterministic(tau) == _deterministic(full_tau), "a resumed calibration equals a clean one"
    assert len(tau["sessions"]) == 3 and not os.path.exists(os.path.join(out, "progress.json"))
    # a repeated finalize reproduces the file (not rewritten); a changed deterministic value is refused
    before = open(os.path.join(out, "tau.json"), "rb").read()
    with with_real_chat(no_llm), _clean_registered():
        res = CAL.run(fx, out, finalize_only=True, log=_quiet)
    assert res["exit_code"] == CAL.EXIT_OK and open(os.path.join(out, "tau.json"), "rb").read() == before
    edited = dict(tau, tau=tau["tau"] + 1)
    json.dump(edited, open(os.path.join(out, "tau.json"), "w"))
    with with_real_chat(no_llm), _clean_registered():
        refused(lambda: CAL.run(fx, out, finalize_only=True, log=_quiet), "tau.json is written once")

    # refusals on the output directory, before any call (its sessions ran in a clean registered checkout)
    def again(out_dir=full_out, **kw):
        with with_real_chat(no_llm), _clean_registered():
            return CAL.run(fx, out_dir, log=_quiet, **{"prefix_caching": "off", **kw})
    refused(lambda: again(prefix_caching="on"), "prefix caching")
    with _patched(CC, "template_sha256", lambda: "0" * 64):
        refused(lambda: again(), "template_sha256")
    with _patched(llm_client, "DEBATER_MODEL", "other/model"):
        refused(lambda: again(), "model")
    refused(lambda: again(max_rounds=2), "max_rounds")
    with with_real_chat(no_llm), _patched(CAL, "git_state", lambda repo=None: {"git_sha": "c" * 40, "git_dirty": False}):
        refused(lambda: CAL.run(fx, full_out, prefix_caching="off", log=_quiet), "git commit")
    refused(lambda: again(universes=["mag7"]), "selection.json lists")
    tampered = os.path.join(tmp, "out_tampered")
    shutil.copytree(full_out, tampered)
    sel_path = os.path.join(tampered, "selection.json")
    sel = json.load(open(sel_path))
    sel["records"] = sel["records"][:-1]
    json.dump(sel, open(sel_path, "w"))
    refused(lambda: again(tampered), "selection.json lists")
    shutil.rmtree(tampered)
    shutil.copytree(full_out, tampered)
    rows_path = os.path.join(tampered, "rows", "run2", "mag7__adap.jsonl")
    lines = open(rows_path).read().splitlines()
    first = json.loads(lines[0])
    first["messages_sha256"] = "0" * 64
    open(rows_path, "w").write("\n".join([json.dumps(first)] + lines[1:]) + "\n")
    refused(lambda: again(tampered), "messages_sha256")
    open(rows_path, "w").write("\n".join(lines + [lines[0]]) + "\n")
    refused(lambda: again(tampered), "appears twice")

    # refusals on the inputs (each before any call; nothing is scored)
    def mutated(name, edit):
        camp = os.path.join(tmp, f"camp_{name}")
        shutil.copytree(fx, camp)
        edit(camp)
        return camp

    def cell_file(camp, run, uni, sysdir, suffix):
        d = os.path.join(camp, run, uni, sysdir)
        return os.path.join(d, next(n for n in os.listdir(d) if n.endswith(suffix)))

    def edit_manifest(**changes):
        def edit(camp):
            p = cell_file(camp, "run2", "mag7", "debater", "_manifest.json")
            m = json.load(open(p))
            m.update(changes)
            json.dump(m, open(p, "w"))
        return edit

    def drop_n_visible(camp):
        p = cell_file(camp, "run2", "mag7", "adap", "_decisions.jsonl")
        recs = C.read_jsonl(p)
        recs[3]["governance"].pop("n_visible")
        open(p, "w").write("".join(json.dumps(r) + "\n" for r in recs))

    def bad_replay(camp):
        p = cell_file(camp, "run2", "mag7", "debater_stop", "_decisions.jsonl")
        recs = C.read_jsonl(p)
        a = next(k for k in recs[2]["executed"] if k != "CASH")
        recs[2]["executed"][a] += 0.5
        open(p, "w").write("".join(json.dumps(r) + "\n" for r in recs))

    cases = [("incomplete", edit_manifest(status="running"), "incomplete cell"),
             ("risk_tuner", edit_manifest(risk_tuner=True), "manifest.risk_tuner"),
             ("info_lag", edit_manifest(info_lag=1), "manifest.info_lag"),
             ("system", edit_manifest(system="dual"), "manifest.system"),
             ("data_hash", edit_manifest(data_hash="0" * 64), "data_hash"),
             ("model", edit_manifest(models={"solver": "x", "debater": "other/model"}), "manifest.debater_model"),
             ("n_visible", drop_n_visible, "governance.n_visible"),
             ("replay", bad_replay, "harness_replay"),
             ("missing", lambda camp: shutil.rmtree(os.path.join(camp, "run2", "mag7", "adap")), "missing cell")]
    for name, edit, needle in cases:
        camp = mutated(name, edit)
        o = os.path.join(tmp, f"out_{name}")
        with with_real_chat(no_llm):
            refused(lambda: CAL.run(camp, o, runs=["run2"], universes=["mag7"], prefix_caching="off", log=_quiet),
                    needle)
        assert not os.path.exists(os.path.join(o, "rows")) and not os.path.exists(os.path.join(o, "selection.json"))
        shutil.rmtree(camp)
    # the CLI: a refusal is exit 1
    with with_real_chat(no_llm), contextlib.redirect_stderr(io.StringIO()) as err:
        assert CAL.main(["--campaign", fx, "--out", full_out, "--prefix_caching", "on"]) == CAL.EXIT_ERROR
    assert "prefix caching" in err.getvalue()

    # two clean runs give identical deterministic tau.json fields
    out_b = os.path.join(tmp, "out_clean_b")
    with _clean_registered():
        res, _ = calibrate(fx, out_b)
    tau_b = json.load(open(os.path.join(out_b, "tau.json")))
    assert res["exit_code"] == 0 and _deterministic(tau_b) == _deterministic(full_tau)
    print(f"[calibrate_critic] --limit 5 then resume: no duplicates, only the {n - 5} remaining calls, same tau.json; "
          f"repeated finalize reproduces it; refused: prefix caching, template sha, model, max_rounds, commit, "
          f"selection, tampered/duplicate rows, {len(cases)} input defects; two clean runs agree")


# ---------------------------------------------------------------------------
# 7. choose_tau and the parse-rate floor
# ---------------------------------------------------------------------------

def test_choose_tau_and_failed(fx, tmp):
    r = CAL.choose_tau([3, 3, 8, 8])          # shares 0.5 for t = 4..8: ties go to the higher t
    assert r["tau"] == 8 and r["accept_rate"] == 0.5 and r["median_low"] == 3 and r["median_high"] == 8
    r = CAL.choose_tau([0, 12])
    assert r["tau"] == 12 and r["accept_rate"] == 0.5
    r = CAL.choose_tau([5, 6, 7])             # 2/3 at 6, 1/3 at 7: equally far from 0.5 -> 7
    assert r["tau"] == 7 and abs(r["accept_rate"] - 1 / 3) < 1e-12
    r = CAL.choose_tau([7] * 20)              # degenerate (documented): all equally far -> max_total + 1
    assert r["tau"] == 13 and r["accept_rate"] == 0.0 and set(r["shares"]) == set(range(14))
    r = CAL.choose_tau(list(range(13)))
    assert r["tau"] == 7 and abs(r["accept_rate"] - 6 / 13) < 1e-12
    try:
        CAL.choose_tau([])
        raise AssertionError("choose_tau([]) must raise")
    except ValueError:
        pass
    # parse rate < 0.90: status failed, tau null, exit 3; load_tau refuses it
    out = os.path.join(tmp, "out_failed")
    stub = RubricStub(garbage_every=4)
    with with_real_chat(stub, client=CappedFakeOpenAI), _env(ACE_REQUEST_LOG_FULL="1"), \
            contextlib.redirect_stdout(io.StringIO()):
        code = CAL.main(["--campaign", fx, "--out", out, "--runs", "run2", "--universes", "mag7",
                         "--prefix_caching", "off", "--vllm_log_prefix_caching", "False"])
    tau = json.load(open(os.path.join(out, "tau.json")))
    assert code == CAL.EXIT_PARSE_FAILED and tau["status"] == "failed" and tau["tau"] is None, (code, tau["status"])
    assert tau["parse_rate"] < 0.9 and tuple(tau) == CC.REQUIRED_TAU_KEYS
    assert tau["accept_rate_at_tau"] == {"parsed": None, "all_rows": None}
    refused(lambda: CC.load_tau(os.path.join(out, "tau.json")), "status")
    # the CLI on a stopped run: exit 4
    out4 = os.path.join(tmp, "out_cli_limit")
    with with_real_chat(RubricStub(), client=CappedFakeOpenAI), contextlib.redirect_stdout(io.StringIO()):
        assert CAL.main(["--campaign", fx, "--out", out4, "--runs", "run2", "--universes", "mag7", "--limit", "2",
                         "--prefix_caching", "off"]) == CAL.EXIT_INCOMPLETE
    print("[calibrate_critic] choose_tau: closest to 50%, ties to the higher t, all-equal totals degenerate "
          "(tau 13, accept 0); parse rate < 0.90 -> status failed, tau null, exit 3; --limit -> exit 4")


# ---------------------------------------------------------------------------
# prereg_state on a real git repository
# ---------------------------------------------------------------------------

def test_prereg_state(tmp):
    repo = os.path.join(tmp, "prereg_repo")
    os.makedirs(os.path.join(repo, "research", "docs"))

    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-C", repo, *args],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    doc = os.path.join(repo, CC.PREREG_DOC)
    open(doc, "w").write(f"registered\n\ntemplate_sha256: {CC.template_sha256()}\n")
    open(os.path.join(repo, "README"), "w").write("x\n")
    code = os.path.join(repo, CC.REGISTERED_CODE_PATHS[-1])   # research/stage1/calibrate_critic.py
    os.makedirs(os.path.dirname(code))
    open(code, "w").write("# registered code\n")
    subprocess.run(["git", "init", "-q", repo], check=True)
    git("add", "README")
    git("commit", "-q", "-m", "first")
    st = CAL.prereg_state(repo)
    assert st["tag"] is None and not st["head_contains_tag"] and not st["doc_unchanged"]
    assert not st["doc_template_sha_matches"] and not st["code_unchanged_since_tag"]
    assert any("git tag -a autogov-cal-prereg" in w for w in CAL.usability_warnings({"git_dirty": False}, st))
    git("add", CC.PREREG_DOC, CC.REGISTERED_CODE_PATHS[-1])
    git("commit", "-q", "-m", "doc")
    git("tag", "-a", CC.PREREG_TAG, "-m", "registration")
    st = CAL.prereg_state(repo)
    assert st["tag"] == CC.PREREG_TAG and st["head_contains_tag"] and st["doc_at_tag"] and st["doc_unchanged"]
    assert st["doc_template_sha_matches"] and st["code_unchanged_since_tag"]
    assert re.fullmatch(r"[0-9a-f]{40}", st["tag_commit"]) and CAL.usability_warnings({"git_dirty": False}, st) == []
    assert CAL.git_state(repo)["git_dirty"] is False
    # registered code changed after the tag (uncommitted, then committed): code_unchanged_since_tag is false
    open(code, "a").write("tau = 0\n")
    st = CAL.prereg_state(repo)
    assert st["doc_unchanged"] and st["doc_template_sha_matches"] and not st["code_unchanged_since_tag"]
    git("commit", "-q", "-am", "change registered code after the tag")
    st = CAL.prereg_state(repo)
    assert not st["code_unchanged_since_tag"]
    assert any("registered code changed since the tag" in w and "git tag -f -a autogov-cal-prereg" in w
               for w in CAL.usability_warnings({"git_dirty": False}, st))
    git("revert", "--no-edit", "HEAD")
    st = CAL.prereg_state(repo)
    assert st["code_unchanged_since_tag"], "a revert restores the registered content"
    # a tagged doc whose template_sha256 line is not this code's
    with _patched(CC, "template_sha256", lambda: "f" * 64):
        st = CAL.prereg_state(repo)
        assert st["doc_unchanged"] and not st["doc_template_sha_matches"]
        assert any("template_sha256 line" in w and "git tag -f -a" in w
                   for w in CAL.usability_warnings({"git_dirty": False}, st))
    open(doc, "a").write("edit\n")
    st = CAL.prereg_state(repo)
    assert st["head_contains_tag"] and not st["doc_unchanged"] and CAL.git_state(repo)["git_dirty"] is True
    assert any(f"git checkout {CC.PREREG_TAG} -- {CC.PREREG_DOC}" in w
               for w in CAL.usability_warnings(CAL.git_state(repo), st))
    git("commit", "-q", "-am", "edit after the tag")
    st = CAL.prereg_state(repo)
    assert not st["doc_unchanged"] and st["head_contains_tag"]
    git("checkout", "-q", CC.PREREG_TAG + "~1")   # a commit before the tag
    st = CAL.prereg_state(repo)
    assert st["tag"] == CC.PREREG_TAG and not st["head_contains_tag"]
    assert any(f"git checkout --detach {CC.PREREG_TAG}" in w for w in CAL.usability_warnings({"git_dirty": False}, st))
    print("[calibrate_critic] prereg_state: tag, HEAD contains it, doc in the tagged commit and unchanged, its "
          "template_sha256 line this code's, registered code unchanged since the tag; every problem's warning "
          "names its fix")


# ---------------------------------------------------------------------------
# 8. vllm_port
# ---------------------------------------------------------------------------

def test_vllm_port():
    assert vllm_port.first_port("1234567") == 8267 and vllm_port.first_port("job_1234567") == 8267
    assert vllm_port.job_number("1234567_3") == 12345673
    p = vllm_port.auto_port("1234567")
    assert p == vllm_port.auto_port("1234567") and 8100 <= p < 8900, "deterministic for a job id"
    # a bound port is passed over; skip is honored; the range wraps
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        free = s.getsockname()[1]
    base = free - 1
    job = str(1)   # base + 1 % span = free
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", free))
        s.listen(1)
        got = vllm_port.auto_port(job, base=base, span=50)
        assert got != free and base <= got < base + 50, (got, free)
    got = vllm_port.auto_port(job, base=base, span=50, skip=[free])
    assert got != free and got == vllm_port.auto_port(job, base=base, span=50, skip=(free,))
    assert vllm_port.auto_port(job, base=base, span=50) == free, "free again once the listener closed"
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:   # wrap: start at the last port of the range
        s.bind(("127.0.0.1", free))
        if vllm_port.port_free(base):
            assert vllm_port.auto_port(job, base=base, span=2) == base
    try:
        vllm_port.auto_port(job, base=free, span=1, skip=[free])
        raise AssertionError("no candidate left must raise")
    except RuntimeError:
        pass
    for bad in ({"job_id": "abc"}, {"job_id": "1", "base": 80}, {"job_id": "1", "base": 65500, "span": 100}):
        try:
            vllm_port.auto_port(**bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert vllm_port.main(["--job_id", "1234567"]) == 0
    assert int(out.getvalue().strip()) == vllm_port.auto_port("1234567")
    with contextlib.redirect_stderr(io.StringIO()) as err:
        assert vllm_port.main(["--job_id", "none"]) == 1
    assert "no digits" in err.getvalue()
    cli = subprocess.run([sys.executable, "-m", "ace_harness.vllm_port", "--job_id", "1234567", "--skip", str(p)],
                         cwd=C.REPO_ROOT, capture_output=True, text=True)
    assert cli.returncode == 0 and int(cli.stdout) != p, cli
    print(f"[vllm_port] auto_port: 8100 + id % 800 (job 1234567 -> {p}), deterministic, passes over a bound port, "
          f"honors --skip, wraps; bad ids/ranges refused; CLI prints the port")


# ---------------------------------------------------------------------------
# 9. --check_only
# ---------------------------------------------------------------------------

def test_check_only(fx, tmp, full_out):
    out = os.path.join(tmp, "out_check")
    import ace_harness.agents as agents_mod
    with _patched(agents_mod, "chat", no_llm), _patched(llm_client, "chat", no_llm), \
            contextlib.redirect_stdout(io.StringIO()):
        code = CAL.main(["--campaign", fx, "--out", out, "--check_only"])
    rep = json.load(open(os.path.join(out, "check.json")))
    sel = json.load(open(os.path.join(full_out, "selection.json")))
    assert code == CAL.EXIT_OK and rep["ok"] and not rep["failed"], rep["failed"]
    assert rep["selection"] == sel["records"] and rep["selection_sha256"] == sel["selection_sha256"]
    assert rep["n_selected"] == rep["n_rendered"] == sel["n"] == sum(rep["counts"]["by_sysdir"].values())
    assert sum(rep["counts"]["by_run"].values()) == sel["n"] and rep["n_cells"] == rep["n_cells_ok"] == 12
    names = {c["check"] for cell in rep["cells"] for c in cell["checks"]}
    assert {"complete", "manifest.system", "manifest.campaign_args", "manifest.max_tokens", "manifest.risk_tuner",
            "manifest.info_lag", "manifest.max_rounds", "manifest.debater_model", "tickers", "universe", "calendar",
            "risk_params", "harness_replay", "selection", "render", "harnessed_round1"} <= names, names
    assert sorted(os.listdir(out)) == ["check.json"], "check_only writes check.json only"
    # a defect is reported per check and fails the run (exit 1), the other cells are still checked
    camp = os.path.join(tmp, "camp_check")
    shutil.copytree(fx, camp)
    d = os.path.join(camp, "run2", "mag7", "debater")
    mp = os.path.join(d, next(n for n in os.listdir(d) if n.endswith("_manifest.json")))
    m = json.load(open(mp))
    m["args"]["max_tokens"] = 700
    m["data_hash"] = "0" * 64
    json.dump(m, open(mp, "w"))
    out2 = os.path.join(tmp, "out_check_bad")
    with _patched(agents_mod, "chat", no_llm), contextlib.redirect_stdout(io.StringIO()):
        code = CAL.main(["--campaign", camp, "--out", out2, "--check_only"])
    rep = json.load(open(os.path.join(out2, "check.json")))
    assert code == CAL.EXIT_ERROR and not rep["ok"] and rep["n_cells_ok"] == 11
    assert any("run2/mag7/debater: manifest.max_tokens" in f for f in rep["failed"])
    assert any("run2/mag7/debater: universe" in f and "data_hash" in f for f in rep["failed"])
    shutil.rmtree(camp)
    print(f"[calibrate_critic] --check_only: no LLM call, every check reported, the same {sel['n']} records as a "
          f"full run; a defect fails it (exit 1) while the other cells are still checked")


def main():
    t0 = time.time()
    test_vllm_port()
    with tempfile.TemporaryDirectory() as tmp:
        fx = os.path.join(tmp, "campaign")
        meta = F.build_fixture(fx, runs=("run1", "run2"), systems=CAL.SELECT_SYSDIRS, legacy_schema=True)
        os.remove(os.path.join(fx, "run1", "ASSET_ORDER"))   # campaign_2024/run1 predates ASSET_ORDER
        assert all(json.load(open(c.files["manifest"]))["git_dirty"] for c in C.list_cells(fx, runs=["run1"]))
        print(f"[fixture] {len(C.list_cells(fx))} cells in the 2024 log schema ({meta['seconds']}s); run1 dirty, "
              f"no run1/ASSET_ORDER")
        full_out = os.path.join(tmp, "out_full")
        full_tau = test_end_to_end(fx, full_out)
        test_no_outcomes(fx)
        test_check_only(fx, tmp, full_out)
        test_choose_tau_and_failed(fx, tmp)
        test_resume_and_refusals(fx, tmp, full_out, full_tau)
        test_prereg_state(tmp)
        test_live_identity(tmp)
    print(f"ALL research.tests.test_critic_calibration TESTS PASSED ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
