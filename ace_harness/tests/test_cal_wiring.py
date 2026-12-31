"""Wiring of the opt-in calibrated-critic systems remo_cal / autogov_cal
(run_monthly, accounting, governance's autogov_cal preset, autogov_v2's
"admitted" demand, run_run1_refresh.sh). Offline: every LLM call is a stub.
Run: python -m ace_harness.tests.test_cal_wiring
"""
import contextlib
import dataclasses
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

from ace_harness.tests import cal_util
from ace_harness.tests import golden_util as gu

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_MODEL = "Qwen/Qwen2.5-32B-Instruct-AWQ"   # run_run1_refresh.sh's ACE_*_MODEL
_ID_RE = re.compile(r"^\[([a-z]{1,3}-\d{5})\] helpful=", re.MULTILINE)
_FIELDS = ("max_rounds", "submit_policy", "use_critic_gref", "skip_terminal_review", "convergence_eps_pp", "memory",
           "storage_mode", "stage_requires_admission", "stage_min_confidence", "max_staged_lessons", "exposure_mode",
           "exposure_min_net", "max_probation_shown", "reflect_bullet_check_cap", "freeze_mode", "freeze_window",
           "freeze_tau", "probe_every", "demand_signal", "debater_sizing_context", "use_risk_tuner")
# config_hash at K=3, no sizing, no RiskTuner, as computed at 8360f64 (before the cal systems existed)
_HASHES = {"v2": "b792343a6623", "debater_stop": "7e2481fc4ab8", "debater_equiv": "6da2fddb7f39",
           "dual_equiv": "40bd7917070c", "remo": "06b5f27d7bbb", "autogov": "a7281e924a4e"}
_LEGACY_V2_PRESETS = {"adap_v2": "v2", "debater_stop": "debater_stop", "remo": "remo", "autogov": "autogov"}


def _cfg(preset):
    from ace_harness import governance
    return governance.make_config(preset, max_rounds=3, debater_sizing_context=False, use_risk_tuner=False)


@contextlib.contextmanager
def _patched_chat(stub):
    import ace_harness.agents as agents_mod
    saved = agents_mod.chat
    agents_mod.chat = stub
    try:
        yield stub
    finally:
        agents_mod.chat = saved


@contextlib.contextmanager
def _stub_universe(make=None):
    """run_monthly.build_universe replaced (3-argument stub, as test_v2 does); calls are recorded."""
    from ace_harness import run_monthly
    saved = run_monthly.build_universe
    calls = []

    def stub(tickers, start, end):
        calls.append((tuple(tickers), start, end))
        return (make or gu.make_universe)()
    run_monthly.build_universe = stub
    try:
        yield calls
    finally:
        run_monthly.build_universe = saved


def _tau_file(directory, tau=7, name="tau.json", **overrides):
    path = os.path.join(directory, name)
    cal_util.write_tau_file(path, tau, **overrides)
    return path


def _sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# --- 1. defaults untouched -------------------------------------------------------------------
def test_defaults_untouched():
    from ace_harness import governance, make_table, audit_run, run_monthly
    assert tuple(f.name for f in dataclasses.fields(governance.GovernanceConfig)) == _FIELDS, "21 fields, unchanged"
    for preset, want in _HASHES.items():
        got = governance.config_hash(_cfg(preset))
        assert got == want, f"{preset}: config_hash {got} != {want} (a GovernanceConfig default or preset changed)"
    assert governance.PRESETS["autogov_cal"] == dict(governance.PRESETS["autogov"], demand_signal="admitted")
    legacy, cal = governance.config_dict(_cfg("autogov")), governance.config_dict(_cfg("autogov_cal"))
    assert {k for k in legacy if legacy[k] != cal[k]} == {"demand_signal"}
    assert governance.config_hash(_cfg("autogov_cal")) not in _HASHES.values()
    assert governance.GovernanceConfig().demand_signal == "gsto"
    for system, preset in _LEGACY_V2_PRESETS.items():
        assert run_monthly._V2_PRESETS[system] == preset
    assert run_monthly._V2_PRESETS["remo_cal"] == "remo" and run_monthly._V2_PRESETS["autogov_cal"] == "autogov_cal"
    assert run_monthly._GOV_SYSTEMS == tuple(_LEGACY_V2_PRESETS), "--gov stays limited to the legacy v2 presets"
    assert run_monthly.SYSTEMS[:-2] == ["baseline", "intra", "inter", "dual", "dual_session", "memory_only",
                                         "dual_permanent", *_LEGACY_V2_PRESETS]
    assert run_monthly.SYSTEMS[-2:] == ["remo_cal", "autogov_cal"]
    assert make_table.SYSTEMS[-2:] == [("remo_cal", "REMO-CAL"), ("autogov_cal", "AUTOGOV-CAL")]
    assert list(audit_run.SYSTEMS) == [s for s, _ in make_table.SYSTEMS]
    from research.common import campaign as C
    assert C.SYSDIRS["remo_cal"] == ("REMO-CAL", "ace", "remo_cal")
    assert C.SYSDIRS["autogov_cal"] == ("AUTOGOV-CAL", "ace", "autogov_cal")
    assert "remo_cal" not in C.CAMPAIGN_SYSDIRS and "autogov_cal" not in C.CAMPAIGN_SYSDIRS
    import inspect
    from ace_harness import autogov_v2
    src = inspect.getsource(autogov_v2)
    assert "critic_cal" not in src, "autogov_v2 must not depend on the calibrated critic"
    print("[cal_wiring] defaults untouched: 21 GovernanceConfig fields; every legacy preset's config_hash as at "
          "8360f64 (remo 06b5f27d7bbb, autogov a7281e924a4e); autogov_cal differs only in demand_signal")


# --- stubs --------------------------------------------------------------------------------------
def _hash_rubric(bits, system):
    """HashChat debater_override for RubricCritic: rubric JSON from the request hash; 1 in 6 is garbage."""
    if (bits >> 40) % 6 == 0:
        return "I cannot score this proposal."
    ids = _ID_RE.findall(system)
    dev = None if bits % 4 == 0 else {"asset": "ASSET_" + "ABCDE"[(bits >> 3) % 5],
                                      "direction": ("overweight", "underweight")[(bits >> 5) % 2],
                                      "metric": "6M-Mom", "value": f"{(bits >> 7) % 30 - 10}.00%"}
    lessons = [] if (bits >> 17) % 3 == 0 else [
        {"lesson": f"When 6M-Mom > {(bits >> 19) % 20}% size up to {5 + (bits >> 23) % 10}%",
         "confidence": ("high", "medium", "low")[(bits >> 27) % 3]}]
    return {"C1": (bits >> 9) % 5, "C3": (bits >> 12) % 5, "C4": (bits >> 15) % 5, "deviation": dev,
            "feedback": f"Adjust per screener ({bits % 997}).", "lessons": lessons,
            "should_store": bool((bits >> 30) & 1), "cited_id": ids[0] if ids and (bits >> 31) & 1 else "",
            "should_refine": bool((bits >> 32) & 1)}


class MonthScript:
    """agents.chat stub for the freeze tests. The critic (RubricCritic) replies by
    decision month: script[i] = (accept, store, cite) for the i-th distinct date
    in its user prompt. Every Reflector call returns one lesson and every Curator
    call adds one bullet, so memory has entries the critic can cite from month 2."""

    def __init__(self, assets, script):
        self.assets, self.script = list(assets), script
        self.dates, self.calls = [], []

    def __call__(self, model, messages, temperature=0.0, max_tokens=700, stop=None):
        system, user = messages[0]["content"], messages[1]["content"]
        role = gu.role_of(system)
        self.calls.append(role)
        if role == "solver":
            if not messages[-1]["content"].startswith("Observation:"):
                return "Action: get_market_screener[]"
            return "Action: Target_Allocations[" + json.dumps({a: 15.0 for a in self.assets} | {"CASH": 25.0}) + "]"
        if role == "debater":
            date = re.match(r"Date: (\S+)", user).group(1)
            if date not in self.dates:
                self.dates.append(date)
            accept, store, cite = self.script[self.dates.index(date)]
            ids = _ID_RE.findall(system)
            assert ids or not cite, f"{date}: the script cites memory, but the critic was shown none"
            score = 4 if accept else 0
            return json.dumps({"C1": score, "C3": score, "C4": score, "deviation": None, "feedback": "",
                               "lessons": [{"lesson": f"When 6M-Mom > 10% size up ({date})", "confidence": "high"}],
                               "should_store": store, "cited_id": ids[0] if cite else "", "should_refine": False})
        if role == "reflector":
            return json.dumps({"lessons": [{"lesson": f"Reflector rule {len(self.calls)}", "confidence": "high"}],
                               "bullet_checks": []})
        if role == "consolidator":
            return json.dumps([{"op": "add", "section": "RISK LESSONS", "content": f"rule {len(self.calls)}"}])
        return "{}"


def _run_v2(preset, chat, end="2024-12-31", n_days=520, tau=6):
    """RubricCritic inside the unchanged make_autogover_v2, wired as run_monthly wires it."""
    from ace_harness import accounting, engine_monthly
    from ace_harness.agents import Consolidator, Solver
    from ace_harness.autogov_v2 import make_autogover_v2
    from ace_harness.critic_cal import RubricCritic, with_task_context
    from ace_harness.memory import ExperienceMemory
    from ace_harness.risk_harness import ConvictionHarness
    from ace_harness.tests.test_core import with_real_chat
    u = gu.make_universe(n_days=n_days)
    chat.assets = list(u.anon_universe)
    with with_real_chat(chat), tempfile.TemporaryDirectory() as tmp:
        rh = ConvictionHarness(u)
        critic = RubricCritic(rh, tau=tau, max_rounds=3)
        solver = Solver(u, include_screener_tool=True, fallback_mode="equal_weight", max_tokens=800,
                        prompt_style="monthly")
        fn = make_autogover_v2(u, solver, critic, Consolidator(), ExperienceMemory(), os.path.join(tmp, "pb.txt"),
                               _cfg(preset), risk_harness=rh, verbose=False)
        fn = with_task_context(fn, critic)
        log = os.path.join(tmp, "decisions.jsonl")
        fn = accounting.wrap_with_decision_log(fn, log, u, rh)
        engine_monthly.run_backtest(u, fn, "2024-01-02", end, 1e6, os.path.join(tmp, "r.json"), 20)
        return accounting.read_decisions(log)


# --- 2. a parse failure is a revise and never an admission -------------------------------------
def test_parse_failure_is_revise_not_admitted():
    for preset in ("remo", "autogov", "autogov_cal"):
        u = gu.make_universe()
        chat = gu.HashChat(u.anon_universe, debater_override=lambda bits, system: "no JSON here, sorry")
        records = _run_v2(preset, chat, tau=0)   # tau 0: every parsed reply would be an accept
        assert len(records) == 11
        for rec in records:
            gov = rec["governance"]
            assert rec["admitted"] is False and rec["consolidated"] is False, (preset, rec["date"])
            assert gov["n_reviews"] == 3 and len(rec["rounds"]) == 3 and gov["stop_reason"] == "exhausted", gov
            assert all(rd["reviewed"] and rd["parse_ok"] is False and rd["verdict"] == "revise"
                       and rd["rubric"]["accept"] is False and rd["rubric"]["parse_error"] == "no_json"
                       for rd in rec["rounds"])
            assert gov["parse_fail"] is True
            if preset == "autogov":
                assert gov["demand"] is None   # no parsed review: no information
            if preset == "autogov_cal":
                assert gov["demand"] is None and gov["mode"] == "open" and gov["freeze"]["demand_window"] == []
        tokens = [rec["tokens"]["by_role"]["debater"] for rec in records]
        assert all(t["calls"] == 3 and t["unparsed"] == 3 for t in tokens), tokens[0]
    print("[cal_wiring] parse failure (remo, autogov, autogov_cal presets, tau 0): revise, never admitted, nothing "
          "consolidated, 3 reviews, stop 'exhausted', counted as unparsed debater replies")


# --- A1. the peer's MemoryCheck / Probe (demand_signal "admitted") ----------------------------
_A = (True, False, False)       # admitted, no g_sto, no citation  -> d = 0
_AC = (True, False, True)       # admitted, cites memory           -> d = 1 (open); 0 on a probe
_AS = (True, True, False)       # admitted and g_sto               -> d = 1
_RS = (False, True, False)      # rejected (store flag set)        -> not recorded


def _gov_seq(records, key):
    return [rec["governance"].get(key) for rec in records]


def test_admitted_demand_window():
    script = [_RS, _A, _RS, _A, _AC, _A, _A, _A, _A, _A, _AC]
    recs = _run_v2("autogov_cal", MonthScript([], script))
    assert len(recs) == 11
    assert [rec["admitted"] for rec in recs] == [s[0] for s in script]
    assert _gov_seq(recs, "demand") == [None, 0, None, 0, 1, 0, 0, 0, 0, 0, 0]
    windows = [rec["governance"]["freeze"]["demand_window"] for rec in recs]
    assert windows == [[], [0], [0], [0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0],
                       [0, 0, 0]], windows
    assert _gov_seq(recs, "mode") == ["open"] * 8 + ["frozen", "frozen", "probe"]
    assert _gov_seq(recs, "transition") == [None] * 7 + ["froze", None, None, "stayed_frozen"]
    # the legacy port (demand_signal "gsto") on the same replies counts every parsed review's store flag
    legacy = _run_v2("autogov", MonthScript([], script))
    assert _gov_seq(legacy, "demand")[:3] == [1, 0, 1], _gov_seq(legacy, "demand")
    print("[cal_wiring] autogov_cal window: rejected months add no entry, admitted months add g_sto OR cites "
          "(a citation alone keeps demand at 1); freezes after 3 admitted zero-demand months")


def test_probe_reopens_only_when_admitted_and_gsto():
    script = [_A, _A, _A, _A, _A, _A, _AC, _A, _A, _RS, _A, _A, _AS, _AC, _RS]
    recs = _run_v2("autogov_cal", MonthScript([], script), end="2025-04-30", n_days=700)
    assert len(recs) == 15, len(recs)
    modes = _gov_seq(recs, "mode")
    assert modes == ["open"] * 4 + ["frozen", "frozen", "probe", "frozen", "frozen", "probe", "frozen", "frozen",
                                    "probe", "open", "open"], modes
    trans = _gov_seq(recs, "transition")
    assert trans == [None, None, None, "froze", None, None, "stayed_frozen", None, None, "stayed_frozen", None,
                     None, "reopened", None, None], trans
    demand = _gov_seq(recs, "demand")
    assert demand[6] == 0, "admitted probe that only cites memory: demand 0 (cites never reopens)"
    assert demand[9] is None, "rejected probe with a store flag: no information"
    assert demand[12] == 1 and demand[13] == 1 and demand[14] is None
    windows = [rec["governance"]["freeze"]["demand_window"] for rec in recs]
    assert windows[12] == [] and windows[13] == [1] and windows[14] == [1], windows[12:]
    assert recs[12]["consolidated"] is True, "the reopening probe's experience is consolidated"
    assert recs[6]["consolidated"] is False and recs[9]["consolidated"] is False
    assert all(rec["consolidated"] is False for rec, m in zip(recs, modes) if m == "frozen")
    print("[cal_wiring] autogov_cal probes: an admitted citation-only probe and a rejected probe stay frozen; "
          "an admitted g_sto probe reopens memory and is consolidated")


# --- 3. run_system end to end -------------------------------------------------------------------
def _e2e(systems, tmp, tau_file=None, chats=None):
    """{system: (records, manifest, tokens, chat)} for run_system under with_real_chat(HashChat)."""
    from ace_harness import accounting, run_monthly
    from ace_harness.tests.test_core import with_real_chat
    out = {}
    with _stub_universe():
        for system in systems:
            u = gu.make_universe()
            chat = gu.HashChat(u.anon_universe, debater_override=_hash_rubric if system.endswith("_cal") else None)
            kw = {"critic_tau_file": tau_file} if system.endswith("_cal") else {}
            with with_real_chat(chat), contextlib.redirect_stdout(io.StringIO()):
                path = run_monthly.run_system(system, ["A", "B", "C", "D", "E"], "2024-01-02", "2024-12-31",
                                              os.path.join(tmp, system), adaptive_risk=False, **kw)
            paths = accounting.sidecar_paths(path)
            with open(paths["manifest"]) as f:
                manifest = json.load(f)
            out[system] = (accounting.read_decisions(paths["decisions"]), manifest,
                           accounting.load_tokens(path), chat, path)
    return out


def _first_debater_call(chat):
    return next(i for i, call in enumerate(chat.calls) if call[0] == "debater")


def test_run_system_end_to_end():
    from ace_harness import critic_cal, governance
    tau = 7
    with tempfile.TemporaryDirectory() as tmp:
        tau_file = _tau_file(tmp, tau)
        for d in ("remo", "autogov", "remo_cal", "autogov_cal"):
            os.makedirs(os.path.join(tmp, d))
        res = _e2e(("remo", "autogov", "remo_cal", "autogov_cal"), tmp, tau_file)
        for legacy, cal in (("remo", "remo_cal"), ("autogov", "autogov_cal")):
            recs, man, tok, chat, path = res[cal]
            l_recs, l_man, _, l_chat, _ = res[legacy]
            assert os.path.basename(path) == f"monthly_{cal}_convictionriskharness_results.json"
            # governance: remo_cal is plain remo; autogov_cal is its own preset (amendment A1)
            want_preset = "remo" if cal == "remo_cal" else "autogov_cal"
            assert man["governance_preset"] == want_preset
            assert man["governance_hash"] == governance.config_hash(_cfg(want_preset))
            assert l_man["governance_hash"] == _HASHES[legacy]
            if cal == "remo_cal":
                assert man["governance_hash"] == l_man["governance_hash"] == "06b5f27d7bbb"
                assert man["governance"] == l_man["governance"]
            else:
                diff = {k for k in man["governance"] if man["governance"][k] != l_man["governance"][k]}
                assert diff == {"demand_signal"} and man["governance"]["demand_signal"] == "admitted"
            # manifest: critic block, budgets, args
            critic = man["critic"]
            assert critic["kind"] == "rubric_cal" and critic["version"] == critic_cal.RUBRIC_VERSION
            assert critic["tau"] == tau and critic["tau_rule"] == critic_cal.TAU_RULE
            assert critic["template_sha256"] == critic_cal.template_sha256()
            assert critic["tau_file"] == os.path.abspath(tau_file)
            assert critic["tau_file_sha256"] == _sha256_file(tau_file)
            assert critic["max_tokens"] == critic_cal.RUBRIC_MAX_TOKENS == 800
            assert critic["tau_git_sha"] == "0" * 40 and critic["tau_prereg_tag_commit"] == "0" * 40   # cal_util
            assert set(critic["calibration"]) == {"n_parsed", "parse_rate", "accept_rate_at_tau"}
            assert man["output_budgets"]["debater"] == 800 and l_man["output_budgets"]["debater"] == 600
            assert man["args"]["critic_tau_file"] == tau_file
            assert "critic_tau_file" not in l_man["args"] and "critic" not in l_man
            assert man["status"] == "complete" and man["risk_tuner"] is False and man["info_lag"] == 0
            # rounds: rubric on every reviewed round of the cal arm, none on the legacy arm
            assert all("rubric" not in rd for rec in l_recs for rd in rec["rounds"])
            n_reviews = n_accept = n_fail = 0
            for rec in recs:
                gov = rec["governance"]
                assert gov["stop_reason"] in ("accept", "g_ref", "exhausted"), gov["stop_reason"]
                lessons = [l for rd in rec["rounds"] for l in rd.get("lessons") or []]
                for rd in rec["rounds"]:
                    assert rd["reviewed"]
                    rb = rd["rubric"]
                    n_reviews += 1
                    n_fail += not rb["parse_ok"]
                    assert rb["tau"] == tau and rb["parse_ok"] == rd["parse_ok"]
                    want_accept = bool(rb["parse_ok"] and rb["total"] >= tau)
                    assert rb["accept"] == want_accept and rd["verdict"] == ("accept" if want_accept else "revise")
                    n_accept += want_accept
                    assert rd["should_store"] == rb["store_signal"] and rd["should_refine"] == rb["refine_signal"]
                last = rec["rounds"][-1]["rubric"]
                assert rec["admitted"] == last["accept"]
                if cal == "remo_cal":
                    assert rec["consolidated"] == bool(rec["admitted"] and lessons), rec["date"]
                else:
                    want = bool(gov["mode"] != "frozen" and rec["admitted"] and last["store_signal"] and lessons)
                    assert rec["consolidated"] == want, rec["date"]
                    # A1 demand: admitted months only; d = g_sto OR cites (g_sto alone on a probe)
                    if not rec["admitted"]:
                        assert gov["demand"] is None
                    elif gov["mode"] == "probe":
                        assert gov["demand"] == int(last["store_signal"])
                    else:
                        assert gov["demand"] == int(last["store_signal"] or last["cites_memory"])
                # per-task tokens: every critic call is a "debater" call
                assert rec["tokens"]["by_role"]["debater"]["calls"] == len(rec["rounds"])
            assert n_fail > 0 and 0 < n_accept < n_reviews, (cal, n_fail, n_accept, n_reviews)
            assert any(r["admitted"] for r in recs) and not all(r["admitted"] for r in recs)
            assert tok["by_role"]["debater"]["calls"] == n_reviews
            assert set(tok["by_role"]) <= {"solver", "debater", "reflector", "consolidator"}, set(tok["by_role"])
            # month 1, round 1: the Solver sends exactly the requests of the legacy arm
            first, l_first = chat.calls[:_first_debater_call(chat)], l_chat.calls[:_first_debater_call(l_chat)]
            assert first == l_first and {c[0] for c in first} == {"solver"} and len(first) >= 2
        # some admitted month consolidated in each cal arm (otherwise the iff checks above are vacuous)
        assert any(r["consolidated"] for r in res["remo_cal"][0]) and any(r["consolidated"] for r in res["autogov_cal"][0])
        assert any(r["governance"]["demand"] is None for r in res["autogov_cal"][0])
    print("[cal_wiring] run_system remo_cal/autogov_cal end to end: governance hash (remo = 06b5f27d7bbb; "
          "autogov_cal own preset), critic block, debater budget 800, rubric per round with accept iff total >= tau, "
          "consolidation and A1 demand rules, month-1 round-1 Solver requests equal the legacy arm's, "
          "critic tokens under 'debater'")


# --- 4. refusals before build_universe, and the CLI ----------------------------------------------
def test_refusals_before_build_universe():
    from ace_harness import run_monthly
    with tempfile.TemporaryDirectory() as tmp:
        good = _tau_file(tmp, 7)
        bad = _tau_file(tmp, 7, name="bad.json", status="failed")
        ok = dict(adaptive_risk=False, critic_tau_file=good)
        cases = [
            ("remo_cal", dict(adaptive_risk=False), "--critic_tau_file is required"),
            ("autogov_cal", dict(ok, critic_tau_file=bad), "status is 'failed'"),
            ("remo_cal", dict(ok, critic_tau_file=os.path.join(tmp, "missing.json")), "cannot read tau file"),
            ("remo_cal", dict(ok, adaptive_risk=True), "--no_adaptive_risk"),
            ("autogov_cal", dict(ok, debater_sizing_context=True), "--debater_sizing_context"),
            ("remo_cal", dict(ok, risk_harness_type="simple"), "ConvictionHarness"),
            ("remo_cal", dict(ok, use_risk_harness=False), "ConvictionHarness"),
            ("autogov", dict(ok), "--critic_tau_file applies only to"),
            ("intra", dict(ok), "--critic_tau_file applies only to"),
            ("autogov_cal", dict(ok, gov_overrides={"freeze_mode": "off"}, gov_tag="x"), "--gov"),
            ("remo_cal", dict(ok, gov_tag="x"), "--gov"),
            ("autogov_cal", dict(ok, info_lag=1), "info_lag must be 0"),
            ("remo_cal", dict(ok, init_memory=os.path.join(tmp, "x_playbook.txt")), "--init_memory"),
            ("remo_cal", dict(ok, max_tokens=700), "--max_tokens must be 800"),
            ("remo_cal", dict(ok, include_screener_tool=False), "--no_screener"),
            ("remo_cal", dict(ok, truncate_context=True), "--truncate_context"),
            ("remo_cal", dict(ok, fallback_mode="cash"), "--fallback_mode"),
            ("autogov_cal", dict(ok, max_rounds=2), "max_rounds"),
        ]
        with _stub_universe() as calls:
            for system, kw, needle in cases:
                try:
                    run_monthly.run_system(system, ["A", "B"], "2024-01-02", "2024-03-04", tmp, **kw)
                    raise AssertionError(f"{system} {kw} was not refused")
                except ValueError as exc:
                    assert needle in str(exc), (system, kw, str(exc))
            assert calls == [], f"build_universe ran before a refusal: {calls}"
    print(f"[cal_wiring] {len(cases)} refused settings each raise ValueError before build_universe is called")


def _main(argv):
    """run_monthly.main(argv) -> exit code (0 when it returns)."""
    from ace_harness import run_monthly
    saved = sys.argv
    sys.argv = ["run_monthly"] + list(argv)
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            run_monthly.main()
        return 0, err.getvalue()
    except SystemExit as exc:
        return exc.code, err.getvalue()
    finally:
        sys.argv = saved


def test_cli():
    from ace_harness import run_monthly
    with tempfile.TemporaryDirectory() as tmp:
        good = _tau_file(tmp, 7)
        bad = _tau_file(tmp, 7, name="bad.json", rubric_version="rubric_cal_v0")
        out = os.path.join(tmp, "out")
        base = ["--tickers", "A", "B", "--output_dir", out]
        saved = run_monthly.run_system
        recorded = []
        run_monthly.run_system = lambda system, *a, **kw: recorded.append((system, kw))
        try:
            code, err = _main(["--systems", "remo_cal", "--no_adaptive_risk"] + base)
            assert code == 2 and "--critic_tau_file" in err, (code, err)
            code, err = _main(["--systems", "autogov_cal", "--no_adaptive_risk", "--critic_tau_file", bad] + base)
            assert code == 2 and "rubric_version" in err, (code, err)
            code, err = _main(["--systems", "remo_cal", "--critic_tau_file", good] + base)
            assert code == 2 and "--no_adaptive_risk" in err, (code, err)
            code, err = _main(["--systems", "intra", "--critic_tau_file", good] + base)
            assert code == 2 and "applies only to" in err, (code, err)
            code, err = _main(["--systems", "remo_cal", "--no_adaptive_risk", "--critic_tau_file", good,
                               "--gov", "freeze_mode=off", "--gov_tag", "x"] + base)
            assert code == 2 and "--gov" in err, (code, err)
            assert recorded == [], "nothing may run after a refusal"
            code, err = _main(["--systems", "remo_cal", "intra", "--no_adaptive_risk", "--critic_tau_file", good]
                              + base)
            assert code == 0, err
            assert [s for s, _ in recorded] == ["remo_cal", "intra"]
            assert recorded[0][1]["critic_tau_file"] == good and "critic_tau_file" not in recorded[1][1]
            code, err = _main(["--systems", "adap_v2", "--gov", "freeze_mode=off"] + base)
            assert code == 2 and "--gov requires --gov_tag" in err
        finally:
            run_monthly.run_system = saved
    print("[cal_wiring] CLI: a cal system without or with an invalid --critic_tau_file exits 2; the file goes to "
          "cal systems only (--systems remo_cal intra runs intra without it)")


# --- 5. run_run1_refresh.sh, DRY_RUN=1 -----------------------------------------------------------
_SCRIPT_VARS = ("DRY_RUN", "ROOT_DIR", "PYTHON", "OUT_ROOT", "RUN_LABEL", "LABEL_SEED", "ONLY", "FULL", "EXTRAS",
                "RISK_TUNER", "PREFIX_CACHING", "REUSE_DEBATER", "LOG_REQUESTS", "START_DATE", "END_DATE",
                "BASE_TSV", "HF_HOME", "PYTHONPATH")
_FAKE_VLLM = """#!/bin/sh
echo "$*" >> "$FAKE_VLLM_CALLS"
case "$*" in
  *--help*) echo "  --enable-prefix-caching, --no-enable-prefix-caching  (fake vllm)"; exit 0 ;;
esac
echo "fake vllm: refusing to serve" >&2
exit 3
"""


class DriverSandbox:
    """A snapshot of the working tree's ace_harness/ and run_run1_refresh.sh, committed in a
    fresh git repository (the cal pre-flight requires a clean tree), plus a fake vllm on PATH."""

    def __init__(self, tmp):
        self.tmp = tmp
        self.root = os.path.join(tmp, "repo")
        os.makedirs(self.root)
        shutil.copytree(os.path.join(_REPO, "ace_harness"), os.path.join(self.root, "ace_harness"),
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copy2(os.path.join(_REPO, "run_run1_refresh.sh"), self.root)
        git_env = dict(self._base_env(), GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
                       GIT_COMMITTER_EMAIL="t@t")
        for cmd in (["git", "init", "-q"], ["git", "add", "-A"], ["git", "commit", "-q", "-m", "snapshot"]):
            subprocess.run(cmd, cwd=self.root, env=git_env, check=True, capture_output=True)
        self.bin = os.path.join(tmp, "bin")
        os.makedirs(self.bin)
        with open(os.path.join(self.bin, "vllm"), "w") as f:
            f.write(_FAKE_VLLM)
        os.chmod(os.path.join(self.bin, "vllm"), 0o755)
        self.vllm_calls = os.path.join(tmp, "vllm_calls.txt")
        self.home = os.path.join(tmp, "home")
        self.out = os.path.join(tmp, "campaign_cal")
        os.makedirs(self.home)

    @staticmethod
    def _base_env():
        return {k: v for k, v in os.environ.items()
                if not k.startswith(("SLURM_", "ACE_", "VLLM_", "CRITIC_", "CAL_")) and k not in _SCRIPT_VARS}

    def run(self, **variables):
        env = dict(self._base_env(), PATH=self.bin + os.pathsep + os.environ.get("PATH", ""), HOME=self.home,
                   PYTHONDONTWRITEBYTECODE="1", GIT_OPTIONAL_LOCKS="0", FAKE_VLLM_CALLS=self.vllm_calls,
                   DRY_RUN="1", ROOT_DIR=self.root, PYTHON=sys.executable, OUT_ROOT=self.out, RUN_LABEL="run1")
        env.update({k: str(v) for k, v in variables.items()})
        before = self.tree()
        proc = subprocess.run(["bash", os.path.join(self.root, "run_run1_refresh.sh")], cwd=self.root, env=env,
                              capture_output=True, text=True, timeout=600)
        assert self.tree() == before, f"the dry run wrote files: {sorted(set(self.tree()) ^ set(before))}"
        return proc

    def tree(self):
        """Every file and directory under the sandbox except .git, with size and mtime."""
        out = {}
        for top in (self.root, self.home, self.out):
            for dirpath, dirnames, filenames in os.walk(top):
                dirnames[:] = [d for d in dirnames if d != ".git"]
                for name in dirnames + filenames:
                    p = os.path.join(dirpath, name)
                    st = os.lstat(p)
                    out[p] = (st.st_size, st.st_mtime_ns)
        return out

    def vllm_args(self):
        if not os.path.exists(self.vllm_calls):
            return []
        with open(self.vllm_calls) as f:
            return [line.strip() for line in f if line.strip()]


def _cell_commands(stdout):
    return [line for line in stdout.splitlines() if line.startswith("+ ") and "ace_harness.run_monthly" in line]


def test_run_run1_refresh_dry_run():
    from ace_harness import universes, vllm_port
    with tempfile.TemporaryDirectory() as tmp:
        box = DriverSandbox(tmp)
        # default port, legacy cells: commands unchanged (no --log_requests, no tau file)
        p = box.run(ONLY="mag7:remo mag7:harness")
        assert p.returncode == 0, p.stderr
        serve = [l for l in p.stdout.splitlines() if " vllm serve " in l]
        assert len(serve) == 1 and "--port 8000 " in serve[0] and serve[0].startswith("+ env -u VLLM_PORT vllm"), serve
        cmds = _cell_commands(p.stdout)
        assert len(cmds) == 1 and "--systems remo --no_adaptive_risk" in cmds[0]
        assert "--log_requests" not in cmds[0] and "--critic_tau_file" not in cmds[0]
        assert "yesharnessgpt.py" in p.stdout and "DRY RUN complete" in p.stdout
        assert box.vllm_args() == [], "PREFIX_CACHING=on never asks vllm for its flags"
        # LOG_REQUESTS=1 adds --log_requests to legacy ace cells
        p = box.run(ONLY="mag7:remo mag7:autogov", LOG_REQUESTS=1)
        assert p.returncode == 0 and all("--log_requests" in c for c in _cell_commands(p.stdout)), p.stdout
        # VLLM_PORT=auto: the port vllm_port derives from SLURM_JOB_ID (8267, or the next free one)
        assert vllm_port.first_port("1234567") == 8267
        p = box.run(ONLY="mag7:remo", VLLM_PORT="auto", SLURM_JOB_ID="1234567")
        assert p.returncode == 0, p.stderr
        port = int(re.search(r"--port (\d+) ", p.stdout).group(1))
        assert port == vllm_port.auto_port("1234567") and 8267 <= port < 8900, port
        for bad in ({"VLLM_PORT": "abc"}, {"VLLM_PORT": "80"}, {"VLLM_PORT": "auto"}):
            p = box.run(ONLY="mag7:remo", **bad)
            assert p.returncode != 0 and "VLLM_PORT" in p.stderr, (bad, p.stderr)
        # ReAct cells talk to port 8000 only
        p = box.run(ONLY="mag7:remo mag7:qwen", VLLM_PORT="8123")
        assert p.returncode != 0 and "ReAct scripts use port 8000" in p.stderr, p.stderr
        # cal cells
        cal = "mag7:remo_cal mag7:autogov_cal"
        p = box.run(ONLY=cal, PREFIX_CACHING="off")
        assert p.returncode != 0 and "CRITIC_TAU_FILE" in p.stderr, p.stderr
        tau = os.path.join(tmp, "tau.json")
        cal_util.write_tau_file(tau, 7, model=_MODEL)
        p = box.run(ONLY=cal, PREFIX_CACHING="off", CRITIC_TAU_FILE="tau.json")
        assert p.returncode != 0 and "absolute path" in p.stderr, p.stderr
        for var, value in (("PREFIX_CACHING", "on"), ("RISK_TUNER", "on")):
            env = {"PREFIX_CACHING": "off", "CRITIC_TAU_FILE": tau, var: value}
            p = box.run(ONLY=cal, **env)
            assert p.returncode != 0 and f"{var}=off" in p.stderr, (var, p.stderr)
        p = box.run(ONLY=cal, PREFIX_CACHING="off", CRITIC_TAU_FILE=tau)
        assert p.returncode != 0 and "price snapshot is incomplete" in p.stderr, p.stderr
        cache = os.path.join(box.out, "price_cache")
        os.makedirs(cache)
        for t in universes.ordered("mag7"):
            open(os.path.join(cache, f"ace__{t}__2023-01-01__2025-01-01.pkl"), "w").close()
        p = box.run(ONLY=cal + " mag7:remo", PREFIX_CACHING="off", CRITIC_TAU_FILE=tau)
        assert p.returncode == 0, p.stderr
        cmds = _cell_commands(p.stdout)
        assert len(cmds) == 3
        for c, system in zip(cmds, ("remo_cal", "autogov_cal", "remo")):
            assert f"--systems {system} --no_adaptive_risk" in c, c
            if system.endswith("_cal"):
                assert f"--critic_tau_file {tau}" in c and "--log_requests" in c, c
            else:
                assert "--critic_tau_file" not in c and "--log_requests" not in c, c
        sha = _sha256_file(tau)
        assert f"would write {box.out}/run1/CRITIC_TAU ({sha} {tau})" in p.stdout, p.stdout
        assert f"vllm_" in p.stdout and "enable_prefix_caching=False" in p.stdout
        assert "--no-enable-prefix-caching" in [l for l in p.stdout.splitlines() if " vllm serve " in l][0]
        assert all("--help" in a for a in box.vllm_args()), box.vllm_args()
        # an invalid tau file fails; one not written yet is a WARNING in a dry run
        bad = os.path.join(tmp, "bad.json")
        cal_util.write_tau_file(bad, 7, model=_MODEL, prereg=dict(cal_util.VALID_PREREG, head_contains_tag=False))
        p = box.run(ONLY=cal, PREFIX_CACHING="off", CRITIC_TAU_FILE=bad)
        assert p.returncode != 0 and "head_contains_tag" in p.stderr and "git tag -a autogov-cal-prereg" in p.stderr
        p = box.run(ONLY=cal, PREFIX_CACHING="off", CRITIC_TAU_FILE=os.path.join(tmp, "not_yet.json"))
        assert p.returncode == 0 and "WARNING: CRITIC_TAU_FILE" in p.stdout and "check-tau" in p.stdout, p.stdout
        # a real (not dry) run whose vllm does not list --no-enable-prefix-caching stops before anything is
        # written to RUN_DIR (box.run asserts the tree is unchanged); module and the venv are stand-ins
        os.makedirs(os.path.join(box.home, "log"), exist_ok=True)
        os.makedirs(os.path.join(box.root, "ReAct", "venv", "bin"), exist_ok=True)
        open(os.path.join(box.root, "ReAct", "venv", "bin", "activate"), "w").close()
        with open(os.path.join(box.bin, "module"), "w") as f:
            f.write("#!/bin/sh\nexit 0\n")
        os.chmod(os.path.join(box.bin, "module"), 0o755)
        with open(os.path.join(box.bin, "vllm"), "w") as f:
            f.write(_FAKE_VLLM.replace("--enable-prefix-caching, --no-enable-prefix-caching", "--enable-prefix-caching"))
        p = box.run(ONLY=cal, PREFIX_CACHING="off", CRITIC_TAU_FILE=tau, DRY_RUN="0", SLURM_JOB_ID="901",
                    VLLM_PORT="auto")
        assert p.returncode != 0 and "does not list --no-enable-prefix-caching" in p.stderr, (p.stdout, p.stderr)
        assert not os.path.exists(os.path.join(box.out, "run1")), "a refused job writes nothing to RUN_DIR"
        with open(os.path.join(box.bin, "vllm"), "w") as f:
            f.write(_FAKE_VLLM)
        # a dirty tree is refused for cal cells (legacy cells only warn)
        with open(os.path.join(box.root, "ace_harness", "universes.py"), "a") as f:
            f.write("\n# local edit\n")
        p = box.run(ONLY=cal, PREFIX_CACHING="off", CRITIC_TAU_FILE=tau)
        assert p.returncode != 0 and "clean tree" in p.stderr and "universes.py" in p.stderr, p.stderr
        p = box.run(ONLY="mag7:remo")
        assert p.returncode == 0 and "WARNING: working tree has uncommitted changes" in p.stdout
    print("[cal_wiring] run_run1_refresh.sh DRY_RUN: port 8000 by default, VLLM_PORT=auto from SLURM_JOB_ID, ReAct "
          "cells refuse another port; cal cells need an absolute valid CRITIC_TAU_FILE, PREFIX_CACHING=off, "
          "RISK_TUNER=off, a clean tree and the price snapshot, and get --critic_tau_file and --log_requests; "
          "no dry run writes a file, nor a real run whose vllm lacks --no-enable-prefix-caching")


def run_all():
    test_defaults_untouched()
    test_parse_failure_is_revise_not_admitted()
    test_admitted_demand_window()
    test_probe_reopens_only_when_admitted_and_gsto()
    test_run_system_end_to_end()
    test_refusals_before_build_universe()
    test_cli()
    test_run_run1_refresh_dry_run()
    print("CAL WIRING TESTS PASSED")


if __name__ == "__main__":
    run_all()
