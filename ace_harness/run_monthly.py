"""
Runs the self-improvement structures against engine_monthly.py — your
"fair portbench" script's exact protocol (same-close execution,
calendar-month rebalance, no warmup, equal-weight start, 15bps fees,
$1M default capital).

The Solver here uses prompt_style="monthly": its system prompt has the
same wording as your pasted DECISION_FUNCTION (same Rules, same "ReAct
format" header, same invalid-allocation nudge text; the tool order and the
portfolio-status format differ) — see agents.py's Solver._build_prompt().
Both `get_market_screener` and `get_portfolio_status` are available by
default, matching every version of your script (they always exposed both tools).

Systems (paper name -> --systems value):
  BASE             baseline        (this Solver + the ConvictionHarness; the paper's HARNESS
                                    row is ReAct/yesharnessgpt.py, not this system)
  HARNESS+DEBATER  intra
  HARNESS+MEMORY   memory_only
  DUAL             dual            (fixed ReMo as originally run)
  REMO             remo            (ReMo Algorithm 1 for the critic's lessons: stored only for
                                    admitted tasks; the monthly Reflector's lessons are stored
                                    every month, admitted or not)
  AUTOGOV          autogov         (AutoGovern Algorithm 2, the peer's method, for the critic's
                                    lessons; the Reflector's lessons are stored in every month
                                    whose mode is not frozen, including probe months that stay
                                    frozen, outside admission and g_sto)
  ADAP             adap_v2         (AutoGovern + outcome grounding; see governance.py)
  DEBATER+STOP     debater_stop    (ADAP's stops without memory)
  REMO-CAL         remo_cal        (opt-in: REMO's preset with the calibrated rubric critic,
                                    ace_harness/critic_cal.py; needs --critic_tau_file)
  AUTOGOV-CAL      autogov_cal     (opt-in: AUTOGOV with the calibrated rubric critic and the
                                    peer's MemoryCheck/Probe demand, preset autogov_cal; its
                                    Reflector writes as AUTOGOV's; needs --critic_tau_file)

Every run writes <stem>_tokens.json, <stem>_manifest.json and
<stem>_decisions.jsonl next to <stem>_results.json (see accounting.py).

The RiskTuner (an LLM that retunes the risk harness monthly) applies only to
memory systems and is ON by default for backward compatibility; pass
--no_adaptive_risk for the clean ablation in which every system shares the
same fixed risk harness.

Opt-in protocol and logging switches (defaults reproduce the 2024 campaign):
  --info_lag 1     decisions on day t see closes through the previous trading
                   day (screener, risk harness, Reflector, portfolio status);
                   trades still execute at t's close. Outputs get the tag
                   suffix _lag1 so they never overwrite lag-0 outputs.
  --log_requests   write <stem>_requests.jsonl: one line per LLM request with
                   hashes of the exact request and reply (ACE_REQUEST_LOG_FULL=1
                   also stores the messages and replies).

Usage (from the directory containing ace_harness/):

    python -m ace_harness.run_monthly --systems adap_v2 --no_adaptive_risk \
        --tickers AAPL MSFT NVDA AVGO AMD ADBE QCOM TXN AMAT MU AMZN TSLA PEP COST HON GOOGL META NFLX \
        --start 2024-01-01 --end 2024-12-31 --output_dir ./results
"""
import argparse
import contextlib
import os

from ace_harness.market import MarketUniverse
from ace_harness.engine_monthly import run_backtest
from ace_harness.memory import ExperienceMemory
from ace_harness.agents import Solver, Debater, Consolidator, RiskTuner
from ace_harness.risk_harness import (
    GPTInstitutionalRiskHarness, SimpleTrailingRiskHarness, SimpleMomentumHarness, ConvictionHarness,
)
from ace_harness import accounting, governance, harnesses, llm_client
from ace_harness.autogov_v2 import make_autogover_v2
from ace_harness.llm_client import reset_token_counts

DEFAULT_UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "AVGO", "AMD", "ADBE", "QCOM", "TXN",
    "AMAT", "MU", "AMZN", "TSLA", "PEP", "COST", "HON", "GOOGL", "META", "NFLX",
]

_MEMORY_SYSTEMS = ("inter", "dual", "memory_only", "dual_permanent", "adap_v2", "remo", "autogov",
                   "remo_cal", "autogov_cal")
_V2_PRESETS = {"adap_v2": "v2", "debater_stop": "debater_stop", "remo": "remo", "autogov": "autogov",
               "remo_cal": "remo", "autogov_cal": "autogov_cal"}
# opt-in calibrated-critic systems (critic_cal.RubricCritic); tau only through --critic_tau_file
_CAL_SYSTEMS = ("remo_cal", "autogov_cal")
# --gov / --gov_tag ablations: the legacy v2 presets only (a cal system's governance is fixed)
_GOV_SYSTEMS = tuple(s for s in _V2_PRESETS if s not in _CAL_SYSTEMS)
_ROUND_SYSTEMS = ("intra", "dual", "dual_session", *_V2_PRESETS)
# set through their own flags so tag, manifest and every system stay consistent
_RESERVED_GOV_KEYS = {"use_risk_tuner": "--no_adaptive_risk", "debater_sizing_context": "--debater_sizing_context",
                      "max_rounds": "--max_rounds"}
SYSTEMS = ["baseline", "intra", "inter", "dual", "dual_session", "memory_only", "dual_permanent",
           *_V2_PRESETS]

_RISK_HARNESS_CLASSES = {
    "gpt": GPTInstitutionalRiskHarness,
    "simple": SimpleTrailingRiskHarness,
    "momentum": SimpleMomentumHarness,
    "conviction": ConvictionHarness,
}


INFO_LAGS = (0, 1)


def _critic_cal():
    """critic_cal, imported only when a cal system runs (no legacy path loads it)."""
    from ace_harness import critic_cal
    return critic_cal


def cal_arg_problems(critic_tau_file=None, gov_overrides=None, gov_tag=None, info_lag=0, init_memory=None,
                     use_risk_harness=True, risk_harness_type="conviction", adaptive_risk=True,
                     debater_sizing_context=False, include_screener_tool=True, truncate_context=False,
                     fallback_mode="equal_weight", max_tokens=800):
    """Why remo_cal / autogov_cal cannot run with these settings ([] if they can).
    tau is calibrated at lag 0 on the campaign's Solver settings with the default
    ConvictionHarness and the presets' own governance, so anything else is refused."""
    out = []
    if critic_tau_file is None:
        out.append("--critic_tau_file is required for " + "/".join(_CAL_SYSTEMS)
                   + "; research/stage1/calibrate_critic.py writes tau.json")
    if gov_overrides or gov_tag:
        out.append("--gov / --gov_tag are refused: the governance preset is fixed")
    if info_lag != 0:
        out.append(f"info_lag must be 0 (tau is calibrated at lag 0), got {info_lag!r}")
    if init_memory:
        out.append("--init_memory is refused: memory starts empty")
    if not use_risk_harness or risk_harness_type != "conviction":
        out.append("needs the default ConvictionHarness (--risk_harness_type conviction, no --no_risk_harness)")
    if adaptive_risk:
        out.append("needs --no_adaptive_risk (the critic describes the fixed default harness)")
    if debater_sizing_context:
        out.append("--debater_sizing_context is refused")
    if not include_screener_tool:
        out.append("--no_screener is refused")
    if truncate_context:
        out.append("--truncate_context is refused")
    if fallback_mode != "equal_weight":
        out.append(f"--fallback_mode must be equal_weight, got {fallback_mode!r}")
    if max_tokens != 800:
        out.append(f"--max_tokens must be 800 (the campaign's Solver budget), got {max_tokens!r}")
    return out


def build_universe(tickers, start, end, info_lag=0):
    universe = MarketUniverse(tickers, info_lag=info_lag)
    universe.prefetch(start, end)
    return universe


def execute(universe, decision_fn, start, end, initial_capital, output_file, rebalance_days,
            system, args, risk_harness=None, extra_manifest=None, label=None, log_requests=False):
    """Run one backtest with full accounting: decision log, manifest, tokens.
    log_requests: truncate <stem>_requests.jsonl and log every LLM request of
    this backtest to it (the previous request-log setting is restored after)."""
    paths = accounting.sidecar_paths(output_file)
    decision_fn = accounting.wrap_with_decision_log(decision_fn, paths["decisions"], universe, risk_harness)
    request_log = os.path.abspath(paths["requests"]) if log_requests else llm_client.get_request_log()
    extra = dict(extra_manifest or {})
    extra.setdefault("info_lag", int(getattr(universe, "info_lag", 0) or 0))
    extra.update(request_log=request_log, request_log_full=bool(request_log) and llm_client.request_log_full())
    accounting.write_json(paths["manifest"],
                          accounting.build_manifest(output_file, system, args, universe, extra))
    reset_token_counts()
    with (llm_client.request_log(paths["requests"]) if log_requests else contextlib.nullcontext()):
        run_backtest(universe, decision_fn, start, end, initial_capital, output_file, rebalance_days)
    tok = accounting.write_tokens_sidecar(output_file, decision_fn.per_task)["totals"]
    accounting.finalize_manifest(paths["manifest"], tokens=tok)
    print(f"[{label or system}] done -> {output_file}")
    print(f"[tokens]   calls={tok['calls']}  prompt={tok['prompt']:,}  "
          f"completion={tok['completion']:,}  total={tok['total']:,}")
    return output_file


def run_system(system, tickers, start, end, output_dir, initial_capital=1_000_000.0,
                rebalance_days=20, max_rounds=3, use_risk_harness=True, risk_harness_type="conviction",
                adaptive_risk=True, include_screener_tool=True, fallback_mode="equal_weight",
                truncate_context=False, max_tokens=800, gov_overrides=None, gov_tag=None,
                init_memory=None, debater_sizing_context=False, info_lag=0, log_requests=False,
                critic_tau_file=None):
    """critic_tau_file: tau.json of the calibration job (research/stage1/calibrate_critic.py),
    required by remo_cal / autogov_cal and refused by every other system."""
    run_args = dict(locals())
    if critic_tau_file is None:
        run_args.pop("critic_tau_file")  # legacy manifests' args stay as they were
    elif system not in _CAL_SYSTEMS:
        raise ValueError("--critic_tau_file applies only to " + ", ".join(_CAL_SYSTEMS))
    tau_info = None
    if system in _CAL_SYSTEMS:
        problems = cal_arg_problems(critic_tau_file=critic_tau_file, gov_overrides=gov_overrides, gov_tag=gov_tag,
                                    info_lag=info_lag, init_memory=init_memory, use_risk_harness=use_risk_harness,
                                    risk_harness_type=risk_harness_type, adaptive_risk=adaptive_risk,
                                    debater_sizing_context=debater_sizing_context,
                                    include_screener_tool=include_screener_tool, truncate_context=truncate_context,
                                    fallback_mode=fallback_mode, max_tokens=max_tokens)
        if problems:
            raise ValueError(f"{system}: " + "; ".join(problems))
        tau_info = _critic_cal().load_tau(critic_tau_file, max_rounds=max_rounds)  # ValueError(reason) if invalid
    if gov_overrides and system not in _GOV_SYSTEMS:
        raise ValueError("--gov applies only to " + ", ".join(_GOV_SYSTEMS))
    reserved = sorted(set(gov_overrides or {}) & set(_RESERVED_GOV_KEYS))
    if reserved:
        raise ValueError(f"set {reserved} with " + ", ".join(_RESERVED_GOV_KEYS[k] for k in reserved) + ", not --gov")
    if info_lag not in INFO_LAGS:
        raise ValueError(f"info_lag must be one of {INFO_LAGS}, got {info_lag!r}")
    # lag 0 calls build_universe exactly as before (tests replace it with a 3-argument stub)
    universe = (build_universe(tickers, start, end, info_lag=info_lag) if info_lag
                else build_universe(tickers, start, end))
    if int(getattr(universe, "info_lag", 0) or 0) != info_lag:
        raise RuntimeError(f"build_universe returned a universe with info_lag="
                           f"{getattr(universe, 'info_lag', 0)}, expected {info_lag}")
    solver = Solver(universe, include_screener_tool=include_screener_tool, fallback_mode=fallback_mode,
                     max_tokens=max_tokens, truncate_context=truncate_context, prompt_style="monthly")
    debater = Debater()

    is_adaptive = use_risk_harness and adaptive_risk and system in _MEMORY_SYSTEMS

    tag = f"monthly_{system}" + (f"_{gov_tag}" if gov_tag else "")
    if system in _ROUND_SYSTEMS:  # non-default ablations never overwrite the main outputs
        tag += "_sizing" if debater_sizing_context else ""
        tag += f"_k{max_rounds}" if max_rounds != 3 else ""
    if not include_screener_tool:
        tag += "_noscreener"
    if use_risk_harness:
        tag += f"_{risk_harness_type}riskharness"
        tag += "_adaptive" if is_adaptive else ""
    tag += f"_lag{info_lag}" if info_lag else ""  # lagged outputs (and playbooks) never overwrite lag-0 ones
    output_file = os.path.join(output_dir, f"{tag}_results.json")
    paths = accounting.sidecar_paths(output_file)
    memory_path = os.path.join(output_dir, f"{tag}_playbook.txt")

    risk_harness_cls = _RISK_HARNESS_CLASSES[risk_harness_type]
    risk_harness = risk_harness_cls(universe) if use_risk_harness else None
    risk_params_path = os.path.join(output_dir, f"{tag}_riskparams.json") if use_risk_harness else None
    risk_tuner = RiskTuner() if is_adaptive else None
    extra = {"tag": tag, "risk_tuner": is_adaptive, "debater_sizing_context": debater_sizing_context,
             "info_lag": info_lag}
    if tau_info is not None:  # the calibrated critic replaces the legacy Debater (reviews only)
        cc = _critic_cal()
        debater = cc.RubricCritic(risk_harness, tau=tau_info["tau"], max_rounds=max_rounds)
        accept_rate = tau_info.get("accept_rate_at_tau")
        extra["critic"] = {
            "kind": "rubric_cal", "version": cc.RUBRIC_VERSION, "template_sha256": tau_info["template_sha256"],
            "tau": tau_info["tau"], "tau_rule": tau_info["tau_rule"], "tau_file": tau_info["tau_file"],
            "tau_file_sha256": tau_info["tau_file_sha256"], "tau_git_sha": tau_info.get("git_sha"),
            "tau_prereg_tag_commit": (tau_info.get("prereg") or {}).get("tag_commit"),
            "max_tokens": cc.RUBRIC_MAX_TOKENS,
            "calibration": {"n_parsed": tau_info.get("n_parsed"), "parse_rate": tau_info.get("parse_rate"),
                            "accept_rate_at_tau": accept_rate.get("parsed") if isinstance(accept_rate, dict)
                            else None}}
        extra["output_budgets"] = dict(accounting._output_budgets(run_args), debater=cc.RUBRIC_MAX_TOKENS)

    def memory_for_run():
        memory, info = accounting.prepare_memory(memory_path, init_from=init_memory,
                                                 evidence_path=paths["evidence"])
        extra.update(info)
        return memory

    if system == "baseline":
        decision_fn = harnesses.make_baseline(universe, solver)
        if risk_harness is not None:
            decision_fn = harnesses.wrap_with_risk_harness(decision_fn, risk_harness)

    elif system == "intra":
        decision_fn = harnesses.make_intra_task(universe, solver, debater, max_rounds=max_rounds,
                                                sizing_context=debater_sizing_context)
        if risk_harness is not None:
            decision_fn = harnesses.wrap_with_risk_harness(decision_fn, risk_harness)

    elif system == "inter":
        decision_fn = harnesses.make_inter_task(
            universe, solver, debater, Consolidator(), memory_for_run(), memory_path,
            risk_harness=risk_harness, risk_tuner=risk_tuner, risk_params_path=risk_params_path,
        )

    elif system == "dual":
        decision_fn = harnesses.make_dual_timescale(
            universe, solver, debater, Consolidator(), memory_for_run(), memory_path, max_rounds=max_rounds,
            risk_harness=risk_harness, risk_tuner=risk_tuner, risk_params_path=risk_params_path,
            sizing_context=debater_sizing_context,
        )

    elif system == "dual_session":
        decision_fn = harnesses.make_dual_session(
            universe, solver, debater, Consolidator(), max_rounds=max_rounds, risk_harness=risk_harness,
        )

    elif system == "memory_only":
        decision_fn = harnesses.make_memory_only(
            universe, solver, debater, Consolidator(), memory_for_run(), memory_path,
            risk_harness=risk_harness, risk_tuner=risk_tuner, risk_params_path=risk_params_path,
        )

    elif system == "dual_permanent":
        decision_fn = harnesses.make_dual_permanent(
            universe, solver, debater, Consolidator(), memory_for_run(), memory_path,
            risk_harness=risk_harness, risk_tuner=risk_tuner, risk_params_path=risk_params_path,
        )

    elif system in _V2_PRESETS:
        cfg = governance.make_config(_V2_PRESETS[system], gov_overrides, max_rounds=max_rounds,
                                     debater_sizing_context=debater_sizing_context, use_risk_tuner=is_adaptive)
        memory = memory_for_run() if cfg.memory == "on" else ExperienceMemory()
        evidence = governance.EvidenceStore.load(extra.get("init_evidence_from"))
        if extra.get("init_memory_from") and not extra.get("init_evidence_from") \
                and cfg.exposure_mode == "evidence_gated":
            print("WARNING: --init_memory has no _evidence.json next to it; every warm-start bullet starts "
                  "on probation and is hidden from the Solver until realized data confirms it")
        extra.update(governance=governance.config_dict(cfg), governance_hash=governance.config_hash(cfg),
                     governance_preset=_V2_PRESETS[system])
        decision_fn = make_autogover_v2(
            universe, solver, debater, Consolidator(), memory, memory_path, cfg,
            evidence=evidence, evidence_path=paths["evidence"],
            risk_harness=risk_harness, risk_tuner=risk_tuner, risk_params_path=risk_params_path,
        )
        if tau_info is not None:  # hands the critic each task's date and drifted holdings
            decision_fn = _critic_cal().with_task_context(decision_fn, debater)

    else:
        raise ValueError(f"Unknown system: {system}")

    return execute(universe, decision_fn, start, end, initial_capital, output_file, rebalance_days,
                   system, run_args, risk_harness=risk_harness, extra_manifest=extra, label=tag,
                   log_requests=log_requests)


def main():
    parser = argparse.ArgumentParser(description="Run self-improvement backtests on the monthly-rebalance engine")
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS, default=["dual_permanent"])
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_UNIVERSE)
    parser.add_argument("--start", type=str, default="2024-01-01")
    parser.add_argument("--end", type=str, default="2024-12-31")
    parser.add_argument("--output_dir", type=str, default="./results")
    parser.add_argument("--initial_capital", type=float, default=1_000_000.0)
    parser.add_argument("--rebalance-days", type=int, default=20, dest="rebalance_days",
                         help="only affects the Solver's 'decision horizon' prompt text — the engine's actual "
                              "rebalance trigger is always the first trading day of each new calendar month")
    parser.add_argument("--max_rounds", type=int, default=3,
                         help="max Solver<->Debater rounds per task (intra/dual/dual_session/adap_v2/remo/"
                              "debater_stop — dual_permanent always does one review + at most one revision)")
    parser.add_argument("--no_risk_harness", action="store_true", help="disable the risk-management layer")
    parser.add_argument("--risk_harness_type", choices=["gpt", "simple", "momentum", "conviction"],
                         default="conviction",
                         help="'conviction' (default) matches your latest script's apply_institutional_harness")
    parser.add_argument("--no_adaptive_risk", action="store_true",
                         help="disable the LLM RiskTuner for memory systems (the clean ablation: every system "
                              "then shares the same fixed risk harness)")
    parser.add_argument("--no_screener", action="store_true",
                         help="drop the get_market_screener tool — OFF by default because every version of "
                              "your script always exposes both get_market_screener and get_portfolio_status")
    parser.add_argument("--fallback_mode", choices=["cash", "equal_weight"], default="equal_weight",
                         help="what the Solver falls back to if parsing ever fails (matches this script's "
                              "equal-weight fallback by default)")
    parser.add_argument("--truncate_context", action="store_true",
                         help="resend only [system, user, last_2_messages] each turn instead of full history "
                              "(off by default, matching your latest script, which sends full history)")
    parser.add_argument("--max_tokens", type=int, default=800,
                         help="per-turn output budget for the Solver (matches yesharnessgpt.py's max_tokens=800)")
    parser.add_argument("--gov", action="append", default=[], metavar="KEY=VALUE",
                         help="override one ADAP-v2 GovernanceConfig field (repeatable), e.g. "
                              "--gov exposure_mode=all; requires --gov_tag so ablations never overwrite ADAP")
    parser.add_argument("--gov_tag", type=str, default=None, help="suffix for the output tag of a --gov ablation")
    parser.add_argument("--debater_sizing_context", action="store_true",
                         help="give the Debater the universe-relative sizing block — applies to every debate "
                              "system (intra, dual, adap_v2, remo, debater_stop) alike")
    parser.add_argument("--init_memory", metavar="PLAYBOOK",
                         help="warm-start memory from ANOTHER finished run's *_playbook.txt (and its "
                              "_evidence.json, if present), e.g. to carry 2024 memory into 2025; the source is "
                              "never modified. Without it memory starts empty and any playbook left in "
                              "--output_dir is moved aside")
    parser.add_argument("--info_lag", type=int, choices=INFO_LAGS, default=0,
                         help="1: decisions on day t use closes through the previous trading day (screener, risk "
                              "harness, Reflector, portfolio status); trades still execute at t's close. Outputs "
                              "get the tag suffix _lag1. 0 (default) is the original same-close protocol")
    parser.add_argument("--log_requests", action="store_true",
                         help="write <stem>_requests.jsonl with one line per LLM request (hashes of the request "
                              "and reply; ACE_REQUEST_LOG_FULL=1 also stores messages and replies)")
    parser.add_argument("--critic_tau_file", metavar="PATH", default=None,
                         help="tau.json written by research/stage1/calibrate_critic.py; required by remo_cal and "
                              "autogov_cal (validated before anything runs) and passed to those systems only")
    args = parser.parse_args()

    cal = [s for s in args.systems if s in _CAL_SYSTEMS]
    if cal and not args.critic_tau_file:
        parser.error(f"{', '.join(cal)} needs --critic_tau_file (tau.json from research/stage1/calibrate_critic.py)")
    if args.critic_tau_file and not cal:
        parser.error("--critic_tau_file applies only to " + ", ".join(_CAL_SYSTEMS))
    if cal:
        problems = cal_arg_problems(
            critic_tau_file=args.critic_tau_file, gov_overrides=args.gov, gov_tag=args.gov_tag,
            info_lag=args.info_lag, init_memory=args.init_memory, use_risk_harness=not args.no_risk_harness,
            risk_harness_type=args.risk_harness_type, adaptive_risk=not args.no_adaptive_risk,
            debater_sizing_context=args.debater_sizing_context, include_screener_tool=not args.no_screener,
            truncate_context=args.truncate_context, fallback_mode=args.fallback_mode, max_tokens=args.max_tokens)
        if problems:
            parser.error(f"{', '.join(cal)}: " + "; ".join(problems))
        try:
            _critic_cal().load_tau(args.critic_tau_file, max_rounds=args.max_rounds)
        except ValueError as exc:
            parser.error(f"--critic_tau_file {args.critic_tau_file}: {exc}")

    overrides = dict(governance.parse_override(o) for o in args.gov)
    if overrides and not args.gov_tag:
        parser.error("--gov requires --gov_tag")
    if overrides and any(s not in _GOV_SYSTEMS for s in args.systems):
        parser.error("--gov applies only to " + ", ".join(_GOV_SYSTEMS))
    reserved = sorted(set(overrides) & set(_RESERVED_GOV_KEYS))
    if reserved:
        parser.error(f"set {reserved} with " + ", ".join(_RESERVED_GOV_KEYS[k] for k in reserved) + ", not --gov")

    os.makedirs(args.output_dir, exist_ok=True)
    for system in args.systems:
        run_system(
            system, args.tickers, args.start, args.end, args.output_dir,
            initial_capital=args.initial_capital, rebalance_days=args.rebalance_days, max_rounds=args.max_rounds,
            use_risk_harness=not args.no_risk_harness, risk_harness_type=args.risk_harness_type,
            adaptive_risk=not args.no_adaptive_risk, include_screener_tool=not args.no_screener,
            fallback_mode=args.fallback_mode, truncate_context=args.truncate_context, max_tokens=args.max_tokens,
            gov_overrides=overrides, gov_tag=args.gov_tag, init_memory=args.init_memory,
            debater_sizing_context=args.debater_sizing_context, info_lag=args.info_lag,
            log_requests=args.log_requests,
            **({"critic_tau_file": args.critic_tau_file} if system in _CAL_SYSTEMS else {}),
        )


if __name__ == "__main__":
    main()
