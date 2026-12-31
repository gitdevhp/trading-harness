"""Test helpers for the calibrated critic (ace_harness/critic_cal.py).

write_tau_file(path, tau, **overrides) writes a tau.json that
critic_cal.load_tau accepts (for max_rounds=3, in this checkout and process)
unless an override breaks it. An override replaces the whole top-level value;
pass DROP to delete a key (tau=DROP deletes "tau"). VALID_SERVING and
VALID_PREREG are the valid nested blocks, e.g.
serving=dict(cal_util.VALID_SERVING, prefix_caching="on").
"""
import json

from ace_harness import critic_cal, llm_client

DROP = object()

VALID_SERVING = {"prefix_caching": "off", "vllm_log_prefix_caching": "False",
                 "llm_base_url": "http://127.0.0.1:8000/v1"}
VALID_PREREG = {"tag": critic_cal.PREREG_TAG, "tag_commit": "0" * 40, "head_contains_tag": True,
                "doc_at_tag": True, "doc_unchanged": True, "doc_template_sha_matches": True,
                "code_unchanged_since_tag": True}
# inputs.cells of the registered calibration set (load_tau checks run, universe and sysdir of each)
VALID_CELLS = [{"cell": c, "run": c.split("/")[0], "universe": c.split("/")[1], "sysdir": c.split("/")[2]}
               for c in critic_cal.registered_cells()]
# rows per sysdir (198 + 198 + 153 = 549)
_BY_SYSDIR_N = {"debater": 198, "debater_stop": 198, "adap": 153}

# A plausible distribution of rubric totals over the parsed rows (sums to 540).
_COUNTS = (0, 1, 3, 8, 20, 45, 80, 110, 120, 90, 45, 15, 3)
_N_EXPECTED = 549


def valid_tau_record(tau, **overrides) -> dict:
    n_parsed = sum(_COUNTS)
    totals = [t for t, c in enumerate(_COUNTS) for _ in range(c)]
    shares = {str(t): sum(x >= t for x in totals) / n_parsed for t in range(critic_cal.MAX_TOTAL + 2)}
    at_tau = shares.get(str(tau), 0.0) if critic_cal._is_int(tau) else 0.0
    rec = {
        "status": "complete", "tau": tau, "tau_rule": critic_cal.TAU_RULE,
        "rubric_version": critic_cal.RUBRIC_VERSION, "template_sha256": critic_cal.template_sha256(),
        "items": list(critic_cal.RUBRIC_ITEMS), "item_max": critic_cal.ITEM_MAX, "max_rounds": 3,
        "max_tokens": critic_cal.RUBRIC_MAX_TOKENS, "model": llm_client.DEBATER_MODEL, "temperature": 0.0,
        "info_lag": 0, "serving": dict(VALID_SERVING),
        "n_expected": _N_EXPECTED, "n_rows": _N_EXPECTED, "n_parsed": n_parsed,
        "parse_rate": n_parsed / _N_EXPECTED, "truncation_rate": 0.0,
        "distribution": {str(t): c for t, c in enumerate(_COUNTS)},
        "item_distributions": {k: {str(v): 0 for v in range(critic_cal.ITEM_MAX + 1)}
                               for k in critic_cal.RUBRIC_ITEMS},
        "by_sysdir": {s: {"n": n, "accept_rate_at_tau": at_tau, "parse_rate": 1.0}
                      for s, n in _BY_SYSDIR_N.items()},
        "by_universe": {}, "median_low": 7, "median_high": 7, "shares": shares,
        "accept_rate_at_tau": {"parsed": at_tau, "all_rows": at_tau * n_parsed / _N_EXPECTED},
        "direction_mix": {"well_calibrated": 0.5, "decrease_risk": 0.3, "increase_conviction": 0.2},
        "deviation_null_share": 0.2, "refine_true_share": 0.3, "store_true_share": 0.4,
        "uses_outcomes": False, "prereg": dict(VALID_PREREG),
        "inputs": {"campaign": "/tmp/campaign_2024", "price_cache": "/tmp/campaign_2024/price_cache",
                   "selection_sha256": "0" * 64, "cells": [dict(c) for c in VALID_CELLS]},
        "git_sha": "0" * 40, "git_dirty": False, "sessions": [], "created_utc": "2026-12-30T00:00:00Z",
    }
    if tau is DROP:
        rec.pop("tau")
    for key, value in overrides.items():
        if value is DROP:
            rec.pop(key, None)
        else:
            rec[key] = value
    return rec


def write_tau_file(path, tau, **overrides) -> dict:
    rec = valid_tau_record(tau, **overrides)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1, sort_keys=True)
    return rec
