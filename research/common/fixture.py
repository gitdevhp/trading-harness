"""A small, realistic campaign tree in the exact cluster layout, for testing
Step 0 and Stage 1 code without the cluster.

    python3 -m research.common.fixture OUT_DIR [--seed 0] [--runs run1 run2 run3] [--systems ...]
                                               [--legacy_schema]

What it writes (root = OUT_DIR):
  price_cache/<source>__<TICKER>__<lo>__<hi>.pkl   synthetic daily prices
      (2023-01-02 .. 2024-12-31, US-style holidays removed, one ticker halted
      one day), one file per ticker for source "ace" and for each ReAct
      script's source, under that script's own download window. The ReAct
      sources hold Close only, with their own relative noise of about 2e-4
      (source_frame), because on the cluster each script downloaded its own
      prices: a ReAct cell replays only on its own source.
  runK/ASSET_ORDER, RUN_CONFIG, COMMIT, RISK_TUNER, ENV_<job>.txt,
      price_cache.sha256; run1 also git_diff_<job>.patch (only an
      "#SBATCH --time" change). run1 keeps the canonical order, other runs a
      fixed shuffle (LABEL_SEED 2, 3, ... as in run_run1_refresh.sh). The
      run1-only features follow the run's NAME, so --runs run2 run3 has no
      dirty run.
  runK/<universe>/<sysdir>/ ace cells produced by the real
      ace_harness.run_monthly.run_system (campaign flags: conviction harness,
      no RiskTuner, equal_weight fallback, max_tokens 800, $1M) reading the
      snapshot through ACE_PRICE_CACHE, with a deterministic prompt-hash LLM
      (ace_harness.tests.golden_util.HashChat with a rarely-accepting critic
      and solver_weights, which also covers more than 32 assets) behind the
      real llm_client.chat, so token sidecars are filled. Every request is
      checked against the campaign decoding (temperature 0.0, the campaign
      model, CAMPAIGN_BUDGETS); a change fails the build.
      With build_fixture(legacy_schema=True) / --legacy_schema the 2024
      campaign sysdirs are then rewritten to the 2024 log schema
      (to_legacy_schema; byte-identical to what the 2024 accounting.py
      wrote): no playbook_snapshot / reflection / curator / info_* keys, no
      rounds[].lessons or feedback_full, no info_lag / request_log in the
      manifest. base and memlog (Stage 1) always keep the full schema. The
      default keeps the full schema everywhere.
  runK/<universe>/{qwen,react,harness}/ produced by the real ReAct scripts
      (private uncached imports, run_backtest called directly) with a fake
      OpenAI client: <sysdir>_results_raw.json + PROVENANCE. The fake answers
      with hash-derived allocations, except on chosen months where it never
      emits an Action, so the script falls back to 100/N: REACT is equal
      weight in every month in (run1, first universe) and in all but 2 months
      elsewhere; HARNESS falls back (harness(EW)) in 2 months per cell; QWEN
      in 1.
  FIXTURE.json  what was built, including every fallback month (ground truth
      for tests; the real campaign has no such file).

Everything is restored afterwards (agents.chat, llm_client._client, env vars,
accounting._git/_utc_now, market._download_ticker, sys.argv); the patched
ReAct modules are never cached. No network. Deterministic for a given seed.
"""
import argparse
import contextlib
import hashlib
import inspect
import io
import json
import os
import platform
import random
import re
import sys
import time
import types

import numpy as np
import pandas as pd

from research.common import campaign as C
from research.common.harness_replay import import_react_script

MODEL = "Qwen/Qwen2.5-32B-Instruct-AWQ"
FIXED_UTC = "2026-10-01T00:00:00Z"
DEFAULT_UNIVERSES = {
    "mag7": ["ALFA", "BRVO", "CHRL", "DLTA", "ECHO"],
    "balanced15": ["ALFA", "CHRL", "ECHO", "FXTR", "GOLF", "HOTL", "INDA"],
}
DEFAULT_SYSTEMS = ("qwen", "react", "harness", "memory", "debater", "dual", "adap", "remo", "autogov",
                   "debater_stop")
HALT = ("BRVO", "2024-05-15")  # one ticker misses one day, so common trading days matter
HOLIDAYS = ["2023-01-16", "2023-02-20", "2023-04-07", "2023-05-29", "2023-06-19", "2023-07-04", "2023-09-04",
            "2023-11-23", "2023-12-25", "2024-01-01", "2024-01-15", "2024-02-19", "2024-03-29", "2024-05-27",
            "2024-06-19", "2024-07-04", "2024-09-02", "2024-11-28", "2024-12-25"]
_RT_FLAG_SYSDIRS = ("memory", "dual", "adap", "remo", "autogov", "memlog")  # driver passes --no_adaptive_risk
_NS = types.SimpleNamespace


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


_RUN_NUM = re.compile(r"run(\d+)$")


def label_seed(run):
    """run1 -> 0 (canonical), run2 -> 2, run3 -> 3, runK -> K (campaign_2024's seeds)."""
    m = _RUN_NUM.match(run)
    if not m:
        raise ValueError(f"run names must look like run1, run2, ...; got {run!r}")
    k = int(m.group(1))
    return 0 if k == 1 else k


def ordered(name, tickers, seed):
    """ace_harness/universes.py's rule: seed 0 canonical, else a fixed shuffle.
    A shuffle that happens to equal the canonical order is rotated by one so
    every replicate really relabels the assets."""
    out = list(tickers)
    if seed:
        random.Random(f"{seed}:{name}").shuffle(out)
        if out == list(tickers):
            out = out[1:] + out[:1]
    return out


# ---------------------------------------------------------------------------
# Prices
# ---------------------------------------------------------------------------

def synthetic_prices(tickers, seed=0, first="2023-01-02", last="2024-12-31"):
    """{TICKER: DataFrame(Open, Close)} on business days minus HOLIDAYS. One
    market factor with a spring-2024 sell-off, per-ticker beta, drift and
    idiosyncratic vol, so vol targeting binds in some months and not others.
    Each ticker's path depends only on (seed, ticker)."""
    days = pd.bdate_range(first, last).difference(pd.to_datetime(HOLIDAYS))
    n = len(days)
    mrng = np.random.default_rng([seed, 7919])
    m_drift = np.where(days < pd.Timestamp("2024-04-01"), 0.0007, 0.0006)
    m_drift = np.where((days >= pd.Timestamp("2024-04-01")) & (days < pd.Timestamp("2024-05-15")), -0.003, m_drift)
    m_vol = np.where((days >= pd.Timestamp("2024-04-01")) & (days < pd.Timestamp("2024-06-01")), 0.02, 0.012)
    market = m_drift + m_vol * mrng.standard_normal(n)
    out = {}
    for t in sorted({str(x).upper() for x in tickers}):
        rng = np.random.default_rng([seed, int(_sha(t)[:8], 16)])
        beta = rng.uniform(0.7, 1.5)
        drift = rng.uniform(-0.0004, 0.0012)
        idio = rng.uniform(0.008, 0.022)
        r = drift + beta * market + idio * rng.standard_normal(n)
        close = rng.uniform(20, 400) * np.cumprod(1.0 + r)
        opn = np.r_[close[0], close[:-1]] * (1.0 + 0.004 * rng.standard_normal(n))
        df = pd.DataFrame({"Open": opn, "Close": close}, index=pd.DatetimeIndex(days, name="Date"))
        if t == HALT[0]:
            df = df.drop(pd.Timestamp(HALT[1]))
        out[t] = df
    return out


SOURCE_NOISE = 2e-4  # relative close noise of each ReAct source against the ace snapshot


def source_frame(df, source, ticker, seed=0):
    """The frame a source's snapshot holds for this ticker. "ace" is the
    synthetic frame itself (Open and Close). Each ReAct source keeps only
    Close, multiplied by 1 + SOURCE_NOISE * N(0, 1) drawn from (seed, source,
    ticker): on the cluster every script downloaded its own adjusted prices,
    so a ReAct cell replays only on its own source and an analysis that reads
    the wrong snapshot fails at tol 1e-6."""
    if source == "ace":
        return df
    rng = np.random.default_rng([seed, int(_sha(source)[:8], 16), int(_sha(ticker)[:8], 16)])
    noise = 1.0 + SOURCE_NOISE * rng.standard_normal(len(df))
    return pd.DataFrame({"Close": df["Close"].to_numpy() * noise}, index=df.index.copy())


def write_price_cache(cache_dir, frames, start, end, seed=0):
    """Pickle each frame under every source's name and window (source_frame:
    ReAct sources keep only Close, with their own small noise)."""
    os.makedirs(cache_dir, exist_ok=True)
    for t, df in frames.items():
        for source in ("ace", "yesharnessgpt", "noharness", "qwen_port"):
            lo, hi = C.price_window(source, start, end)
            full = source_frame(df, source, t, seed)
            part = full[(full.index >= pd.Timestamp(lo)) & (full.index < pd.Timestamp(hi))]
            part.to_pickle(C.price_cache_path(cache_dir, source, t, start, end))


def _cache_sha256(cache_dir):
    lines = []
    for name in sorted(os.listdir(cache_dir)):
        if name.endswith(".pkl"):
            with open(os.path.join(cache_dir, name), "rb") as f:
                lines.append(f"{hashlib.sha256(f.read()).hexdigest()}  {name}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# LLM stubs
# ---------------------------------------------------------------------------

def _critic(bits, system):
    """golden_util.HashChat's critic reply, but accepting about 1 review in 9
    (2024's critic almost never accepted)."""
    h = f"{bits:064x}"
    return {
        "verdict": "accept" if bits % 9 == 0 else "revise",
        "direction": ("increase_conviction", "decrease_risk", "well_calibrated")[(bits >> 2) % 3],
        "feedback": f"Resize per screener (fb-{h[:8]}).",
        "lessons": [{"lesson": f"When 6M-Mom > {10 + (bits >> 4) % 20}% size up to {5 + (bits >> 9) % 10}% "
                               f"(d{h[:6]})",
                     "confidence": ("high", "medium", "low")[(bits >> 12) % 3]}],
        "should_store": bool((bits >> 14) & 1),
        "should_refine": bool((bits >> 15) & 1),
    }


# the 2024 campaign's decoding: temperature 0.0, one model, these output budgets
# (Solver: run_monthly --max_tokens 800; agents.py constants for the others)
CAMPAIGN_BUDGETS = {"solver": 800, "debater": 600, "reflector": 4096, "consolidator": 2048, "risk_tuner": 200}


def check_decoding(model, temperature, max_tokens, role):
    """Fail the fixture build loudly if a request leaves the campaign decoding."""
    if temperature != 0.0:
        raise AssertionError(f"fixture: {role} request with temperature={temperature!r}; the campaign uses 0.0")
    if model != MODEL:
        raise AssertionError(f"fixture: {role} request for model {model!r}; the campaign model is {MODEL!r} "
                             f"(is ACE_SOLVER_MODEL / ACE_DEBATER_MODEL / ACE_CONSOLIDATOR_MODEL set?)")
    want = CAMPAIGN_BUDGETS.get(role)
    if want is not None and max_tokens != want:
        raise AssertionError(f"fixture: {role} request with max_tokens={max_tokens!r}; the campaign used {want}")


class _FakeOpenAI:
    """OpenAI-client stand-in for llm_client.chat: replies from reply_fn, usage ~ chars/4.
    Every request must use the campaign decoding (check_decoding)."""

    def __init__(self, reply_fn):
        from ace_harness.tests.golden_util import role_of

        def create(model, messages, temperature, max_tokens, stop):
            check_decoding(model, temperature, max_tokens, role_of(messages[0]["content"]))
            text = reply_fn(model, messages, temperature=temperature, max_tokens=max_tokens, stop=stop)
            p = sum(len(m["content"]) for m in messages) // 4
            c = max(1, len(text) // 4)
            choice = _NS(message=_NS(content=text), finish_reason="stop")
            return _NS(usage=_NS(prompt_tokens=p, completion_tokens=c, total_tokens=p + c), choices=[choice])
        self.chat = _NS(completions=_NS(create=create))


class ReactFakeClient:
    """Fake OpenAI client for the ReAct scripts. Deterministic replies from a
    hash of the request; on fallback dates it never emits an Action (or JSON),
    so the script uses its 100/N fallback. Every request must use the
    campaign decoding (temperature 0.0, max_tokens 800, model MODEL); the
    defaults are sentinels so a call that omits them fails too."""

    _UNSET = object()

    def __init__(self, fallback_dates, salt):
        self.fallback_dates = set(fallback_dates)
        self.salt = salt
        self.chat = _NS(completions=_NS(create=self.create))

    def create(self, model, messages, temperature=_UNSET, max_tokens=_UNSET, stop=None):
        check_decoding(model, temperature, max_tokens, "solver")
        first = messages[0]["content"]
        date = re.search(r"\d{4}-\d{2}-\d{2}", first).group(0)
        assets = list(dict.fromkeys(re.findall(r"ASSET_[A-Z]+", first)))
        h = _sha(self.salt + "\x1f".join(m["role"] + ":" + m["content"] for m in messages))
        weights = {}
        for i, a in enumerate(assets):
            w = int(h[(2 * i) % 60:(2 * i) % 60 + 2], 16) % 40
            weights[a] = 0 if w < 6 else w  # the model leaves some assets out
        weights["CASH"] = int(h[-2:], 16) % 30
        if date in self.fallback_dates:
            text = "Thought: I need more information before deciding."
        elif len(messages) == 1:  # qwen_port: one prompt, JSON answer
            text = json.dumps(weights)
        elif messages[-1]["role"] == "user" and messages[-1]["content"].startswith("Observation:"):
            text = "Thought: allocate.\nAction: Target_Allocations[" + json.dumps(weights) + "]"
        else:
            text = "Thought: look at the data.\nAction: get_market_screener[]"
        choice = _NS(message=_NS(content=text, reasoning=None), finish_reason="stop")
        return _NS(choices=[choice], usage=_NS(prompt_tokens=len(first) // 4, completion_tokens=len(text) // 4,
                                               total_tokens=(len(first) + len(text)) // 4))


def solver_weights(assets):
    """golden_util.HashChat's Solver weights, for any number of assets.
    HashChat takes 2 hex digits per asset from one 64-digit sha256, so it
    stops at 32 assets (diversified40 has 40). This variant stretches the
    digest with sha256(h + ":k") blocks; its first 64 digits are HashChat's
    own, so for up to 32 assets the replies are exactly HashChat's."""
    assets = list(assets)
    n_blocks = max(0, (2 * len(assets) - 1) // 64)

    def weights(bits, system):
        h = f"{bits:064x}"
        ext = h + "".join(_sha(f"{h}:{k}") for k in range(1, n_blocks + 1))
        out = {a: int(ext[2 * i:2 * i + 2], 16) % 40 for i, a in enumerate(assets)}
        out["CASH"] = int(h[-2:], 16) % 30
        return out
    return weights


# 2024 decisions.jsonl schema (ace_harness/accounting.py before commit 8eacb9d):
# the record and round keys, in order. Anything else was added later.
LEGACY_RECORD_KEYS = ("task_idx", "date", "portfolio_value", "pre_weights", "close_prices", "executed",
                      "pre_harness", "risk_params", "rounds", "admitted", "consolidated", "memory_size",
                      "governance", "tokens")
LEGACY_ROUND_KEYS = ("round", "allocations", "reviewed", "verdict", "direction", "should_refine", "should_store",
                     "parse_ok", "n_lessons", "feedback", "harnessed")
LEGACY_FEEDBACK_CHARS = 300
# manifest keys the 2024 run_monthly.run_system did not write (top level, and inside args)
LEGACY_DROP_MANIFEST = ("info_lag", "request_log", "request_log_full")
LEGACY_DROP_ARGS = ("info_lag", "log_requests")


def to_legacy_schema(cell_dir):
    """Rewrite an ace cell's decisions.jsonl and manifest.json in place to the
    2024 campaign schema: records keep only LEGACY_RECORD_KEYS, rounds only
    LEGACY_ROUND_KEYS (feedback cut to 300 characters), so playbook_snapshot,
    critic_playbook, solver_playbook, reflection, curator, risk_tuner_deltas,
    info_*, rounds[].lessons, rounds[].feedback_full and rounds[].playbook are
    gone; the manifest loses LEGACY_DROP_MANIFEST and args LEGACY_DROP_ARGS.
    Key order and every remaining value are unchanged (json.dumps(default=float)
    as accounting writes them; manifest with indent=2 as write_json does)."""
    for path in sorted(os.listdir(cell_dir)):
        full = os.path.join(cell_dir, path)
        if path.endswith("_decisions.jsonl"):
            out = []
            with open(full) as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    rounds = []
                    for rd in rec.get("rounds") or []:
                        rd = {k: rd[k] for k in LEGACY_ROUND_KEYS if k in rd}
                        if isinstance(rd.get("feedback"), str):
                            rd["feedback"] = rd["feedback"][:LEGACY_FEEDBACK_CHARS]
                        rounds.append(rd)
                    rec = {k: rec[k] for k in LEGACY_RECORD_KEYS if k in rec}
                    rec["rounds"] = rounds
                    out.append(json.dumps(rec, default=float) + "\n")
            with open(full, "w") as f:
                f.writelines(out)
        elif path.endswith("_manifest.json") and ".stale." not in path:
            from ace_harness import accounting
            with open(full) as f:
                man = json.load(f)
            for k in LEGACY_DROP_MANIFEST:
                man.pop(k, None)
            for k in LEGACY_DROP_ARGS:
                (man.get("args") or {}).pop(k, None)
            accounting.write_json(full, man)


def _no_download(*args, **kwargs):
    raise RuntimeError("fixture: a price file is missing from the snapshot (no downloads allowed)")


@contextlib.contextmanager
def _patched(obj, name, value):
    saved = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, saved)


@contextlib.contextmanager
def _env(**values):
    saved = {k: os.environ.get(k) for k in values}
    os.environ.update({k: str(v) for k, v in values.items()})
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ---------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------

def _run_ace_cell(cell_dir, sysdir, tickers, start, end, chat_stub):
    from ace_harness import run_monthly
    import ace_harness.agents as agents_mod
    import ace_harness.llm_client as llm
    system = C.SYSDIRS[sysdir].system
    adaptive = sysdir not in _RT_FLAG_SYSDIRS
    argv = [os.path.join(C.REPO_ROOT, "ace_harness", "run_monthly.py"), "--tickers", *tickers, "--start", start,
            "--end", end, "--output_dir", cell_dir, "--risk_harness_type", "conviction", "--initial_capital",
            "1000000", "--fallback_mode", "equal_weight", "--max_tokens", "800", "--systems", system]
    argv += [] if adaptive else ["--no_adaptive_risk"]
    kwargs = dict(risk_harness_type="conviction", initial_capital=1_000_000.0, fallback_mode="equal_weight",
                  max_tokens=800, adaptive_risk=adaptive)
    if sysdir == "memlog" and "log_requests" in inspect.signature(run_monthly.run_system).parameters:
        kwargs["log_requests"] = True
        argv.append("--log_requests")
    os.makedirs(cell_dir, exist_ok=True)
    saved = (agents_mod.chat, llm._client, list(sys.argv))
    agents_mod.chat = getattr(llm, "_unpatched_chat", llm.chat)
    llm._client = _FakeOpenAI(chat_stub)
    sys.argv[:] = argv
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            run_monthly.run_system(system, list(tickers), start, end, cell_dir, **kwargs)
    finally:
        agents_mod.chat, llm._client = saved[0], saved[1]
        sys.argv[:] = saved[2]


def _run_react_cell(cell_dir, sysdir, tickers, start, end, fallback_dates, salt, commit):
    script = C.SYSDIRS[sysdir].system
    # a private copy, never cached: it gets the fake client and a filled data cache
    mod = import_react_script(script, fresh=True)
    mod.client = ReactFakeClient(fallback_dates, salt)
    mod.MODEL_NAME = MODEL
    mod._download_ticker = _no_download
    os.makedirs(cell_dir, exist_ok=True)
    out = os.path.join(cell_dir, f"{sysdir}_results_raw.json")
    with contextlib.redirect_stdout(io.StringIO()):
        mod.run_backtest(start, end, 1_000_000.0, list(tickers), out, 20, 0)
    with open(os.path.join(cell_dir, "PROVENANCE"), "w") as f:
        f.write(f"commit={commit} script={script} model={MODEL} date={FIXED_UTC}\n")
    return out


def _fallback_months(dates, run, uni, sysdir, seed, all_ew):
    rng = random.Random(f"{seed}:{run}:{uni}:{sysdir}")
    if sysdir == "react":
        if all_ew:
            return list(dates)
        keep = set(rng.sample(list(dates), 2))
        return [d for d in dates if d not in keep]
    k = 2 if sysdir == "harness" else 1
    return sorted(rng.sample(list(dates), k))


_PATCH = """diff --git a/run_run1_refresh.sh b/run_run1_refresh.sh
index 3f1c2a9..8be41d0 100755
--- a/run_run1_refresh.sh
+++ b/run_run1_refresh.sh
@@ -1,5 +1,5 @@
 #!/usr/bin/env bash
-#SBATCH --time=72:00:00
+#SBATCH --time=24:00:00
 #SBATCH --nodes=1
 #SBATCH --mem=64gb
 #SBATCH --output=log/run1_refresh_%j.out
"""


def build_fixture(root, runs=("run1", "run2", "run3"), universes=None, systems=DEFAULT_SYSTEMS,
                  start="2024-01-01", end="2024-12-31", seed=0, legacy_schema=False):
    """Build the fixture campaign under root (must be empty or absent) and
    return its FIXTURE.json metadata. See the module docstring.

    legacy_schema: True rewrites the ace cells of the 2024 campaign sysdirs
    (CAMPAIGN_SYSDIRS) to the 2024 log schema (to_legacy_schema), as the real
    campaign_2024 files are; use it to test anything that reads 2024 logs.
    The Stage 1 sysdirs base and memlog are new runs and always keep the full
    current schema. False (the default, for existing callers that use the
    campaign memory cells as stand-ins for logged reruns) keeps the full
    schema everywhere. FIXTURE.json["legacy_schema"] lists the sysdirs
    rewritten.
    run1 is special by NAME, not by position: only a run called run1 gets the
    dirty tree (git_diff patch, git_dirty manifests) and the all-equal-weight
    REACT universe. Job ids are 1700000 + the run number."""
    import ace_harness.market as market_mod
    from ace_harness import accounting
    from ace_harness.tests import golden_util as gu

    t0 = time.time()
    universes = {k: [t.upper() for t in v] for k, v in (universes or DEFAULT_UNIVERSES).items()}
    unknown = [s for s in systems if s not in C.SYSDIRS]
    if unknown:
        raise ValueError(f"unknown sysdirs {unknown}")
    root = os.path.abspath(root)
    if os.path.exists(root) and os.listdir(root):
        raise FileExistsError(f"{root} is not empty")
    os.makedirs(root, exist_ok=True)
    cache = os.path.join(root, "price_cache")
    all_tickers = sorted({t for v in universes.values() for t in v})
    frames = synthetic_prices(all_tickers, seed=seed)
    write_price_cache(cache, frames, start, end, seed=seed)
    sha256 = _cache_sha256(cache)
    commit = hashlib.sha1(f"fixture:{seed}".encode()).hexdigest()
    host = platform.node() or "fixture-host"
    first_uni = next(iter(universes))
    meta = {"root": root, "seed": seed, "start": start, "end": end, "runs": list(runs), "systems": list(systems),
            "universes": universes, "commit": commit, "jobs": {}, "asset_order": {}, "fallback_dates": {},
            "halt": list(HALT), "source_noise": SOURCE_NOISE,
            "legacy_schema": sorted(s for s in systems if legacy_schema and s in C.CAMPAIGN_SYSDIRS
                                    and C.SYSDIRS[s].kind == "ace")}

    def fake_git(*args):
        if args[:1] == ("rev-parse",):
            return commit
        if args[:1] == ("status",):
            return fake_git.status
        return None

    ace_sys = [s for s in systems if C.SYSDIRS[s].kind == "ace"]
    react_sys = [s for s in systems if C.SYSDIRS[s].kind == "react"]
    with contextlib.ExitStack() as stack:
        stack.enter_context(_patched(market_mod, "_download_ticker", _no_download))
        stack.enter_context(_patched(accounting, "_git", fake_git))
        stack.enter_context(_patched(accounting, "_utc_now", lambda: FIXED_UTC))
        stack.enter_context(_env(ACE_PRICE_CACHE=cache))
        for run in runs:
            run_dir = os.path.join(root, run)
            os.makedirs(run_dir)
            lseed = label_seed(run)
            job = str(1700000 + int(_RUN_NUM.match(run).group(1)))
            dirty = run == "run1"
            fake_git.status = " M run_run1_refresh.sh" if dirty else ""
            meta["jobs"][run] = job
            order = {u: ordered(u, t, lseed) for u, t in universes.items()}
            meta["asset_order"][run] = order
            with open(os.path.join(run_dir, "ASSET_ORDER"), "w") as f:
                f.writelines(f"{u}: {' '.join(t)}\n" for u, t in order.items())
            cfg = (f"start={start} end={end} model={MODEL} max_tokens=800 capital=1000000 rebalance_days=20 "
                   f"commit={commit}") + (f" label_seed={lseed}" if lseed else "")
            files = {"RUN_CONFIG": cfg + "\n", "RISK_TUNER": "off\n",
                     "COMMIT": f"{FIXED_UTC} job={job} commit={commit} risk_tuner=off\n",
                     f"ENV_{job}.txt": (f"job={job} host={host} commit={commit}\nGPU 0: NVIDIA A40 (UUID: "
                                        f"GPU-fixture-{job})\nmodel_snapshot=fixture\nnumpy=={np.__version__}\n"
                                        f"pandas=={pd.__version__}\nvllm==0.0.0+fixture\n"),
                     "price_cache.sha256": sha256}
            if dirty:
                files[f"git_diff_{job}.patch"] = _PATCH
            for name, text in files.items():
                with open(os.path.join(run_dir, name), "w") as f:
                    f.write(text)

            with _env(SLURM_JOB_ID=job):
                for uni, tickers in order.items():
                    for sysdir in ace_sys:
                        anon = [f"ASSET_{market_mod.anon_label(i)}" for i in range(len(tickers))]
                        stub = gu.HashChat(anon, debater_override=_critic, solver_override=solver_weights(anon))
                        cell_dir = os.path.join(run_dir, uni, sysdir)
                        _run_ace_cell(cell_dir, sysdir, tickers, start, end, stub)
                        if sysdir in meta["legacy_schema"]:
                            to_legacy_schema(cell_dir)
                    if react_sys:
                        u = C.make_universe(tickers, {t: frames[t] for t in tickers})
                        dates = C.decision_dates(u, start, end)
                        for sysdir in react_sys:
                            fb = _fallback_months(dates, run, uni, sysdir, seed,
                                                  all_ew=(run == "run1" and uni == first_uni))
                            meta["fallback_dates"][f"{run}/{uni}/{sysdir}"] = fb
                            _run_react_cell(os.path.join(run_dir, uni, sysdir), sysdir, tickers, start, end, fb,
                                            salt=f"{seed}:{run}:{uni}:{sysdir}", commit=commit)
    meta["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(root, "FIXTURE.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build a fixture campaign in the cluster layout.")
    parser.add_argument("out_dir")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--runs", nargs="+", default=["run1", "run2", "run3"])
    parser.add_argument("--systems", nargs="+", default=list(DEFAULT_SYSTEMS), choices=sorted(C.SYSDIRS))
    parser.add_argument("--legacy_schema", action="store_true",
                        help="rewrite the 2024 campaign ace cells to the 2024 log schema, as the real "
                             "campaign_2024 logs are (default: the current full schema everywhere)")
    args = parser.parse_args(argv)
    meta = build_fixture(args.out_dir, runs=tuple(args.runs), systems=tuple(args.systems), seed=args.seed,
                         legacy_schema=args.legacy_schema)
    n_cells = len(C.list_cells(meta["root"]))
    print(f"fixture campaign: {meta['root']}  ({n_cells} cells, {len(meta['runs'])} runs, "
          f"{meta['seconds']}s)")


if __name__ == "__main__":
    main()
