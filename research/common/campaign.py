"""Campaign discovery, cell loaders, price snapshots, the engine calendar and
NAV accounting for the 2024 campaign layout (see README.md in this folder).

Units, everywhere in this module:
  * allocations / weights dicts are in PERCENT (0..100) keyed by anonymous
    label (ASSET_A, ...) plus "CASH", exactly as decisions.jsonl stores them;
    ReAct results_raw.json stores them keyed by REAL ticker (convert with
    to_anon / to_tickers);
  * returns are DECIMALS (0.05 = +5%);
  * turnover is a FRACTION of portfolio value (sum over assets of
    |target - current| weight, cash excluded), as engine_monthly computes it.

Nothing here downloads data: prices come only from the campaign's
price_cache/*.pkl snapshot (or from a cell's own results files).
"""
import bisect
import collections
import glob
import inspect
import json
import os
import re

import pandas as pd

from ace_harness.engine_monthly import FEE_RATE
from ace_harness.market import MarketUniverse

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ---------------------------------------------------------------------------
# Systems, twins and pairs
# ---------------------------------------------------------------------------

SysDir = collections.namedtuple("SysDir", "label kind system")
"""label: paper label; kind: "ace" | "react"; system: run_monthly --systems
value (ace) or the ReAct script file name (react)."""

SYSDIRS = {
    "qwen": SysDir("QWEN", "react", "qwen_port.py"),
    "react": SysDir("REACT", "react", "noharness.py"),
    "harness": SysDir("HARNESS", "react", "yesharnessgpt.py"),
    "memory": SysDir("HARNESS+MEMORY", "ace", "memory_only"),
    "debater": SysDir("HARNESS+DEBATER", "ace", "intra"),
    "dual": SysDir("DUAL", "ace", "dual"),
    "adap": SysDir("ADAP", "ace", "adap_v2"),
    "remo": SysDir("REMO", "ace", "remo"),
    "autogov": SysDir("AUTOGOV", "ace", "autogov"),
    "debater_stop": SysDir("DEBATER+STOP", "ace", "debater_stop"),
    # Stage 1
    "base": SysDir("BASE", "ace", "baseline"),
    "memlog": SysDir("HARNESS+MEMORY (logged rerun)", "ace", "memory_only"),
    # calibrated rubric critic, opt-in (research/docs/autogov_cal_prereg.md)
    "remo_cal": SysDir("REMO-CAL", "ace", "remo_cal"),
    "autogov_cal": SysDir("AUTOGOV-CAL", "ace", "autogov_cal"),
}
CAMPAIGN_SYSDIRS = ("qwen", "react", "harness", "memory", "debater", "dual", "adap", "remo", "autogov",
                    "debater_stop")
STAGE1_SYSDIRS = ("base", "memlog")
ACE_SYSDIRS = tuple(s for s, v in SYSDIRS.items() if v.kind == "ace")
REACT_SYSDIRS = tuple(s for s, v in SYSDIRS.items() if v.kind == "react")
# make_table / audit_run order; used only to sort, never to define what exists
UNIVERSE_ORDER = ("tech18", "mag7", "balanced15", "sp30", "diversified40", "volatile25")

# memoryless counterpart(s) of each memory system, in order of preference
TWINS = {
    "memory": ("base", "harness"),
    "dual": ("debater",),
    "remo": ("debater",),
    "autogov": ("debater",),
    "adap": ("debater_stop",),
}

Pair = collections.namedtuple("Pair", "name a b kind")
"""An a-minus-b comparison. kind: "twin" (memory system vs its memoryless
twin), "placebo" (identical decision logic), "determinism" (systems that sent
identical requests in 2024), "rerun" (same system run twice)."""

PAIRS = tuple(
    [Pair(f"{a}-{b}", a, b, "twin") for a, twins in TWINS.items() for b in twins]
    + [Pair("debater-debater_stop", "debater", "debater_stop", "placebo"),
       Pair("remo-autogov", "remo", "autogov", "determinism"),
       Pair("memlog-memory", "memlog", "memory", "rerun")]
)

# price_cache source name and whether the script downloads a 365-day lookback
# (ace_harness/market.py prefetch, ReAct/*.py prefetch_data)
REACT_SOURCES = {"qwen_port.py": "qwen_port", "noharness.py": "noharness", "yesharnessgpt.py": "yesharnessgpt"}
_LOOKBACK = {"ace": True, "yesharnessgpt": True, "noharness": False, "qwen_port": False}

ACE_TAG_SUFFIX = "_convictionriskharness"  # run_monthly tag with --risk_harness_type conviction, no RiskTuner


def price_source(sysdir: str) -> str:
    """price_cache source name a cell's prices were read under."""
    spec = SYSDIRS[sysdir]
    return "ace" if spec.kind == "ace" else REACT_SOURCES[spec.system]


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

_RUN_RE = re.compile(r"^run(\d+)$")


def list_runs(campaign_dir):
    """Run directory names (run1, run2, ...) in numeric order."""
    names = [n for n in os.listdir(campaign_dir)
             if _RUN_RE.match(n) and os.path.isdir(os.path.join(campaign_dir, n))]
    return sorted(names, key=lambda n: int(_RUN_RE.match(n).group(1)))


def read_asset_order(run_dir):
    """{universe: [tickers in the run's order]} from run_dir/ASSET_ORDER
    (lines "universe: T1 T2 ...")."""
    out = {}
    with open(os.path.join(run_dir, "ASSET_ORDER")) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            name, _, rest = line.partition(":")
            out[name.strip()] = rest.split()
    return out


def _kv(text):
    return dict(tok.split("=", 1) for tok in text.split() if "=" in tok)


def read_run_config(run_dir):
    """RUN_CONFIG as a dict (start, end, model, max_tokens, capital,
    rebalance_days, commit, label_seed). label_seed defaults to "0", as the
    driver omits it for seed 0."""
    with open(os.path.join(run_dir, "RUN_CONFIG")) as f:
        cfg = _kv(f.read())
    cfg.setdefault("label_seed", "0")
    return cfg


def read_run(run_dir):
    """Everything a run directory says about itself:
    name, path, asset_order, run_config, label_seed (int), commits (one dict per
    COMMIT line: utc, job, commit, risk_tuner), env {job: ENV_<job>.txt text},
    patches {job: path of git_diff_<job>.patch}, price_sha256 {file: digest},
    risk_tuner (RISK_TUNER file content or None). Missing files give empty values."""
    def read(name):
        path = os.path.join(run_dir, name)
        if not os.path.exists(path):
            return None
        with open(path) as f:
            return f.read()

    commits = []
    for line in (read("COMMIT") or "").splitlines():
        if line.strip():
            utc, _, rest = line.strip().partition(" ")
            commits.append({"utc": utc, **_kv(rest)})
    env = {}
    for path in sorted(glob.glob(os.path.join(run_dir, "ENV_*.txt"))):
        with open(path) as f:
            env[os.path.basename(path)[4:-4]] = f.read()
    patches = {os.path.basename(p)[len("git_diff_"):-len(".patch")]: p
               for p in sorted(glob.glob(os.path.join(run_dir, "git_diff_*.patch")))}
    sha = {}
    for line in (read("price_cache.sha256") or "").splitlines():
        parts = line.split()
        if len(parts) == 2:
            sha[parts[1]] = parts[0]
    has_cfg = os.path.exists(os.path.join(run_dir, "RUN_CONFIG"))
    cfg = read_run_config(run_dir) if has_cfg else {}
    rt = read("RISK_TUNER")
    return {
        "name": os.path.basename(os.path.normpath(run_dir)),
        "path": os.path.abspath(run_dir),
        "asset_order": read_asset_order(run_dir) if os.path.exists(os.path.join(run_dir, "ASSET_ORDER")) else {},
        "run_config": cfg,
        "label_seed": int(cfg.get("label_seed", 0)) if cfg else None,
        "commits": commits,
        "env": env,
        "patches": patches,
        "price_sha256": sha,
        "risk_tuner": rt.strip() if rt is not None else None,
    }


def patch_files(patch_path):
    """{file path: [changed lines, each starting with '+' or '-']} of a git diff."""
    out, current = {}, None
    with open(patch_path) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("diff --git "):
                current = line.split(" b/", 1)[-1]
                out[current] = []
            elif current and line.startswith(("+", "-")) and not line.startswith(("+++", "---")):
                out[current].append(line)
    return out


# ---------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------

class Cell:
    """One run/universe/sysdir directory.

    Attributes: campaign_dir, run, universe, sysdir, path, kind ("ace"|"react"),
    label (paper label), system (run_monthly system or ReAct script),
    price_source, tickers (from the run's ASSET_ORDER; None if absent),
    files {name: path or None}. ace file names: results, decisions, manifest,
    tokens, playbook, evidence, requests, riskparams. react: results_raw,
    provenance. stem: the ace output stem (path without _results.json).

    Choosing the ace output stem: tag= names one full stem (for example
    "monthly_memory_only_convictionriskharness_lag1"; meant for a single
    sysdir, raises FileNotFoundError when that results file is absent).
    tag_suffix= appends to each cell's default stem
    f"monthly_{system}_convictionriskharness{tag_suffix}" (for example "_lag1"
    across every ace sysdir; an absent file leaves the cell incomplete). With
    neither, a single results file is used, else the default stem. A cell
    with no results file yet (running or crashed) still gets its stem from
    its *_manifest.json, so the manifest and partial decisions.jsonl stay
    readable; such a cell is not complete."""

    def __init__(self, campaign_dir, run, universe, sysdir, tickers=None, tag=None, tag_suffix=None):
        if sysdir not in SYSDIRS:
            raise ValueError(f"unknown sysdir {sysdir!r}; known: {sorted(SYSDIRS)}")
        if tag is not None and tag_suffix is not None:
            raise ValueError("pass tag= or tag_suffix=, not both")
        spec = SYSDIRS[sysdir]
        self.campaign_dir = os.path.abspath(campaign_dir)
        self.run, self.universe, self.sysdir = run, universe, sysdir
        self.path = os.path.join(self.campaign_dir, run, universe, sysdir)
        self.kind, self.label, self.system = spec.kind, spec.label, spec.system
        self.price_source = price_source(sysdir)
        self.tickers = list(tickers) if tickers is not None else None
        self.stem = None
        self.files = self._find_files(tag, tag_suffix)

    def default_stem(self, tag_suffix=""):
        """Path of the campaign's ace output stem for this cell (+ tag_suffix)."""
        return os.path.join(self.path, f"monthly_{self.system}{ACE_TAG_SUFFIX}{tag_suffix or ''}")

    def _find_files(self, tag, tag_suffix=None):
        if self.kind == "react":
            cands = sorted(glob.glob(os.path.join(self.path, "*_results_raw.json")))
            preferred = os.path.join(self.path, f"{self.sysdir}_results_raw.json")
            raw = preferred if preferred in cands else (cands[0] if len(cands) == 1 else None)
            if raw is None and len(cands) > 1:
                raise ValueError(f"{self.path}: {len(cands)} results_raw files, expected one: {cands}")
            prov = os.path.join(self.path, "PROVENANCE")
            return {"results_raw": raw, "provenance": prov if os.path.exists(prov) else None}

        def stems(suffix):
            return sorted(p[:-len(suffix)] for p in glob.glob(os.path.join(self.path, "*" + suffix))
                          if ".stale." not in p)

        cands = stems("_results.json")
        default = self.default_stem()
        if tag is not None:
            chosen = os.path.join(self.path, tag)
            if chosen not in cands:
                raise FileNotFoundError(f"{chosen}_results.json not found; results files here: "
                                        f"{[c + '_results.json' for c in cands]}")
        elif tag_suffix is not None:
            chosen = self.default_stem(tag_suffix)
        elif len(cands) == 1:
            chosen = cands[0]
        elif default in cands:
            chosen = default
        elif not cands:
            # running or crashed: no results yet, but the manifest names the stem
            mans = stems("_manifest.json")
            chosen = mans[0] if len(mans) == 1 else (default if default in mans else None)
        else:
            raise ValueError(f"{self.path}: {len(cands)} results files, pass tag= or tag_suffix= to choose: "
                             f"{[c + '_results.json' for c in cands]}")
        out = dict.fromkeys(("results", "decisions", "manifest", "tokens", "playbook", "evidence", "requests",
                             "riskparams"))
        if chosen is None:
            return out
        self.stem = chosen
        suffixes = {"results": "_results.json", "decisions": "_decisions.jsonl", "manifest": "_manifest.json",
                    "tokens": "_tokens.json", "playbook": "_playbook.txt", "evidence": "_evidence.json",
                    "requests": "_requests.jsonl", "riskparams": "_riskparams.json"}
        for key, suf in suffixes.items():
            p = self.stem + suf
            out[key] = p if os.path.exists(p) else None
        return out

    @property
    def key(self):
        return (self.run, self.universe, self.sysdir)

    def missing(self):
        """Why the cell is not complete ([] when it is). The campaign driver's
        cell_done rule: ReAct cells need results_raw.json and PROVENANCE; ace
        cells need results.json and a manifest with status "complete"."""
        if self.kind == "react":
            return [f"no {k}" for k in ("results_raw", "provenance") if self.files[k] is None]
        out = [f"no {k}" for k in ("results", "manifest") if self.files[k] is None]
        if self.files["manifest"]:
            with open(self.files["manifest"]) as f:
                status = json.load(f).get("status")
            if status != "complete":
                out.append(f"manifest status {status!r}")
        return out

    @property
    def complete(self):
        """True when missing() is empty: ReAct results_raw.json and PROVENANCE;
        ace results.json and a manifest with status complete (both exactly as
        the driver's cell_done decides whether to rerun a cell)."""
        return not self.missing()

    def require_complete(self):
        """Raise ValueError naming the cell and what is missing unless complete."""
        why = self.missing()
        if why:
            raise ValueError(f"{self.run}/{self.universe}/{self.sysdir}: incomplete cell ({'; '.join(why)}) "
                             f"at {self.path}")

    def anon_map(self, loaded=None):
        """{ticker: ASSET_X} by position in self.tickers, the run's ASSET_ORDER
        (the label scheme of every script). Without ASSET_ORDER tickers it
        falls back to the cell's own record: the ace manifest's anon_map or the
        ReAct summary's universe. It never reconciles the two; use
        universe_for_cell / check_anon_map / check_react_universe for that."""
        if self.tickers is not None:
            return dict(MarketUniverse(self.tickers).anon_map)
        loaded = loaded or self.load()
        if self.kind == "ace":
            amap = (loaded.get("manifest") or {}).get("anon_map")
            if amap:
                return {str(k).upper(): v for k, v in amap.items()}
        else:
            uni = (loaded.get("summary") or {}).get("universe")
            if uni:
                return dict(MarketUniverse(uni).anon_map)
        raise ValueError(f"{self.path}: no ASSET_ORDER tickers and no ticker list in the cell's own files")

    def load(self):
        return load_ace_cell(self) if self.kind == "ace" else load_react_cell(self)

    def __repr__(self):
        return f"Cell({self.run}/{self.universe}/{self.sysdir}, {self.kind})"


def list_cells(campaign_dir, runs=None, universes=None, sysdirs=None, tag=None, tag_suffix=None):
    """Every existing campaign_dir/<run>/<universe>/<sysdir> with a known sysdir,
    as Cell objects sorted by run, universe order, sysdir order. Universes are
    the directories present in each run; tickers come from that run's
    ASSET_ORDER. Unknown sysdir directories are ignored.
    tag: one full ace output stem, for a single sysdir (see Cell).
    tag_suffix: e.g. "_lag1", resolved per cell to its own default stem plus
    the suffix, so tagged variants of every ace sysdir can be listed at once
    (ReAct cells ignore it)."""
    cells = []
    sys_order = list(SYSDIRS)
    for run in list_runs(campaign_dir):
        if runs is not None and run not in runs:
            continue
        run_dir = os.path.join(campaign_dir, run)
        order = read_asset_order(run_dir) if os.path.exists(os.path.join(run_dir, "ASSET_ORDER")) else {}
        unis = [u for u in os.listdir(run_dir) if os.path.isdir(os.path.join(run_dir, u))]
        unis.sort(key=lambda u: (UNIVERSE_ORDER.index(u) if u in UNIVERSE_ORDER else len(UNIVERSE_ORDER), u))
        for uni in unis:
            if universes is not None and uni not in universes:
                continue
            subs = [s for s in os.listdir(os.path.join(run_dir, uni))
                    if s in SYSDIRS and os.path.isdir(os.path.join(run_dir, uni, s))]
            for sysdir in sorted(subs, key=sys_order.index):
                if sysdirs is not None and sysdir not in sysdirs:
                    continue
                cells.append(Cell(campaign_dir, run, uni, sysdir, tickers=order.get(uni), tag=tag,
                                  tag_suffix=tag_suffix))
    return cells


def find_cell(cells, run, universe, sysdir):
    for c in cells:
        if c.key == (run, universe, sysdir):
            return c
    return None


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def _read_json(path):
    if not path:
        return None
    with open(path) as f:
        return json.load(f)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_ace_cell(cell):
    """{"cell", "results" (daily list), "decisions" (list of records),
    "manifest", "tokens", "playbook" (text), "evidence"}; a missing piece is None."""
    f = cell.files
    playbook = None
    if f.get("playbook"):
        with open(f["playbook"]) as fh:
            playbook = fh.read()
    return {
        "cell": cell,
        "results": _read_json(f.get("results")),
        "decisions": read_jsonl(f["decisions"]) if f.get("decisions") else None,
        "manifest": _read_json(f.get("manifest")),
        "tokens": _read_json(f.get("tokens")),
        "playbook": playbook,
        "evidence": _read_json(f.get("evidence")),
    }


def read_provenance(path):
    """PROVENANCE line "commit=... script=... model=... date=..." as a dict."""
    with open(path) as f:
        return _kv(f.read())


def load_react_cell(cell):
    """Parsed <sysdir>_results_raw.json: {"cell", "summary", "rebalances",
    "daily_nav", "provenance"} (rebalances' target_allocations and daily_nav's
    harnessed_allocations are keyed by REAL ticker + CASH, percent)."""
    path = cell.files.get("results_raw")
    data = _read_json(path) if path else None
    prov = read_provenance(cell.files["provenance"]) if cell.files.get("provenance") else None
    if data is None:
        return {"cell": cell, "summary": None, "rebalances": None, "daily_nav": None, "provenance": prov}
    return {"cell": cell, "summary": data.get("summary"), "rebalances": data.get("rebalances"),
            "daily_nav": data.get("daily_nav"), "provenance": prov}


def cell_window(cell, loaded=None):
    """(start, end) the cell was run for: ace manifest args or ReAct summary."""
    loaded = loaded or cell.load()
    if cell.kind == "ace":
        args = (loaded.get("manifest") or {}).get("args") or {}
        return args.get("start", "2024-01-01"), args.get("end", "2024-12-31")
    summary = loaded.get("summary") or {}
    return summary.get("start_date", "2024-01-01"), summary.get("end_date", "2024-12-31")


# ---------------------------------------------------------------------------
# Prices
# ---------------------------------------------------------------------------

def price_window(source, start, end):
    """(download start, download end) a script requests for a start..end
    backtest: ace and yesharnessgpt download start - 365 days, noharness and
    qwen_port download from start; every script ends at end + 1 day."""
    if source not in _LOOKBACK:
        raise ValueError(f"unknown price source {source!r}; known: {sorted(_LOOKBACK)}")
    first = pd.to_datetime(start)
    if _LOOKBACK[source]:
        first = first - pd.Timedelta(days=365)
    last = pd.to_datetime(end) + pd.Timedelta(days=1)
    return first.strftime("%Y-%m-%d"), last.strftime("%Y-%m-%d")


def price_cache_path(cache_dir, source, ticker, start="2024-01-01", end="2024-12-31"):
    """Path of the pickled frame ace_harness/price_cache.py stores for this
    source/ticker and backtest window (start/end are the BACKTEST dates)."""
    lo, hi = price_window(source, start, end)
    return os.path.join(cache_dir, f"{source}__{str(ticker).upper()}__{lo}__{hi}.pkl")


def load_frames(cache_dir, tickers, source="ace", start="2024-01-01", end="2024-12-31"):
    """{TICKER: DataFrame} from the snapshot. Never downloads; raises
    FileNotFoundError listing every missing file."""
    paths = {str(t).upper(): price_cache_path(cache_dir, source, t, start, end) for t in tickers}
    missing = [p for p in paths.values() if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} price file(s) missing from {cache_dir}:\n"
                                + "\n".join(f"  {p}" for p in missing))
    return {t: pd.read_pickle(p) for t, p in paths.items()}


def _supports_info_lag():
    try:
        return "info_lag" in inspect.signature(MarketUniverse.__init__).parameters
    except (TypeError, ValueError):
        return False


def tz_naive(frame):
    """frame with a tz-naive DatetimeIndex (local wall times kept, as
    ace_harness.market._clean_download does); the same object when already
    naive. The qwen_port and noharness cleaners keep the time zone that
    yfinance's Ticker.history fallback returns."""
    if getattr(frame.index, "tz", None) is None:
        return frame
    out = frame.copy()
    out.index = out.index.tz_localize(None)
    return out


def make_universe(tickers_in_order, frames, info_lag=0):
    """MarketUniverse over these tickers (labels by position, as every script
    assigns them) with data_cache filled from frames {ticker: DataFrame}
    (a tz-aware index is made tz-naive, see tz_naive). info_lag is passed to
    MarketUniverse when it accepts it, otherwise set as an attribute."""
    info_lag = int(info_lag or 0)
    if _supports_info_lag():
        u = MarketUniverse(list(tickers_in_order), info_lag=info_lag)
    else:
        u = MarketUniverse(list(tickers_in_order))
        if info_lag:
            u.info_lag = info_lag
    upper = {str(k).upper(): v for k, v in frames.items()}
    missing = [t for t in u.raw_universe if t not in upper]
    if missing:
        raise KeyError(f"no frame for {missing}")
    for t in u.raw_universe:
        u.data_cache[u.anon_map[t]] = tz_naive(upper[t])
    return u


def check_anon_map(universe, manifest):
    """Raise ValueError unless the universe's tickers and labels are exactly
    those of the cell's manifest (tickers in order and anon_map)."""
    problems = []
    m_tickers = [str(t).upper() for t in manifest.get("tickers") or []]
    if m_tickers and m_tickers != list(universe.raw_universe):
        problems.append(f"ticker order {list(universe.raw_universe)} != manifest {m_tickers}")
    m_map = {str(k).upper(): v for k, v in (manifest.get("anon_map") or {}).items()}
    if not m_map:
        problems.append("manifest has no anon_map")
    diff = {t: (universe.anon_map.get(t), m_map.get(t)) for t in set(m_map) | set(universe.anon_map)
            if universe.anon_map.get(t) != m_map.get(t)}
    if diff:
        problems.append("labels differ (ticker: universe, manifest): "
                        + ", ".join(f"{t}: {a}, {b}" for t, (a, b) in sorted(diff.items())))
    if problems:
        raise ValueError("anon map mismatch: " + "; ".join(problems))
    return True


def check_react_universe(cell, summary):
    """ReAct counterpart of check_anon_map: raise ValueError unless the
    ticker order the script recorded (results_raw summary["universe"], the
    order it labelled the assets in) equals the run's ASSET_ORDER line. Passes
    when either side is absent."""
    su = [str(t).upper() for t in ((summary or {}).get("universe") or [])]
    mine = [str(t).upper() for t in (cell.tickers or [])]
    if su and mine and su != mine:
        raise ValueError(f"anon map mismatch: {cell.run}/{cell.universe}/{cell.sysdir} results_raw universe {su} "
                         f"!= ASSET_ORDER {mine}")
    return True


def _cell_tickers(cell, loaded):
    """The cell's ticker order: ASSET_ORDER, else its own record."""
    if cell.tickers:
        return list(cell.tickers)
    if cell.kind == "ace":
        return list((loaded.get("manifest") or {}).get("tickers") or [])
    return list((loaded.get("summary") or {}).get("universe") or [])


def universe_for_cell(cell, cache_dir=None, info_lag=None, loaded=None):
    """MarketUniverse for a cell from the campaign's price_cache, under the
    cell's own price source and window. ace cells are checked against their
    manifest (check_anon_map) and default to the manifest's info_lag; ReAct
    cells against their results_raw universe (check_react_universe)."""
    loaded = loaded or cell.load()
    cache_dir = cache_dir or os.path.join(cell.campaign_dir, "price_cache")
    start, end = cell_window(cell, loaded)
    tickers = _cell_tickers(cell, loaded)
    if not tickers:
        raise ValueError(f"{cell.path}: no tickers in ASSET_ORDER or in the cell's own files")
    if cell.kind == "ace":
        man = loaded.get("manifest") or {}
        if info_lag is None:
            info_lag = int(man.get("info_lag") or (man.get("args") or {}).get("info_lag") or 0)
    else:
        check_react_universe(cell, loaded.get("summary"))
    frames = load_frames(cache_dir, tickers, cell.price_source, start, end)
    u = make_universe(tickers, frames, info_lag=info_lag or 0)
    if cell.kind == "ace" and loaded.get("manifest"):
        check_anon_map(u, loaded["manifest"])
    return u


# ---------------------------------------------------------------------------
# Allocation helpers
# ---------------------------------------------------------------------------

def to_anon(alloc, anon_map):
    """Ticker-keyed allocation -> label-keyed (CASH and unknown keys kept)."""
    up = {str(k).upper(): v for k, v in anon_map.items()}
    return {up.get(str(k).upper(), k): v for k, v in alloc.items()}


def to_tickers(alloc, anon_map):
    rev = {v: k for k, v in anon_map.items()}
    return {rev.get(k, k): v for k, v in alloc.items()}


def equal_weight(assets):
    """{asset: 100/n, CASH: 0} (the Solver's equal_weight fallback before normalisation)."""
    n = len(assets)
    return {a: 100.0 / n for a in assets} | {"CASH": 0.0}


def react_normalize(raw, assets):
    """Exact copy of normalize_allocations() in ReAct/qwen_port.py, noharness.py
    and yesharnessgpt.py (identical in all three): clip at 0, keep only the
    universe and CASH, rescale to 100, round to 6 decimals; all-zero -> 100% CASH."""
    clean = {a: max(0.0, float(raw.get(a, 0.0))) for a in assets}
    clean["CASH"] = max(0.0, float(raw.get("CASH", 0.0)))
    total = sum(clean.values())
    if total <= 0:
        return {a: 0.0 for a in assets} | {"CASH": 100.0}
    return {k: round(v / total * 100.0, 6) for k, v in clean.items()}


def l1_pp(a, b, include_cash=True):
    """Sum of |a_k - b_k| in percentage points over the union of keys."""
    keys = set(a) | set(b)
    if not include_cash:
        keys.discard("CASH")
    return float(sum(abs(float(a.get(k, 0.0)) - float(b.get(k, 0.0))) for k in keys))


def is_equal_weight(alloc, assets, tol_pp=1e-4):
    """True when every asset holds 100/n percent and CASH is 0 (within tol_pp)."""
    n = len(assets)
    if any(abs(float(alloc.get(a, 0.0)) - 100.0 / n) > tol_pp for a in assets):
        return False
    return abs(float(alloc.get("CASH", 0.0))) <= tol_pp


# ---------------------------------------------------------------------------
# Calendar and returns
# ---------------------------------------------------------------------------

def decision_dates_from_days(days):
    """engine_monthly's rule: every trading day whose calendar month differs
    from the previous trading day's (the first day never rebalances)."""
    out = []
    for i, d in enumerate(days):
        if i > 0 and pd.to_datetime(d).month != pd.to_datetime(days[i - 1]).month:
            out.append(d)
    return out


def trading_days(universe, start="2024-01-01", end="2024-12-31"):
    return universe.common_trading_days(start, end)


def decision_dates(universe, start="2024-01-01", end="2024-12-31"):
    """Rebalance dates engine_monthly uses for this universe and window."""
    return decision_dates_from_days(universe.common_trading_days(start, end))


def next_date(dates, d):
    """First element of the sorted list dates strictly after d, or None."""
    i = bisect.bisect_right(list(dates), d)
    return dates[i] if i < len(dates) else None


def holding_periods(universe, start="2024-01-01", end="2024-12-31"):
    """[(d_k, d_k+1)] for every decision; the last decision holds to the last
    trading day of the window."""
    days = universe.common_trading_days(start, end)
    dec = decision_dates_from_days(days)
    return [(d, dec[i + 1] if i + 1 < len(dec) else days[-1]) for i, d in enumerate(dec)]


def period_returns(universe, d0, d1):
    """{asset: close(d1) / close(d0) - 1} (decimal)."""
    p0, p1 = universe.close_prices(d0), universe.close_prices(d1)
    return {a: p1[a] / p0[a] - 1.0 for a in universe.anon_universe}


def portfolio_return(weights_pct, rets):
    """sum_a w_a/100 * r_a over the assets in rets (cash earns 0), decimal."""
    return float(sum(float(weights_pct.get(a, 0.0)) / 100.0 * r for a, r in rets.items()))


def turnover(target_pct, pre_pct, assets=None):
    """engine_monthly turnover: sum over assets of |target - current| weight,
    as a fraction of value; CASH excluded. assets defaults to every non-CASH
    key of either dict."""
    if assets is None:
        assets = sorted((set(target_pct) | set(pre_pct)) - {"CASH"})
    return float(sum(abs(float(target_pct.get(a, 0.0)) / 100.0 - float(pre_pct.get(a, 0.0)) / 100.0)
                     for a in assets))


def net_return(target_pct, pre_pct, rets, fee=FEE_RATE, assets=None):
    """Value ratio minus 1 from the pre-trade value at d0 to the value at d1,
    with engine_monthly's accounting: the fee value * turnover * fee is taken
    first, the rest is invested per target (CASH share earns 0):
        (1 - fee * TO) * (sum_a w_a (1 + r_a) + w_cash) - 1.
    When the target sums to 100 this is (1 - fee*TO) * (1 + portfolio_return) - 1."""
    assets = list(rets) if assets is None else assets
    to = turnover(target_pct, pre_pct, assets)
    gross = sum(float(target_pct.get(a, 0.0)) / 100.0 * (1.0 + rets[a]) for a in assets)
    gross += float(target_pct.get("CASH", 0.0)) / 100.0
    return max(1.0 - fee * to, 0.0) * gross - 1.0


# ---------------------------------------------------------------------------
# Price matrices and NAV simulation
# ---------------------------------------------------------------------------

def close_matrix(universe, start="2024-01-01", end="2024-12-31", days=None):
    """DataFrame of closes (index: date strings, columns: labels in universe
    order) over the common trading days of the window."""
    days = list(days) if days is not None else universe.common_trading_days(start, end)
    idx = pd.DatetimeIndex(pd.to_datetime(days))
    cols = {}
    for a in universe.anon_universe:
        s = tz_naive(universe.data_cache[a])["Close"]
        s = s[~s.index.duplicated(keep="last")]
        cols[a] = s.reindex(idx).to_numpy(dtype=float)
    df = pd.DataFrame(cols, index=days)
    if df.isna().any().any():
        bad = df.columns[df.isna().any()].tolist()
        raise ValueError(f"missing closes for {bad} on common trading days")
    return df


def close_matrix_from_daily(records, anon_map, assets=None):
    """Closes from a results list (ace results.json or ReAct daily_nav): each
    record has date and prices {ticker: price}. Columns: labels."""
    assets = assets or list(anon_map.values())
    rows, days = [], []
    for r in records:
        p = to_anon(r["prices"], anon_map)
        rows.append([float(p[a]) for a in assets])
        days.append(r["date"])
    return pd.DataFrame(rows, index=days, columns=assets)


def simulate_nav(closes, targets, initial_capital=1_000_000.0, fee=FEE_RATE, normalize=None, universe=None):
    """engine_monthly's accounting on a closes matrix (rows = trading days,
    columns = labels in universe order): equal weight at the first close,
    rebalance on each decision day (decision_dates_from_days) at that close,
    fee value * turnover * fee, CASH earns 0.

    targets: {date: target_pct} for every decision date, or a callable
    targets(date, state) -> target_pct where state has portfolio_value,
    allocations_pct (labels + CASH), cash, cash_pct.
    universe: optional MarketUniverse the closes come from. It decides what a
    callable sees, exactly as engine_monthly does:
      * universe None, or universe.info_lag == 0: state is valued at day t's
        close (the engine's state at lag 0);
      * universe.info_lag > 0: state is valued at the info date's closes
        (engine_monthly._info_portfolio_state: holdings x info-date close,
        cash unchanged), so the policy never sees the close it trades at.
    Execution, fees and NAV always use day t's close. Without universe a
    callable must not be used for a lagged (info_lag > 0) simulation: its state
    would contain day t's close, which is look-ahead.
    normalize: optional callable(target) -> target applied before execution
    (e.g. the ReAct scripts' react_normalize).

    Returns {"dates", "nav" (end of day, after any trade), "decisions": [{date,
    pre_value, pre_weights, target, turnover, fee, exec_value}]}; pre_value and
    pre_weights are always at day t's close (as decisions.jsonl records them)."""
    assets = list(closes.columns)
    days = list(closes.index)
    px = closes.to_numpy(dtype=float).tolist()
    n = len(assets)
    info_lag = int(getattr(universe, "info_lag", 0) or 0) if universe is not None else 0
    if universe is not None and list(universe.anon_universe) != assets:
        raise ValueError(f"closes columns {assets} != universe labels {list(universe.anon_universe)}")
    if info_lag and callable(targets):
        from ace_harness.engine_monthly import _info_portfolio_state
    first = px[0]
    cash = 0.0
    holdings = [(initial_capital / n) / first[i] for i in range(n)]
    dec_days = set(decision_dates_from_days(days))
    if not callable(targets):
        missing = sorted(dec_days - set(targets))
        if missing:
            raise ValueError(f"no target for decision dates {missing}")
    navs, decisions = [], []
    for idx, d in enumerate(days):
        p = px[idx]
        value = cash + sum(holdings[i] * p[i] for i in range(n))
        if d in dec_days:
            pre = {a: (holdings[i] * p[i] / value * 100.0 if value > 0 else 0.0) for i, a in enumerate(assets)}
            pre["CASH"] = cash / value * 100.0 if value > 0 else 0.0
            if callable(targets):
                if info_lag:
                    state = _info_portfolio_state(universe, d, dict(zip(assets, holdings)), cash)
                else:
                    state = {"cash": cash, "cash_pct": pre["CASH"], "portfolio_value": value,
                             "allocations_pct": dict(pre)}
                target = targets(d, state)
            else:
                target = targets[d]
            if normalize is not None:
                target = normalize(target)
            tw = {k: v / 100.0 for k, v in target.items()}
            cw = [(holdings[i] * p[i] / value if value > 0 else 0.0) for i in range(n)]
            to = sum(abs(tw.get(a, 0.0) - cw[i]) for i, a in enumerate(assets))
            fee_amt = value * to * fee
            exec_value = max(value - fee_amt, 0.0)
            cash = exec_value * tw.get("CASH", 0.0)
            holdings = [(exec_value * tw.get(a, 0.0) / p[i] if p[i] > 0 else 0.0) for i, a in enumerate(assets)]
            decisions.append({"date": d, "pre_value": value, "pre_weights": pre, "target": dict(target),
                              "turnover": to, "fee": fee_amt, "exec_value": exec_value})
        navs.append(cash + sum(holdings[i] * p[i] for i in range(n)))
    return {"dates": days, "nav": navs, "decisions": decisions}


def ace_targets(decisions):
    """{date: executed} from an ace cell's decisions.jsonl records."""
    return {r["date"]: r["executed"] for r in decisions}


def react_targets(rebalances, anon_map):
    """{date: target (labels + CASH, percent)} from a ReAct cell's rebalances."""
    return {r["date"]: to_anon(r["target_allocations"], anon_map) for r in rebalances}


def _rel(a, b):
    return abs(a - b) / max(abs(b), 1e-12)


def replay_nav(cell, prices="files", universe=None, tol=1e-6, check=False):
    """Re-run a cell's executed weights through simulate_nav and compare with
    what the cell recorded.

    prices: "files" uses the cell's own daily prices (ace results.json, which
    stores unrounded closes; ReAct daily_nav, rounded to 6 decimals);
    "cache" uses universe (or universe_for_cell(cell)) closes.
    ace: compares decisions.jsonl portfolio_value (pre-trade) at every decision
    date and results.json portfolio_value on every day. react: compares
    rebalances' portfolio_value_before and daily_nav portfolio_value.
    Returns {"cell", "ok", "n_days", "n_decisions", "dates_match",
    "max_rel_err_decisions", "max_rel_err_end", "max_rel_err_days", "sim"};
    check=True raises AssertionError when not ok. An incomplete cell (see
    Cell.missing) raises ValueError naming the cell; ReAct cells whose
    results_raw universe differs from ASSET_ORDER raise ValueError
    (check_react_universe)."""
    cell.require_complete()
    loaded = cell.load()
    if cell.kind == "ace":
        if not loaded["decisions"]:
            raise ValueError(f"{cell.run}/{cell.universe}/{cell.sysdir}: no decisions.jsonl records at {cell.path}")
        man = loaded["manifest"] or {}
        anon_map = {str(k).upper(): v for k, v in (man.get("anon_map") or cell.anon_map(loaded)).items()}
        assets = list(anon_map.values())
        daily = loaded["results"]
        targets = ace_targets(loaded["decisions"])
        recorded_dec = {r["date"]: r["portfolio_value"] for r in loaded["decisions"]}
        capital = float((man.get("args") or {}).get("initial_capital", 1_000_000.0))
        normalize = None
    else:
        check_react_universe(cell, loaded["summary"])
        if not loaded["rebalances"] or not loaded["daily_nav"]:
            raise ValueError(f"{cell.run}/{cell.universe}/{cell.sysdir}: results_raw.json has no rebalances or "
                             f"daily_nav at {cell.path}")
        anon_map = dict(MarketUniverse(_cell_tickers(cell, loaded)).anon_map)
        assets = list(anon_map.values())
        daily = loaded["daily_nav"]
        targets = react_targets(loaded["rebalances"], anon_map)
        recorded_dec = {r["date"]: r["portfolio_value_before"] for r in loaded["rebalances"]}
        capital = float((loaded["summary"] or {}).get("initial_nav", 1_000_000.0))
        normalize = lambda t: react_normalize(t, assets)  # noqa: E731  execute_rebalance normalises again
    if prices == "files":
        closes = close_matrix_from_daily(daily, anon_map, assets)
    elif prices == "cache":
        u = universe or universe_for_cell(cell, loaded=loaded)
        closes = close_matrix(u, days=[r["date"] for r in daily])
    else:
        raise ValueError("prices must be 'files' or 'cache'")
    sim = simulate_nav(closes, targets, capital, normalize=normalize)
    sim_dec = {d["date"]: d["pre_value"] for d in sim["decisions"]}
    dates_match = sorted(sim_dec) == sorted(recorded_dec)
    err_dec = max((_rel(sim_dec[d], recorded_dec[d]) for d in recorded_dec if d in sim_dec), default=0.0)
    rec_days = {r["date"]: float(r["portfolio_value"]) for r in daily}
    err_days = max(_rel(v, rec_days[d]) for d, v in zip(sim["dates"], sim["nav"]))
    err_end = _rel(sim["nav"][-1], float(daily[-1]["portfolio_value"]))
    ok = dates_match and max(err_dec, err_days, err_end) <= tol and len(sim["dates"]) == len(daily)
    report = {"cell": cell, "ok": ok, "n_days": len(sim["dates"]), "n_decisions": len(sim["decisions"]),
              "dates_match": dates_match, "max_rel_err_decisions": err_dec, "max_rel_err_end": err_end,
              "max_rel_err_days": err_days, "sim": sim}
    if check and not ok:
        raise AssertionError(f"replay failed for {cell}: " + json.dumps(
            {k: v for k, v in report.items() if k not in ("cell", "sim")}))
    return report
