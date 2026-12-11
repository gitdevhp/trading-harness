"""Rebuild a campaign run's ASSET_ORDER from its own cells, for runs that have none.

Run 1 of campaign_2024 was made before run_run1_refresh.sh wrote ASSET_ORDER,
so its ticker order is recorded only inside the cells. Every ace manifest
lists the tickers in label order (manifest["tickers"], with anon_map giving
ASSET_A, ASSET_B, ... by position), and every ReAct results_raw summary lists
its universe in the order the script labelled it. This prints the lines
run_run1_refresh.sh would have written ("universe: T1 T2 ..."), one per
universe directory, in its universe order, after checking that every cell of
a universe that records an order agrees with every other.

    python -m research.stage1.asset_order CAMPAIGN_DIR RUN

Exit status: 0 with the lines on stdout; 1 when a universe has no cell that
records its order, or the run has no universe; 2 when cells of a universe
disagree. Reasons go to stderr. run_stage1.sh then compares the lines with
what ace_harness.universes prints for the run's label seed, exactly as it
does with an ASSET_ORDER file.
"""
import argparse
import json
import os
import sys

from ace_harness.market import anon_label
from research.common import campaign as C


def _manifest_order(path):
    """Tickers in label order from an ace manifest, or None. Raises if the
    manifest's anon_map contradicts its own ticker list."""
    with open(path) as f:
        man = json.load(f)
    tickers = [str(t).upper() for t in (man.get("tickers") or [])]
    amap = {str(k).upper(): v for k, v in (man.get("anon_map") or {}).items()}
    if not tickers and amap:  # an older manifest without "tickers": the labels give the order
        pos = {f"ASSET_{anon_label(i)}": i for i in range(len(amap))}
        if set(amap.values()) != set(pos):
            raise ValueError(f"{path}: anon_map labels are not ASSET_A.. in sequence")
        tickers = sorted(amap, key=lambda t: pos[amap[t]])
    if not tickers:
        return None
    if amap:
        want = {t: f"ASSET_{anon_label(i)}" for i, t in enumerate(tickers)}
        if amap != want:
            raise ValueError(f"{path}: anon_map does not label 'tickers' by position")
    return tickers


def _manifests(cell_dir):
    return sorted(os.path.join(cell_dir, n) for n in os.listdir(cell_dir) if n.endswith("_manifest.json"))


def orders_for_run(campaign_dir, run):
    """{universe: (tickers, [sources])} for every universe directory of the run."""
    out = {}
    for cell in C.list_cells(campaign_dir, runs=[run]):
        seen = []
        if cell.kind == "ace":
            for p in _manifests(cell.path):
                t = _manifest_order(p)
                if t:
                    seen.append((t, os.path.relpath(p, campaign_dir)))
        else:
            try:
                summary = (cell.load() or {}).get("summary") or {}
            except Exception:  # an unfinished ReAct cell records nothing usable
                summary = {}
            uni = [str(t).upper() for t in (summary.get("universe") or [])]
            if uni:
                seen.append((uni, os.path.relpath(cell.path, campaign_dir)))
        for tickers, src in seen:
            if cell.universe not in out:
                out[cell.universe] = (tickers, [src])
                continue
            ref, srcs = out[cell.universe]
            if tickers != ref:
                raise ValueError(f"{run}/{cell.universe}: {src} lists {' '.join(tickers)}, but {srcs[0]} lists "
                                 f"{' '.join(ref)}")
            srcs.append(src)
    return out


def rebuild_text(campaign_dir, run):
    """The ASSET_ORDER text (no trailing newline) for every universe directory of the run."""
    run_dir = os.path.join(campaign_dir, run)
    if not os.path.isdir(run_dir):
        raise FileNotFoundError(f"{run_dir} does not exist")
    unis = [u for u in os.listdir(run_dir) if os.path.isdir(os.path.join(run_dir, u))
            and any(s in C.SYSDIRS for s in os.listdir(os.path.join(run_dir, u)))]
    if not unis:
        raise LookupError(f"{run_dir} has no universe directory with campaign cells")
    unis.sort(key=lambda u: (C.UNIVERSE_ORDER.index(u) if u in C.UNIVERSE_ORDER else len(C.UNIVERSE_ORDER), u))
    orders = orders_for_run(campaign_dir, run)
    missing = [u for u in unis if u not in orders]
    if missing:
        raise LookupError(f"{run}: no cell of {', '.join(missing)} records its ticker order")
    return "\n".join(f"{u}: {' '.join(orders[u][0])}" for u in unis)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("campaign")
    ap.add_argument("run")
    args = ap.parse_args(argv)
    try:
        text = rebuild_text(args.campaign, args.run)
    except ValueError as exc:
        print(f"asset_order: {exc}", file=sys.stderr)
        return 2
    except (LookupError, FileNotFoundError) as exc:
        print(f"asset_order: {exc}", file=sys.stderr)
        return 1
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
