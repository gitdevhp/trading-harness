"""Pick a free TCP port for this job's vLLM server (VLLM_PORT=auto). Standard library only.

    python -m ace_harness.vllm_port --job_id SLURM_JOB_ID [--skip PORT ...] [--base 8100] [--span 800]

Prints one port number. The scan starts at base + (the digits of job_id) % span
and moves forward, wrapping inside [base, base + span), to the first port that
is not in --skip and that this process can bind on 127.0.0.1. So the port is
the same for a given job id whenever it is free, and two jobs on one node get
different ports unless their ids are equal modulo span (the drivers then
re-resolve once with --skip). Exit 1 with the reason on stderr when no port in
`tries` candidates is free.

run_stage1.sh and run_run1_refresh.sh use it for VLLM_PORT=auto; the default
VLLM_PORT=8000 does not call it. The ReAct scripts always use port 8000.
"""
import argparse
import re
import socket
import sys

BASE = 8100
SPAN = 800
TRIES = 50
HOST = "127.0.0.1"


def job_number(job_id) -> int:
    """The digits of a job id as an int ("1234567" or "1234567_3" -> 12345673)."""
    digits = re.sub(r"\D", "", str(job_id))
    if not digits:
        raise ValueError(f"job id {job_id!r} has no digits")
    return int(digits)


def port_free(port, host=HOST) -> bool:
    """True when a TCP socket can bind (host, port) right now (no SO_REUSEADDR)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, int(port)))
        except OSError:
            return False
    return True


def first_port(job_id, base=BASE, span=SPAN) -> int:
    """Where the scan starts for this job id."""
    return base + job_number(job_id) % span


def auto_port(job_id, base=BASE, span=SPAN, tries=TRIES, host=HOST, skip=()) -> int:
    """First free port from first_port(job_id), scanning forward and wrapping inside
    [base, base + span). Ports in skip are passed over (they use up a try). Raises
    RuntimeError when none of the `tries` candidates is free."""
    base, span, tries = int(base), int(span), int(tries)
    if base < 1024 or span < 1 or base + span > 65536:
        raise ValueError(f"the range [{base}, {base + span}) must lie inside [1024, 65536)")
    if tries < 1:
        raise ValueError("tries must be >= 1")
    skip = {int(p) for p in skip}
    start = first_port(job_id, base, span)
    for k in range(min(tries, span)):
        port = base + (start - base + k) % span
        if port in skip:
            continue
        if port_free(port, host):
            return port
    raise RuntimeError(f"no free port among {min(tries, span)} candidates from {start} in [{base}, {base + span}) "
                       f"on {host} (skipped: {sorted(skip) or 'none'})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ace_harness.vllm_port",
                                 description="Print a free port for this job's vLLM server (VLLM_PORT=auto).")
    ap.add_argument("--job_id", required=True, help="the SLURM job id")
    ap.add_argument("--skip", type=int, action="append", default=[], help="a port not to use (repeatable)")
    ap.add_argument("--base", type=int, default=BASE)
    ap.add_argument("--span", type=int, default=SPAN)
    ap.add_argument("--tries", type=int, default=TRIES)
    ap.add_argument("--host", default=HOST)
    args = ap.parse_args(argv)
    try:
        port = auto_port(args.job_id, base=args.base, span=args.span, tries=args.tries, host=args.host,
                         skip=args.skip)
    except (ValueError, RuntimeError) as exc:
        print(f"vllm_port: {exc}", file=sys.stderr)
        return 1
    print(port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
