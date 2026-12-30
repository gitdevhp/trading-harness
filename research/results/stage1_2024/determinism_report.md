# Determinism pilot (Stage 1, exploratory)

Calls are compared by position in the request logs. The verdict rule is in research/stage1/determinism_compare.py.

## A1 vs A2 (prefix caching on, same server, B1 in between)

- A: `/users/2/cai00317/trading-harness/stage1_2024/determinism/A1/monthly_intra_convictionriskharness_requests.jsonl` (60 calls)
- B: `/users/2/cai00317/trading-harness/stage1_2024/determinism/A2/monthly_intra_convictionriskharness_requests.jsonl` (60 calls)
- Verdict: NONDETERMINISTIC: the same request got a different reply at call 0 (solver, decision 2024-02-01), after 0 identical calls; the request histories then diverge from call 1 (solver, decision 2024-02-01)

| measure | value |
|---|---|
| calls compared | 60 |
| identical leading calls (request and reply) | 0 |
| same request, same reply | 4 |
| same request, different reply | 2 |
| different request | 54 |
| first call with the same request and a different reply | call 0 (solver, decision 2024-02-01); completion tokens A 31, B 31 |
| first call with a different request | call 1 (solver, decision 2024-02-01); completion tokens A 38, B 38 |
| decisions with identical executed weights | 0 of 5 (A) / 5 (B) |
| first decision with different executed weights | 2024-02-01 |
| final NAV A / B | 1,448,944.29 / 1,473,440.05 |
| daily NAV identical on every day | no |
| bit-identical (hashes, executed weights, daily NAV) | no |

## A3 vs A4 (prefix caching off, same server, B3 in between)

- A: `/users/2/cai00317/trading-harness/stage1_2024/determinism/A3/monthly_intra_convictionriskharness_requests.jsonl` (60 calls)
- B: `/users/2/cai00317/trading-harness/stage1_2024/determinism/A4/monthly_intra_convictionriskharness_requests.jsonl` (60 calls)
- Verdict: IDENTICAL: all 60 requests and replies match

| measure | value |
|---|---|
| calls compared | 60 |
| identical leading calls (request and reply) | 60 |
| same request, same reply | 60 |
| same request, different reply | 0 |
| different request | 0 |
| first call with the same request and a different reply | none |
| first call with a different request | none |
| decisions with identical executed weights | 5 of 5 (A) / 5 (B) |
| first decision with different executed weights | none |
| final NAV A / B | 1,484,754.18 / 1,484,754.18 |
| daily NAV identical on every day | yes |
| bit-identical (hashes, executed weights, daily NAV) | yes |

## A1 vs A3 (intra cell, prefix caching on vs off)

- A: `/users/2/cai00317/trading-harness/stage1_2024/determinism/A1/monthly_intra_convictionriskharness_requests.jsonl` (60 calls)
- B: `/users/2/cai00317/trading-harness/stage1_2024/determinism/A3/monthly_intra_convictionriskharness_requests.jsonl` (60 calls)
- Verdict: NONDETERMINISTIC: the same request got a different reply at call 6 (solver, decision 2024-02-01), after 6 identical calls; the request histories then diverge from call 9 (solver, decision 2024-02-01)

| measure | value |
|---|---|
| calls compared | 60 |
| identical leading calls (request and reply) | 6 |
| same request, same reply | 11 |
| same request, different reply | 2 |
| different request | 47 |
| first call with the same request and a different reply | call 6 (solver, decision 2024-02-01); completion tokens A 181, B 180 |
| first call with a different request | call 9 (solver, decision 2024-02-01); completion tokens A 74, B 80 |
| decisions with identical executed weights | 0 of 5 (A) / 5 (B) |
| first decision with different executed weights | 2024-02-01 |
| final NAV A / B | 1,448,944.29 / 1,484,754.18 |
| daily NAV identical on every day | no |
| bit-identical (hashes, executed weights, daily NAV) | no |

## B1 vs B3 (memory cell, prefix caching on vs off)

- A: `/users/2/cai00317/trading-harness/stage1_2024/determinism/B1/monthly_memory_only_convictionriskharness_requests.jsonl` (23 calls)
- B: `/users/2/cai00317/trading-harness/stage1_2024/determinism/B3/monthly_memory_only_convictionriskharness_requests.jsonl` (23 calls)
- Verdict: NONDETERMINISTIC: the same request got a different reply at call 8 (reflector, decision 2024-04-01), after 8 identical calls; the request histories then diverge from call 9 (consolidator, decision 2024-04-01)

| measure | value |
|---|---|
| calls compared | 23 |
| identical leading calls (request and reply) | 8 |
| same request, same reply | 8 |
| same request, different reply | 1 |
| different request | 14 |
| first call with the same request and a different reply | call 8 (reflector, decision 2024-04-01); completion tokens A 554, B 540 |
| first call with a different request | call 9 (consolidator, decision 2024-04-01); completion tokens A 222, B 145 |
| decisions with identical executed weights | 2 of 5 (A) / 5 (B) |
| first decision with different executed weights | 2024-04-01 |
| final NAV A / B | 1,494,306.86 / 1,478,300.78 |
| daily NAV identical on every day | no |
| bit-identical (hashes, executed weights, daily NAV) | no |

## Pilot summary (gate stage1_pilot)

The rule as registered in research/step0/gates.md (sha256 d103181cde7515f03368194ebbefeb1dd10558478e1e818a4ed9f355bef42d7b):

> Before any campaign that runs with --no-enable-prefix-caching, a 2-cell pilot (the same cell run twice on one server in one job with prefix caching off, same asset order, with --log_requests; run_stage1.sh JOB=determinism runs it as A3 vs A4, a HARNESS+DEBATER cell (--systems intra) with B3 in between) must be bit-identical: identical request and reply hashes for every call, identical executed weights in decisions.jsonl, and identical daily NAV in results.json.
> If the pilot is not bit-identical, do not start the campaign: take the 0.3 branch for identical-history divergence (a duplicate BASE cell in every study, its gap reported as the noise floor).
> Concurrent serving is used only if one cell run alone and the same cell run alongside 3 others are bit-identical by the same test.
> If prefix caching cannot be disabled, the HARNESS+MEMORY none and placebo shadows run in a separate open-loop job.

Only A3 vs A4 (the same HARNESS+DEBATER cell twice on one server with prefix caching off, B3 in between) enters the stage1_pilot rule. A1 vs A2, A1 vs A3 and B1 vs B3 are information only: no rule uses them. This pilot does not choose the caching setting: gate 0.3_determinism decides whether new runs use --no-enable-prefix-caching, and stage1_pilot is the precondition for any campaign that does. The concurrency part of stage1_pilot (one cell alone vs alongside 3 others) is not run by this job, so by that rule concurrent serving is not used.

stage1_pilot PASSES: A3 vs A4 (prefix caching off) is bit-identical, so a campaign may run with --no-enable-prefix-caching. Whether new runs use it is decided by gate 0.3_determinism.
- the gate's pair: prefix caching off, same history (A3 vs A4): IDENTICAL: all 60 requests and replies match (bit-identical: yes)
- information only: prefix caching on, same history (A1 vs A2): NONDETERMINISTIC: the same request got a different reply at call 0 (solver, decision 2024-02-01), after 0 identical calls; the request histories then diverge from call 1 (solver, decision 2024-02-01) (bit-identical: no)
- information only: on vs off, intra cell (A1 vs A3): NONDETERMINISTIC: the same request got a different reply at call 6 (solver, decision 2024-02-01), after 6 identical calls; the request histories then diverge from call 9 (solver, decision 2024-02-01) (bit-identical: no)
- information only: on vs off, memory cell (B1 vs B3): NONDETERMINISTIC: the same request got a different reply at call 8 (reflector, decision 2024-04-01), after 8 identical calls; the request histories then diverge from call 9 (consolidator, decision 2024-04-01) (bit-identical: no)
