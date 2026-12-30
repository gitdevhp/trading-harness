# Memory shadows: presence vs content (Stage 1, EXPLORATORY)

EXPLORATORY (Stage 1). No decision rule depends on these numbers.

Source: `/users/2/cai00317/trading-harness/stage1_2024/shadows`. Units: percentage points of one-month net return. presence = r(placebo) - r(none), content = r(real) - r(placebo), total = r(real) - r(none). Month-clustered wild bootstrap (Webb weights, B = 9999, seed 0).

Rows 594; decisions 198; with all three variants 198 (176 with memory bullets, of which 172 in the primary set; 22 first decisions). Runs: run1, run2, run3. Universes: balanced15, diversified40, mag7, sp30, tech18, volatile25.

Primary set: decisions with memory bullets whose placebo is the specified one: next universe in the rotation (donor_rank 1), same date, cut at a bullet boundary to at most the real length. Decisions with memory bullets outside it (construction deviations from the specified placebo; they enter only the 'every placebo' sensitivity row): later donor (donor_rank > 1) 3, over_length 1.

Serving (shadows manifest.json): prefix caching on (vLLM log enable_prefix_caching True).

## Pooled over runs and universes (primary set)

| set | effect | n | clusters | mean | sd | se | p (two-sided, WCR) | 95% CI | note |
|---|---|---|---|---|---|---|---|---|---|
| pooled | presence | 172 | 10 | -0.012 | 1.939 | 0.133 | 0.931 | [-0.311, 0.288] |  |
| pooled | content | 172 | 10 | -0.066 | 2.200 | 0.210 | 0.878 | [-0.455, 0.325] |  |
| pooled | total | 172 | 10 | -0.078 | 1.858 | 0.299 | 0.891 | [-0.669, 0.506] |  |

Mean one-month net return by variant, primary set (pp): none 2.573, real 2.495, placebo 2.561.

## Per universe (primary set)

| set | effect | n | clusters | mean | sd | se | p (two-sided, WCR) | 95% CI | note |
|---|---|---|---|---|---|---|---|---|---|
| balanced15 | presence | 28 | 10 | -0.203 | 2.080 | 0.288 | 0.515 | [-0.817, 0.420] |  |
| balanced15 | content | 28 | 10 | -0.373 | 2.186 | 0.548 | 0.769 | [-1.357, 0.600] |  |
| balanced15 | total | 28 | 10 | -0.576 | 2.644 | 0.737 | 0.725 | [-1.870, 0.708] |  |
| diversified40 | presence | 28 | 10 | 0.714 | 2.070 | 0.408 | 0.125 | [-0.204, 1.646] |  |
| diversified40 | content | 28 | 10 | -0.714 | 2.331 | 0.268 | 0.030 | [-1.273, -0.142] |  |
| diversified40 | total | 28 | 10 | -0.001 | 1.751 | 0.358 | 0.999 | [-0.836, 0.823] |  |
| mag7 | presence | 30 | 10 | -0.625 | 2.476 | 0.416 | 0.196 | [-1.566, 0.296] |  |
| mag7 | content | 30 | 10 | 0.274 | 2.700 | 0.200 | 0.227 | [-0.162, 0.715] |  |
| mag7 | total | 30 | 10 | -0.351 | 1.243 | 0.236 | 0.189 | [-0.876, 0.166] |  |
| sp30 | presence | 27 | 10 | 0.175 | 1.562 | 0.315 | 0.603 | [-0.511, 0.867] |  |
| sp30 | content | 27 | 10 | 0.274 | 2.155 | 0.441 | 0.549 | [-0.650, 1.203] |  |
| sp30 | total | 27 | 10 | 0.448 | 2.254 | 0.482 | 0.376 | [-0.672, 1.565] |  |
| tech18 | presence | 30 | 10 | 0.147 | 1.658 | 0.242 | 0.743 | [-0.306, 0.620] |  |
| tech18 | content | 30 | 10 | -0.431 | 1.909 | 0.488 | 0.613 | [-1.292, 0.403] |  |
| tech18 | total | 30 | 10 | -0.284 | 1.471 | 0.297 | 0.427 | [-0.915, 0.329] |  |
| volatile25 | presence | 29 | 10 | -0.229 | 1.455 | 0.212 | 0.303 | [-0.721, 0.283] |  |
| volatile25 | content | 29 | 10 | 0.563 | 1.668 | 0.259 | 0.067 | [-0.053, 1.170] |  |
| volatile25 | total | 29 | 10 | 0.334 | 1.411 | 0.313 | 0.328 | [-0.330, 0.993] |  |

## Per run (primary set)

| set | effect | n | clusters | mean | sd | se | p (two-sided, WCR) | 95% CI | note |
|---|---|---|---|---|---|---|---|---|---|
| run1 | presence | 60 | 10 | -0.032 | 2.228 | 0.269 | 0.942 | [-0.550, 0.487] |  |
| run1 | content | 60 | 10 | -0.023 | 2.709 | 0.162 | 0.890 | [-0.389, 0.333] |  |
| run1 | total | 60 | 10 | -0.055 | 2.162 | 0.370 | 0.899 | [-0.853, 0.740] |  |
| run2 | presence | 55 | 10 | 0.134 | 1.663 | 0.224 | 0.563 | [-0.354, 0.627] |  |
| run2 | content | 55 | 10 | -0.100 | 1.954 | 0.257 | 0.715 | [-0.693, 0.506] |  |
| run2 | total | 55 | 10 | 0.034 | 1.476 | 0.210 | 0.869 | [-0.454, 0.516] |  |
| run3 | presence | 57 | 10 | -0.131 | 1.884 | 0.127 | 0.328 | [-0.428, 0.174] |  |
| run3 | content | 57 | 10 | -0.080 | 1.834 | 0.415 | 0.899 | [-0.913, 0.760] |  |
| run3 | total | 57 | 10 | -0.211 | 1.866 | 0.437 | 0.782 | [-1.055, 0.638] |  |

## First decision (the empty-memory line vs no memory block)

content is 0 by construction (the placebo is the same empty-memory line); clusters are universes because every first decision is in the same month. Decisions in this set that are not a cell's first decision (memory emptied later): 4.

| effect | n | positive / negative | clusters | mean | sd | se | p (two-sided, WCR) | 95% CI | note |
|---|---|---|---|---|---|---|---|---|---|
| total = presence | 22 | 13 / 8 | 6 (universe) | -0.063 | 0.576 | 0.128 | 0.807 | [-0.354, 0.227] |  |

## Sensitivity

| set | effect | n | clusters | mean | sd | se | p (two-sided, WCR) | 95% CI | note |
|---|---|---|---|---|---|---|---|---|---|
| every placebo (later donors and over-length included) | presence | 176 | 10 | 0.005 | 1.925 | 0.137 | 0.973 | [-0.300, 0.311] |  |
| every placebo (later donors and over-length included) | content | 176 | 10 | -0.081 | 2.181 | 0.201 | 0.861 | [-0.454, 0.294] |  |
| every placebo (later donors and over-length included) | total | 176 | 10 | -0.076 | 1.842 | 0.293 | 0.892 | [-0.655, 0.494] |  |
| primary set, real variant reproduced the log | presence | 123 | 10 | -0.148 | 1.756 | 0.216 | 0.519 | [-0.627, 0.331] |  |
| primary set, real variant reproduced the log | content | 123 | 10 | 0.057 | 2.150 | 0.093 | 0.561 | [-0.152, 0.261] |  |
| primary set, real variant reproduced the log | total | 123 | 10 | -0.091 | 1.715 | 0.252 | 0.782 | [-0.607, 0.420] |  |

## Reproduction of the logged decisions by the real variant

| measure | value |
|---|---|
| proposal equals the logged pre_harness exactly | 143 of 198 (72.2%) |
| first Solver request identical to the memlog log | 198 of 198 (100.0%) |
| all Solver requests identical to the memlog log | 173 of 198 (87.4%) |
| all Solver replies identical to the memlog log | 132 of 198 (66.7%) |
| L1 to the logged pre_harness, mean / max (pp) | 9.244 / 152.929 |
| r(real) - r(logged), n / mean / sd / max abs (pp) | 198 / -0.125 / 1.144 / 13.278 |
| share of decisions with r(real) = r(logged) | 0.722 |

| run | universe | decisions | exact | max L1 (pp) |
|---|---|---|---|---|
| run1 | balanced15 | 11 | 9 | 62.572 |
| run1 | diversified40 | 11 | 9 | 52.586 |
| run1 | mag7 | 11 | 8 | 31.111 |
| run1 | sp30 | 11 | 6 | 73.114 |
| run1 | tech18 | 11 | 10 | 14.322 |
| run1 | volatile25 | 11 | 7 | 40.000 |
| run2 | balanced15 | 11 | 6 | 65.333 |
| run2 | diversified40 | 11 | 8 | 152.929 |
| run2 | mag7 | 11 | 8 | 30.000 |
| run2 | sp30 | 11 | 9 | 60.373 |
| run2 | tech18 | 11 | 10 | 16.625 |
| run2 | volatile25 | 11 | 9 | 32.288 |
| run3 | balanced15 | 11 | 9 | 68.975 |
| run3 | diversified40 | 11 | 6 | 54.545 |
| run3 | mag7 | 11 | 7 | 30.000 |
| run3 | sp30 | 11 | 8 | 24.359 |
| run3 | tech18 | 11 | 8 | 40.395 |
| run3 | volatile25 | 11 | 6 | 53.788 |

## Placebo construction

Rules: empty_memory_line 22, over_length 1, same_date 175. Donor rank (1 = next universe in the rotation): 1: 173, 2: 2, 3: 1. Placebo length / real length: mean 0.785, min 0.175, max 1.245 (n 176).

## Decisions per cell

| run | universe | decisions | all three variants | primary set | first decision | memory, outside the primary set | without all three variants |
|---|---|---|---|---|---|---|---|
| run1 | balanced15 | 11 | 11 | 10 | 1 | 0 | 0 |
| run1 | diversified40 | 11 | 11 | 10 | 1 | 0 | 0 |
| run1 | mag7 | 11 | 11 | 10 | 1 | 0 | 0 |
| run1 | sp30 | 11 | 11 | 10 | 1 | 0 | 0 |
| run1 | tech18 | 11 | 11 | 10 | 1 | 0 | 0 |
| run1 | volatile25 | 11 | 11 | 10 | 1 | 0 | 0 |
| run2 | balanced15 | 11 | 11 | 8 | 1 | 2 | 0 |
| run2 | diversified40 | 11 | 11 | 9 | 2 | 0 | 0 |
| run2 | mag7 | 11 | 11 | 10 | 1 | 0 | 0 |
| run2 | sp30 | 11 | 11 | 8 | 2 | 1 | 0 |
| run2 | tech18 | 11 | 11 | 10 | 1 | 0 | 0 |
| run2 | volatile25 | 11 | 11 | 10 | 1 | 0 | 0 |
| run3 | balanced15 | 11 | 11 | 10 | 1 | 0 | 0 |
| run3 | diversified40 | 11 | 11 | 9 | 2 | 0 | 0 |
| run3 | mag7 | 11 | 11 | 10 | 1 | 0 | 0 |
| run3 | sp30 | 11 | 11 | 9 | 1 | 1 | 0 |
| run3 | tech18 | 11 | 11 | 10 | 1 | 0 | 0 |
| run3 | volatile25 | 11 | 11 | 9 | 2 | 0 | 0 |
