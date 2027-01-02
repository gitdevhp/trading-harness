# Deterministic rerun, prefix caching off (2024, 6 universes x 3 label orders)

Source: run{1,2,3}_table.tsv (campaign_2024_nocache on the cluster, jobs 11831756, 11831776 and the run-1 job before them).
Cell-level statistics are descriptive: 18 cells = 6 overlapping universes x 3 label orders, not independent draws.

| System | Return % | SD of run means | Sharpe | Vol % | Tokens (k/universe) | Calls | Campaign return % (caching on) |
|---|---|---|---|---|---|---|---|
| HARNESS+DEBATER | 49.77 | 2.7 | 1.74 | 25.04 | 263.5 | 130.0 | 52.8 |
| DEBATER+STOP | 49.77 | 2.7 | 1.74 | 25.04 | 221.2 | 118.8 | 47.89 |
| DUAL | 45.19 | 1.93 | 1.58 | 24.95 | 382.5 | 161.3 | 45.14 |
| ADAP | 50.89 | 1.64 | 1.76 | 24.97 | 287.9 | 139.5 | 47.69 |

| Pair (a - b) | Return diff pp | 95% normal interval | cells a>b / a<b / equal | identical-metric cells | token saving of a | range | Sharpe diff |
|---|---|---|---|---|---|---|---|
| DEBATER+STOP - HARNESS+DEBATER | 0.0 | [0.0, 0.0] | 0 / 0 / 18 | 18 | 16.0% | 14.9% to 19.1% | 0.0 |
| ADAP - DUAL | 5.71 | [-0.22, 11.64] | 13 / 5 / 0 | 0 | 24.7% | 13.1% to 35.7% | 0.18 |
| DUAL - HARNESS+DEBATER | -4.59 | [-9.65, 0.47] | 7 / 11 / 0 | 0 | -45.2% | -84.5% to -27.5% | -0.15 |
| ADAP - DEBATER+STOP | 1.12 | [-2.58, 4.81] | 11 / 4 / 3 | 3 | -30.1% | -42.4% to -24.4% | 0.02 |

ADAP's return equals DEBATER+STOP's in: tech18 run1, mag7 run3, diversified40 run3.

Per-universe mean return (%):

| System | tech18 | mag7 | balanced15 | sp30 | diversified40 | volatile25 |
|---|---|---|---|---|---|---|
| HARNESS+DEBATER | 47.99 | 69.92 | 43.88 | 39.65 | 40.17 | 57.04 |
| DEBATER+STOP | 47.99 | 69.92 | 43.88 | 39.65 | 40.17 | 57.04 |
| DUAL | 40.58 | 66.59 | 35.87 | 36.27 | 27.57 | 64.23 |
| ADAP | 48.68 | 73.65 | 45.77 | 49.52 | 34.36 | 53.37 |
