# BASE on 2024 next to the campaign's HARNESS row (Stage 1, numbers only)

Stage 1: `/users/2/cai00317/trading-harness/stage1_2024`. Campaign: `/users/2/cai00317/trading-harness/campaign_2024`.

Definitions: ace_harness.make_table.raw_metrics (compare_results): total return and max drawdown in %, annualised volatility of daily returns in %, Sharpe of daily returns annualised; diff = BASE - HARNESS; p = HARNESS+DEBATER - DEBATER+STOP total return. BASE cells finished: 18 of 18 requested; pairs with both rows: 18.

## Gate stage1_base

The rule as registered in research/step0/gates.md:

> BASE is within the noise of HARNESS when the mean, over the n (run, universe) cells, of BASE minus HARNESS total return lies within 1.96 x SD(p) / sqrt(n), where p are the HARNESS+DEBATER minus DEBATER+STOP total-return differences over the same n cells.
> If BASE is within the noise, both rows stay. Otherwise BASE becomes the comparison row, and the part of paper 1's "every HARNESS+ system is below HARNESS" that is a code-path effect is reported as such.

Band = 1.96 x SD(p, ddof 1) / sqrt(n); BASE is within the noise when |mean(BASE - HARNESS)| <= band. Total returns in pp. The 2024 inference set (every run, or without run1) is the one gate 0.1_integrity names in the Step 0 report.

| set | n | mean(BASE - HARNESS) | mean(p) | SD(p) | band | outcome | what the rule says |
|---|---|---|---|---|---|---|---|
| every requested run | 18 | -3.005 | 4.911 | 10.366 | 4.789 | within_noise | BASE is within the noise of HARNESS: both rows stay. |
| without run1 | 12 | -2.240 | 4.247 | 11.187 | 6.330 | within_noise | BASE is within the noise of HARNESS: both rows stay. |

## Cells

| run | universe | BASE TotalRet% | BASE AnnVol% | BASE Sharpe | BASE MaxDD% | HARNESS TotalRet% | HARNESS AnnVol% | HARNESS Sharpe | HARNESS MaxDD% | diff TotalRet% | diff AnnVol% | diff Sharpe | diff MaxDD% | HARNESS+DEBATER TotalRet% | DEBATER+STOP TotalRet% | p (pp) | BASE calls | BASE tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| run1 | tech18 | 53.90 | 28.71 | 1.65 | -19.61 | 54.20 | 28.68 | 1.66 | -20.12 | -0.29 | 0.03 | -0.01 | 0.51 | 53.05 | 48.94 | 4.11 | 33 | 38484 |
| run1 | mag7 | 69.47 | 27.77 | 2.05 | -17.90 | 74.92 | 28.49 | 2.11 | -17.94 | -5.45 | -0.71 | -0.07 | 0.04 | 75.08 | 64.64 | 10.44 | 33 | 22358 |
| run1 | balanced15 | 40.31 | 22.08 | 1.65 | -15.47 | 45.88 | 20.00 | 2.00 | -14.69 | -5.57 | 2.08 | -0.35 | -0.78 | 39.23 | 39.33 | -0.11 | 33 | 34035 |
| run1 | sp30 | 42.61 | 24.50 | 1.58 | -18.20 | 46.44 | 23.06 | 1.78 | -15.61 | -3.84 | 1.44 | -0.20 | -2.59 | 36.22 | 44.15 | -7.93 | 33 | 56525 |
| run1 | diversified40 | 33.32 | 22.08 | 1.42 | -17.01 | 37.50 | 20.19 | 1.69 | -13.52 | -4.18 | 1.90 | -0.27 | -3.49 | 44.19 | 29.40 | 14.78 | 33 | 71658 |
| run1 | volatile25 | 54.35 | 26.32 | 1.79 | -18.66 | 62.25 | 27.72 | 1.89 | -21.93 | -7.89 | -1.40 | -0.10 | 3.27 | 76.29 | 60.16 | 16.13 | 33 | 48491 |
| run2 | tech18 | 40.75 | 27.80 | 1.37 | -21.75 | 53.57 | 27.32 | 1.71 | -20.23 | -12.82 | 0.48 | -0.34 | -1.52 | 43.84 | 43.84 | 0.00 | 33 | 38444 |
| run2 | mag7 | 61.65 | 26.49 | 1.95 | -17.25 | 74.18 | 26.07 | 2.27 | -17.00 | -12.53 | 0.42 | -0.32 | -0.25 | 65.42 | 67.27 | -1.85 | 33 | 22513 |
| run2 | balanced15 | 41.24 | 17.77 | 2.04 | -12.60 | 46.88 | 18.63 | 2.17 | -11.75 | -5.65 | -0.86 | -0.13 | -0.85 | 47.00 | 42.11 | 4.89 | 33 | 34334 |
| run2 | sp30 | 41.33 | 24.06 | 1.56 | -18.41 | 36.52 | 24.19 | 1.41 | -17.74 | 4.80 | -0.13 | 0.15 | -0.66 | 42.91 | 47.72 | -4.81 | 33 | 56741 |
| run2 | diversified40 | 31.14 | 22.13 | 1.34 | -18.63 | 39.21 | 22.33 | 1.60 | -16.49 | -8.07 | -0.20 | -0.26 | -2.13 | 41.91 | 41.91 | 0.00 | 33 | 71584 |
| run2 | volatile25 | 56.39 | 27.04 | 1.80 | -20.48 | 59.82 | 26.69 | 1.90 | -19.82 | -3.44 | 0.35 | -0.10 | -0.66 | 70.60 | 54.60 | 16.01 | 33 | 48718 |
| run3 | tech18 | 47.60 | 26.62 | 1.60 | -20.23 | 39.38 | 27.18 | 1.36 | -24.30 | 8.22 | -0.56 | 0.24 | 4.07 | 42.79 | 44.90 | -2.12 | 33 | 38820 |
| run3 | mag7 | 71.29 | 28.19 | 2.06 | -18.87 | 72.17 | 27.83 | 2.10 | -19.54 | -0.88 | 0.36 | -0.04 | 0.67 | 76.01 | 65.44 | 10.57 | 33 | 22564 |
| run3 | balanced15 | 45.97 | 21.50 | 1.87 | -14.65 | 40.51 | 21.90 | 1.67 | -14.12 | 5.46 | -0.40 | 0.21 | -0.53 | 44.19 | 42.70 | 1.49 | 33 | 33708 |
| run3 | sp30 | 35.66 | 23.74 | 1.41 | -19.30 | 31.88 | 25.04 | 1.24 | -20.07 | 3.78 | -1.30 | 0.17 | 0.77 | 42.84 | 39.93 | 2.91 | 33 | 56463 |
| run3 | diversified40 | 42.18 | 23.77 | 1.61 | -18.59 | 34.65 | 22.33 | 1.45 | -17.99 | 7.53 | 1.44 | 0.16 | -0.60 | 44.09 | 53.07 | -8.98 | 33 | 71095 |
| run3 | volatile25 | 62.69 | 27.99 | 1.89 | -22.76 | 75.97 | 27.07 | 2.23 | -18.34 | -13.28 | 0.92 | -0.35 | -4.42 | 64.72 | 31.87 | 32.84 | 33 | 48761 |

## Mean over universes

| set | universes | BASE TotalRet% | BASE AnnVol% | BASE Sharpe | BASE MaxDD% | HARNESS TotalRet% | HARNESS AnnVol% | HARNESS Sharpe | HARNESS MaxDD% | diff TotalRet% | diff AnnVol% | diff Sharpe | diff MaxDD% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| run1 | 6 | 48.99 | 25.24 | 1.69 | -17.81 | 53.53 | 24.69 | 1.85 | -17.30 | -4.54 | 0.56 | -0.17 | -0.51 |
| run2 | 6 | 45.42 | 24.22 | 1.68 | -18.18 | 51.70 | 24.21 | 1.84 | -17.17 | -6.28 | 0.01 | -0.17 | -1.01 |
| run3 | 6 | 50.90 | 25.30 | 1.74 | -19.06 | 49.09 | 25.23 | 1.68 | -19.06 | 1.80 | 0.08 | 0.06 | -0.01 |
| all runs | 18 | 48.44 | 24.92 | 1.70 | -18.35 | 51.44 | 24.71 | 1.79 | -17.84 | -3.01 | 0.21 | -0.09 | -0.51 |
