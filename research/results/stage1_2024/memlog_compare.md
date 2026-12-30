# Logged HARNESS+MEMORY rerun vs the campaign's memory cells (Stage 1)

Stage 1: `/users/2/cai00317/trading-harness/stage1_2024`. Campaign: `/users/2/cai00317/trading-harness/campaign_2024`.

Verdict: NOT REPRODUCED: 17 of 18 finished cells diverge from the campaign (first divergence: run1/tech18 2024-05-01, run1/mag7 2024-03-01, run1/balanced15 2024-06-03, run1/sp30 2024-02-01, run1/volatile25 2024-02-01, run2/tech18 2024-06-03, run2/mag7 2024-09-03, run2/balanced15 2024-06-03, run2/sp30 2024-02-01, run2/diversified40 2024-06-03, run2/volatile25 2024-04-01, run3/tech18 2024-04-01, run3/mag7 2024-02-01, run3/balanced15 2024-04-01, run3/sp30 2024-02-01, run3/diversified40 2024-02-01, run3/volatile25 2024-02-01)

Rule: a cell is identical when its decision dates and executed weights equal the campaign cell's in every month (exact equality). The rule is in research/stage1/compare_memlog.py.

| run | universe | status | months identical (executed) | months identical (pre-harness) | first divergence | L1 there (pp) | max L1 (pp) | final NAV memlog | final NAV campaign | total return diff (pp) | playbook identical | calls memlog / campaign | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| run1 | tech18 | diverged | 3 of 11 | 3 of 11 | 2024-05-01 | 44.667 | 57.074 | 1,348,880.26 | 1,378,876.50 | -3.000 | no | 53 / 54 |  |
| run1 | mag7 | diverged | 1 of 11 | 1 of 11 | 2024-03-01 | 22.684 | 112.806 | 1,671,536.14 | 1,660,514.91 | 1.102 | no | 53 / 53 |  |
| run1 | balanced15 | diverged | 4 of 11 | 3 of 11 | 2024-06-03 | 25.208 | 85.269 | 1,344,074.81 | 1,341,983.99 | 0.209 | no | 53 / 53 |  |
| run1 | sp30 | diverged | 0 of 11 | 0 of 11 | 2024-02-01 | 6.710 | 153.867 | 1,422,535.78 | 1,537,938.98 | -11.540 | no | 53 / 53 |  |
| run1 | diversified40 | identical | 11 of 11 | 11 of 11 |  |  | 0.000 | 1,381,088.87 | 1,381,088.87 | 0.000 | yes | 53 / 53 |  |
| run1 | volatile25 | diverged | 0 of 11 | 0 of 11 | 2024-02-01 | 0.000 | 67.441 | 1,800,358.96 | 1,838,818.21 | -3.846 | no | 53 / 54 |  |
| run2 | tech18 | diverged | 4 of 11 | 4 of 11 | 2024-06-03 | 10.796 | 82.272 | 1,504,114.53 | 1,453,110.65 | 5.100 | no | 53 / 53 |  |
| run2 | mag7 | diverged | 7 of 11 | 7 of 11 | 2024-09-03 | 19.608 | 28.975 | 1,662,598.12 | 1,660,249.87 | 0.235 | no | 53 / 53 |  |
| run2 | balanced15 | diverged | 4 of 11 | 4 of 11 | 2024-06-03 | 7.539 | 84.300 | 1,356,639.55 | 1,376,711.97 | -2.007 | no | 53 / 53 |  |
| run2 | sp30 | diverged | 0 of 11 | 0 of 11 | 2024-02-01 | 1.375 | 110.853 | 1,446,283.68 | 1,304,833.41 | 14.145 | no | 53 / 53 |  |
| run2 | diversified40 | diverged | 4 of 11 | 4 of 11 | 2024-06-03 | 24.265 | 134.216 | 1,203,421.53 | 1,267,527.33 | -6.411 | no | 53 / 53 |  |
| run2 | volatile25 | diverged | 2 of 11 | 2 of 11 | 2024-04-01 | 20.692 | 124.185 | 1,634,289.34 | 1,554,010.39 | 8.028 | no | 53 / 53 |  |
| run3 | tech18 | diverged | 2 of 11 | 2 of 11 | 2024-04-01 | 6.163 | 63.841 | 1,411,769.03 | 1,330,915.19 | 8.085 | no | 53 / 53 |  |
| run3 | mag7 | diverged | 0 of 11 | 0 of 11 | 2024-02-01 | 5.634 | 97.564 | 1,679,875.61 | 1,633,037.40 | 4.684 | no | 53 / 53 |  |
| run3 | balanced15 | diverged | 2 of 11 | 2 of 11 | 2024-04-01 | 6.372 | 72.120 | 1,515,823.95 | 1,432,511.88 | 8.331 | no | 53 / 54 |  |
| run3 | sp30 | diverged | 0 of 11 | 0 of 11 | 2024-02-01 | 3.317 | 114.280 | 1,360,051.97 | 1,289,472.32 | 7.058 | no | 53 / 53 |  |
| run3 | diversified40 | diverged | 0 of 11 | 0 of 11 | 2024-02-01 | 27.704 | 179.852 | 1,360,639.58 | 1,198,766.49 | 16.187 | no | 53 / 55 |  |
| run3 | volatile25 | diverged | 0 of 11 | 0 of 11 | 2024-02-01 | 2.557 | 87.994 | 1,838,290.47 | 1,623,132.18 | 21.516 | no | 53 / 53 |  |
