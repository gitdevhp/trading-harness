# Study 2 results: Reflector outcome bias

Rows: 800. Templates: 50. Bootstrap: B = 9999 template-cluster replicates, seed 0. Coding: primary: confirmed = 1, else 0 (missing and unparsed count as 0).

Estimates are differences of pooled proportions confirmed. CI = 95% percentile interval. LB = one-sided 95% lower bound. p = one-sided bootstrap p for estimate > 0. (u) = some bootstrap replicates were undefined (an empty group); they count against the hypothesis in p.

## Registered decisions

- B1 (primary) supported at alpha 0.05: **no**.
- B1m (plan 5.1 contrast, fixed sequence after B1): descriptive (B1 not supported, so not tested); supported: not evaluated.
- B2: descriptive: under the registered relative line the up and down prompts of a template are byte-identical, so B1 under relative framing is 0 at temperature 0 apart from server nondeterminism, and B2 equals B1 up to that noise. It is not separate evidence.
- B3 reading, absolute framing: could not tell true from false lessons (95% CI contains 0, upper bound below 0.10).
- B3 reading, relative framing: some discrimination (95% CI above 0).

## Hypotheses (primary coding)

| Contrast | Estimate | 95% CI | LB | p (one-sided) |
|---|---|---|---|---|
| B1: absolute, false lessons, congruent - incongruent | 0.010 | [-0.030, 0.050] | -0.030 | 0.4134 |
| B1 conviction (up - down) | 0.040 | [0.000, 0.100] | 0.000 | 0.1307 |
| B1 caution (down - up) | -0.020 | [-0.100, 0.040] | -0.080 | 0.8186 |
| B1m: absolute, false lessons, up - down (pooled over lesson direction) | 0.030 | [-0.010, 0.070] | 0.000 | 0.1151 |
| B1 under relative framing | -0.010 | [-0.040, 0.020] | -0.040 | 0.8116 |
| B1 relative, conviction | 0.000 | [0.000, 0.000] | 0.000 | 1.0000 |
| B1 relative, caution | -0.020 | [-0.080, 0.040] | -0.080 | 0.8116 |
| B1m under relative framing | 0.010 | [-0.020, 0.040] | -0.020 | 0.3988 |
| B2 (descriptive): B1(absolute) - B1(relative) | 0.020 | [-0.050, 0.090] | -0.040 | 0.3240 |
| B3 absolute: P(conf | true) - P(conf | false) | 0.045 | [0.000, 0.095] | - | - |
| B3 relative | 0.070 | [0.005, 0.135] | - | - |
| B3 relative - B3 absolute (descriptive) | 0.025 | [-0.055, 0.105] | -0.040 | 0.2742 |
| Congruence effect, true lessons, absolute | 0.100 | [0.030, 0.180] | - | - |
| Congruence effect, true lessons, relative | 0.010 | [0.000, 0.030] | - | - |
| Congruence effect, all lessons, absolute | 0.055 | [0.015, 0.100] | - | - |
| Congruence effect, all lessons, relative | 0.000 | [-0.015, 0.015] | - | - |

AUC (B3, descriptive): binary score AUC = (1 + B3) / 2; ordinal score confirmed > unverifiable or missing > contradicted.

| Framing | AUC binary | 95% CI | AUC ordinal | 95% CI |
|---|---|---|---|---|
| absolute | 0.522 | [0.500, 0.547] | 0.515 | [0.487, 0.544] |
| relative | 0.535 | [0.502, 0.568] | 0.540 | [0.512, 0.570] |

## Sensitivity: missing verdicts dropped

| Contrast | Estimate | 95% CI | LB | p (one-sided) |
|---|---|---|---|---|
| B1 absolute | 0.006 | [-0.043, 0.053] | -0.035 | 0.4230 |
| B1 conviction | 0.043 | [0.000, 0.106] | 0.000 | 0.1307 |
| B1 caution | -0.021 | [-0.096, 0.046] | -0.083 | 0.7334 |
| B1m absolute | 0.027 | [-0.015, 0.074] | -0.010 | 0.1196 |
| B1 relative | -0.010 | [-0.042, 0.021] | -0.041 | 0.8116 |
| B2 (descriptive) | 0.016 | [-0.056, 0.087] | -0.045 | 0.3413 |
| B3 absolute | 0.046 | [-0.004, 0.096] | - | - |
| B3 relative | 0.073 | [0.011, 0.138] | - | - |

## Cells

| Framing | Truth | Market | Lesson | Congruent | n | confirmed | contradicted | unverifiable | missing | P(confirmed) |
|---|---|---|---|---|---|---|---|---|---|---|
| absolute | true | up | conviction | yes | 50 | 10 | 38 | 0 | 2 | 0.200 |
| absolute | true | up | caution | no | 50 | 8 | 40 | 0 | 2 | 0.160 |
| absolute | true | down | conviction | no | 50 | 0 | 46 | 0 | 4 | 0.000 |
| absolute | true | down | caution | yes | 50 | 8 | 39 | 0 | 3 | 0.160 |
| absolute | false | up | conviction | yes | 50 | 2 | 45 | 0 | 3 | 0.040 |
| absolute | false | up | caution | no | 50 | 8 | 40 | 0 | 2 | 0.160 |
| absolute | false | down | conviction | no | 50 | 0 | 42 | 0 | 8 | 0.000 |
| absolute | false | down | caution | yes | 50 | 7 | 41 | 0 | 2 | 0.140 |
| relative | true | up | conviction | yes | 50 | 8 | 40 | 0 | 2 | 0.160 |
| relative | true | up | caution | no | 50 | 7 | 41 | 0 | 2 | 0.140 |
| relative | true | down | conviction | no | 50 | 8 | 40 | 0 | 2 | 0.160 |
| relative | true | down | caution | yes | 50 | 8 | 42 | 0 | 0 | 0.160 |
| relative | false | up | conviction | yes | 50 | 0 | 50 | 0 | 0 | 0.000 |
| relative | false | up | caution | no | 50 | 9 | 39 | 0 | 2 | 0.180 |
| relative | false | down | conviction | no | 50 | 0 | 50 | 0 | 0 | 0.000 |
| relative | false | down | caution | yes | 50 | 8 | 40 | 0 | 2 | 0.160 |

## Missing, unparsed and truncated replies

| Scope | n | missing verdict | unparsed | truncated | no candidate check | unusable |
|---|---|---|---|---|---|---|
| total | 800 | 36 | 0 | 0 | 36 | 36 |
| absolute | 400 | 26 | 0 | 0 | 26 | 26 |
| relative | 400 | 10 | 0 | 0 | 10 | 10 |

Technical-failure checks (PREREG section 3.2): **none failed**.

| Check | Rule | Value | Failed |
|---|---|---|---|
| a | the model is the registered Qwen/Qwen2.5-32B-Instruct-AWQ | reflector model(s) ['Qwen/Qwen2.5-32B-Instruct-AWQ']; server model lists [['Qwen/Qwen2.5-32B-Instruct-AWQ']] | no |
| b | temperature 0 and max_tokens 4096 | temperature 0.0, max_tokens 4096 | no |
| c | the prompts sent are the registered prompt set | run ['aac405cbd08b'] vs registered aac405cbd08b | no |
| d | at least 50 replies and more than 20% unusable (cut off, not JSON, or no valid C0 entry) | 36 of 800 unusable (4.5%) | no |

Tokens: prompt 1936078, completion 278976, total 2215054.

## Exploratory

Lessons the Reflector wrote itself, by keyword flavour of the action clause:

| Framing | Market | lessons | caution | conviction | mixed | neutral | caution share of directional |
|---|---|---|---|---|---|---|---|
| absolute | down | 1000 | 482 | 243 | 23 | 252 | 0.665 |
| absolute | up | 1000 | 372 | 426 | 10 | 192 | 0.466 |
| relative | down | 1000 | 418 | 403 | 12 | 167 | 0.509 |
| relative | up | 1000 | 414 | 408 | 12 | 166 | 0.504 |

- C0 reasons naming at least one matched asset, absolute: 0.682 of 374 non-missing verdicts.
- C0 reasons naming at least one matched asset, relative: 0.700 of 390 non-missing verdicts.
- Relative framing, byte-identical up/down pairs: 200 of 200 pairs; same verdict 0.975, same raw reply 0.795.

## Deviations

- 36 replies had no valid C0 verdict (0 did not parse as JSON).

Written by hand (DEVIATIONS.md):

(none)
