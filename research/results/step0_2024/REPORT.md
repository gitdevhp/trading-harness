# Step 0 report

- Campaign: `/users/2/cai00317/trading-harness/campaign_2024`
- Output directory: `/users/2/cai00317/trading-harness/step0_report`
- Analysis code: git `77478d90d93b5634e38cd2f7f22d7becc2cb2574` (working tree has uncommitted changes)
- Generated: 2026-12-07T05:16:24Z
- gates.md: sha256 `d103181cde7515f0`, committed in 55999b39bc4d at 2026-12-05T10:51:05+00:00, working copy matches
- gates.md amendments: None.

## Gate outcomes

| check | rule | outcome | decision |
|---|---|---|---|
| 0.1_integrity | Run code means ace_harness/agents.py, memory.py, governance.py, autogov_v2.py, harnesses.py, risk_harness.py, market.py, engine_monthly.py, and any ReAct/*.py file. If a git_diff patch of any job of a run touches a run-code file, exclude that run from all 2024 inference. For run 1 this means runs... | run1={"verdict":"keep_flagged","run_code_touched":[],"files_touched":["run_run1_refresh.sh"]}; run2={"verdict":"clean","run_code_touched":[],"files_touched":[]}; run3={"verdict":"clean","run_code_touched":[],"files_touched":[]} | Keep run1, flagged as run on a dirty tree (its patch touches no run code), and show the run2, run3 results alongside; run1's patches also touch, to read by hand: run_run1_refresh.sh. |
| 0.2_fallbacks | If REACT is equal weight in at least 90% of its rebalance months, relabel the row "REACT (parse fallback = EW)" and report EW in its place. If the HARNESS fallback share is above 20%, describe the HARNESS row as partly H(EW) and make BASE the primary comparison row. HARNESS stays in the table. QW... | react_ew_share=0.995; react_ew_months=197; react_months=198; harness_hew_share=0.005; harness_hew_months=1; harness_months=198; react_cells_unchecked=0; harness_cells_unchecked=0 | REACT is equal weight in 197/198 months (99.5% >= 90%): relabel the row "REACT (parse fallback = EW)" and report EW in its place; HARNESS equals H(EW) within 0.5 pp in 1/198 months (0.5% <= 20%): HARNESS stays the comparison row. |
| 0.3_determinism | If no pair shows an identical-history divergence (identical request histories reproduce, and every divergence starts only after the inputs or the histories differ), attribute the noise floor to request history under prefix caching: every new run uses --no-enable-prefix-caching, and a 2-cell bit-i... | comparisons=54; classes={"history_dependent":7,"identical_history":22,"none":24,"undetermined":1}; by_pair={"debater-debater_stop":{"history_dependent":7,"identical_history":10,"none":1},"remo-autogov":{"identical_history":12,"undetermined":1,"none":5},"adap-debater_stop":{"none":18}}; identical_... | 22 comparison(s) show an identical-history divergence (run1/mag7/debater-debater_stop, run1/balanced15/debater-debater_stop, run1/sp30/debater-debater_stop, run1/diversified40/debater-debater_stop ...; history_dependent 7, identical_history 22, none 24, undetermined 1): identical histories also diverge. Add a duplicate BASE cell (same asset order) to every study and report its gap as the noise ... |
| 0.4_ladder | If HARNESS-R minus H(EW) has a month-clustered 95% CI containing 0 in at least 4 of the 6 universes, frame HARNESS as "a rule-based strategy plus an LLM increment", and use value added over H(EW) and over BASE as the yardstick. If memory proposals underperform their twins' proposals at every lamb... | framing={"harness_minus_h_ew_pp":{"tech18":{"mean":0.702,"ci95":[-0.88,2.298],"contains_0":true},"mag7":{"mean":0.258,"ci95":[-0.907,1.441],"contains_0":true},"balanced15":{"mean":0.71,"ci95":[-0.951,2.393],"contains_0":true},"sp30":{"mean":0.387,"ci95":[-1.62,2.439],"contains_0":true},"diversifi... | Framing: frame HARNESS as "a rule-based strategy plus an LLM increment"; value added over H(EW) and BASE is the yardstick. Sweep: memory proposals underperform their twins at every lambda with the exposure stages on and off: the harness is not the cause of the memory gap. Live runs keep the harness unchanged. Integrity: H(p_final) equals the executed return in every ace decision (1386 of 1386).... |
| 0.5_memory | If exposure accounts for more than 50% of the memory gap (memory system minus its twin, split into exposure, selection and cost), describe memory's loss as mainly de-risking; otherwise describe it as selection. If ADAP's confirmation rate correlates with the graded month's EW return at r > 0.3 wi... | decomposition={"pooled_gap_sum_pp":-406.205,"exposure_share":-0.141,"selection_share":1.115,"cost_share":0.026,"pairs":["adap-debater_stop","autogov-debater","dual-debater","memory-harness","remo-debater"],"rule_read_literally":"describe memory's loss as selection (exposure share <= 50%)"}; confi... | Decomposition: describe memory's loss as selection (exposure share <= 50%). Confirmation: do not report it as motivating evidence (r <= 0.3 or month-block p >= 0.05). Truncation: keep the Solver's max_tokens (no arm above 1%). Alongside, without run1 (runs run2, run3, shown alongside as gates.md 0.1 requires): the same decisions. |
| 0.5b_lesson_backtest | If at least 30% of the final playbook bullets show positive excess return with t > 2 both pre-sample (before 2024) and in 2024, the "no new information" diagnosis is wrong: the paper shifts emphasis to retrieval and governance and says so. Otherwise the diagnosis stands. | n_bullets=546; n_parsed=224; n_pass_both=0; share_pass_both_of_all_bullets=0.000; share_pass_both_of_parsed_bullets=0.000; pass=t > 2 on the direction-signed excess return, in each window; n_backtested_by_presample_months={"<3":127,"3-5":72,">=6":25}; sensitivity_6_months_both_windows={"n":24,"n_... | keep the "no new information" diagnosis (fewer than 30% of bullets pass in both windows). Alongside, without run1 (runs run2, run3, shown alongside as gates.md 0.1 requires): the same decisions. |
| 0.6_regimes | If the placebo rejection rate (the placebo pair, nominal 5% test) is above 10%, switch primary inference to month-block permutation. The moderator for S4 is fixed now as PERSIST3, with sign (+). The sign changes only if 2024 shows the opposite sign with abs(t) > 2 while the placebo pair is null, ... | placebo_rejection_rate=0.143; placebo_p_values=[0.798,0.79,0.283,0.044,0.9,0.169,0.344]; primary_inference=month-block permutation; persist3={"pair":"memory-harness","moderator":"PERSIST3","registered_sign":"+","slope":-0.256,"t":-0.865,"placebo_p":0.897,"placebo_p_method":"p_perm","sign":"+"}; p... | Placebo: placebo rejection rate 14% > 10%: switch primary inference to month-block permutation. PERSIST3: the PERSIST3 sign stays (+). Position bias: canonical order favours early labels (test rejects at 5%): disclose it as the run-1 effect. |
| 0.6_regimes_excl_run1 | If the placebo rejection rate (the placebo pair, nominal 5% test) is above 10%, switch primary inference to month-block permutation. The moderator for S4 is fixed now as PERSIST3, with sign (+). The sign changes only if 2024 shows the opposite sign with abs(t) > 2 while the placebo pair is null, ... | placebo_rejection_rate=0.000; placebo_p_values=[0.64,0.984,0.072,0.061,0.504,0.125,0.468]; primary_inference=wild cluster bootstrap; persist3={"pair":"memory-harness","moderator":"PERSIST3","registered_sign":"+","slope":-0.288,"t":-0.928,"placebo_p":0.984,"placebo_p_method":"p_wcb","sign":"+"}; p... | Placebo: placebo rejection rate 0% <= 10%: keep the wild cluster bootstrap as primary inference. PERSIST3: the PERSIST3 sign stays (+). Position bias: not applicable: no canonical-order run (label seed 0) among the runs analysed. |
| 0.6_regimes_lag1 | If the placebo rejection rate (the placebo pair, nominal 5% test) is above 10%, switch primary inference to month-block permutation. The moderator for S4 is fixed now as PERSIST3, with sign (+). The sign changes only if 2024 shows the opposite sign with abs(t) > 2 while the placebo pair is null, ... | placebo_rejection_rate=0.000; placebo_p_values=[0.953,0.955,0.308,0.096,0.836,0.335,0.519]; primary_inference=wild cluster bootstrap; persist3={"pair":"memory-harness","moderator":"PERSIST3","registered_sign":"+","slope":-0.226,"t":-0.716,"placebo_p":0.955,"placebo_p_method":"p_wcb","sign":"+"}; ... | Placebo: placebo rejection rate 0% <= 10%: keep the wild cluster bootstrap as primary inference. PERSIST3: the PERSIST3 sign stays (+). Position bias: canonical order favours early labels (test rejects at 5%): disclose it as the run-1 effect. |
| 0.7_same_state_noise | sigma_shadow is the standard deviation (ddof = 1) of d12 over all states pooled (every run, universe and listed system), in pp/month. If sigma_shadow > 1.4 pp/month, add 2 staggered streams (starting Mar 2025 and Jul 2025) for BASE, MEM and SAGE in the held-out study. Otherwise keep the 3 planned... | sigma_shadow_pp=1.905; n_states=1186; threshold_pp=1.400; runs=["run1","run2","run3"]; alongside={"runs":["run2","run3"],"without":["run1"],"sigma_shadow_pp":1.94,"n_states":791,"decision":"sigma_shadow = 1.94 pp/month > 1.4 over 791 states: add 2 staggered streams (starting Mar 2025 and Jul 2025... | sigma_shadow = 1.90 pp/month > 1.4 over 1186 states: add 2 staggered streams (starting Mar 2025 and Jul 2025) for BASE, MEM and SAGE in the held-out study. Alongside, without run1 (runs run2, run3, as gates.md 0.1 requires): sigma_shadow = 1.94, the same decision. |
| 0.8_protocol_cost | Report the lag effect: for each universe, the 2024 total return of EW and of H(EW) at info lag 1 minus info lag 0 (monthly rebalance, fees and engine rules, on the ace snapshot). Set the job plan from measured throughput: tokens per hour of LLM time from the token sidecars and the manifests' star... | lag_effect_pp={"tech18":{"EW":0.0,"H(EW)":-0.208},"mag7":{"EW":0.0,"H(EW)":-0.055},"balanced15":{"EW":0.0,"H(EW)":0.021},"sp30":{"EW":0.0,"H(EW)":-0.139},"diversified40":{"EW":0.0,"H(EW)":-0.164},"volatile25":{"EW":0.0,"H(EW)":-0.333}}; mean_HEW_lag_effect_pp=-0.146; tokens_per_hour=1028163.011; ... | Lag effect (lag 1 minus lag 0, 2024 total return): H(EW) mean -0.15 pp (range -0.33 to +0.02) over 6 universes; EW +0.00 pp (EW reads no prices, so 0 by construction); job plan at 1.03M tokens per hour of LLM time: Stage 1 12M = 1 job(s), Study 2 3M = 1 job(s), Study 3 24M = 1 job(s), Study 4 43M = 2 job(s); conservative bound at the sacct rate (0.96M tokens per GPU-hour, 1 GPU(s) per job): Sta... |
| power | If the measured noise gives an MDE for H1 above 0.30 pp/month at 8 universes (408 decisions per arm, 21 month clusters, one-sided alpha 0.05, power 0.80), add the next 2 baskets in maximin order. This is decided before any held-out call. | mde_pp=0.327; se_pp=0.131; scenario=0.7_same_state; inputs={"sigma_month":0.407,"sigma_e":1.865,"sigma_stream":0.0,"sigma_universe":0.0}; N=408; n_months=21; threshold_pp=0.300; mde_pp_at_10_universes=0.310; mde_pp_other_scenarios={"plan_defaults":0.226,"0.6_path_level":0.666,"0.6_path_level_with... | MDE 0.327 pp/month > 0.30: add the next 2 baskets in maximin order (decided before any held-out call; with 10 universes the MDE is 0.310) |

Primary 0.6 variant (gates.md 0.6, from 0.1's verdict on run1): `0.6_regimes`.

Decisions that differ between variants of a check (flagged as gates.md 0.6 requires):

| check | variant | rule | decision (base) | decision (variant) |
|---|---|---|---|---|
| 0.6_regimes | 0.6_regimes_excl_run1 | Placebo | switch primary inference to month-block permutation | keep the wild cluster bootstrap as primary inference |
| 0.6_regimes | 0.6_regimes_excl_run1 | Position bias | disclose it as the run-1 effect | no canonical-order run (label seed 0) among the runs analysed |
| 0.6_regimes | 0.6_regimes_lag1 | Placebo | switch primary inference to month-block permutation | keep the wild cluster bootstrap as primary inference |

---

## 0.1_integrity: Run integrity (dirty-tree patches, commits, asset order)

**Rule (gates.md).** Run code means ace_harness/agents.py, memory.py, governance.py, autogov_v2.py, harnesses.py, risk_harness.py, market.py, engine_monthly.py, and any ReAct/*.py file. If a git_diff patch of any job of a run touches a run-code file, exclude that run from all 2024 inference. For run 1 this means runs 2-3 become the reported 2024 numbers. If a run's patches touch no run-code file, keep the run, flag it as run on a dirty tree, and show the runs-2-3 results alongside. If a run's manifests record git_dirty = true but no patch was saved, this rule cannot be applied to that run: read it by hand before it is used.

**Decision.** Keep run1, flagged as run on a dirty tree (its patch touches no run code), and show the run2, run3 results alongside; run1's patches also touch, to read by hand: run_run1_refresh.sh.

| run | seed | order | patches | files touched | run code touched | git_dirty | verdict |
|---|---|---|---|---|---|---|---|
| run1 | 0 | canonical | 2 | run_run1_refresh.sh | none | True:42 | keep_flagged |
| run2 | 2 | shuffled | 0 | - | none | False:42 | clean |
| run3 | 3 | shuffled | 0 | - | none | False:42 | clean |

Patch run1/git_diff_4674403.patch (1 file(s)):
- `run_run1_refresh.sh` [other], 2 changed line(s): `-#SBATCH --time=72:00:00; +#SBATCH --time=24:00:00`
Patch run1/git_diff_4674404.patch (1 file(s)):
- `run_run1_refresh.sh` [other], 2 changed line(s): `-#SBATCH --time=72:00:00; +#SBATCH --time=24:00:00`
run1 manifests by job: 4674404: 42/42 dirty (patch saved)

| run | RUN_CONFIG commit | manifest git_sha:n | commits agree | ace/react cells | jobs:n | price sha256 ok/listed |
|---|---|---|---|---|---|---|
| run1 | d97b20e0b5 | d97b20e0b5:42 | yes | 42/18 | 4674404:42 | 220/220 |
| run2 | 75cfb62cd4 | 75cfb62cd4:42 | yes | 42/18 | 5486708:42 | 220/220 |
| run3 | 75cfb62cd4 | 75cfb62cd4:42 | yes | 42/18 | 5486710:42 | 220/220 |

Label positions (first three labels, reference run run1):
| universe | run1 A B C | run2 A B C | run3 A B C |
|---|---|---|---|
| tech18 | - | TXN NFLX QCOM | PEP QCOM AMZN |
| mag7 | - | GOOGL AAPL AMZN | MSFT GOOGL AAPL |
| balanced15 | - | AAPL MSFT AMZN | XOM NVDA HD |
| sp30 | - | JNJ ABBV HD | BKNG QCOM GOOGL |
| diversified40 | - | ADBE BAC WMT | NVDA PEP AMAT |
| volatile25 | - | QCOM TSLA MRNA | AVGO NFLX SPOT |

---

## 0.2_fallbacks: Fallback audit (REACT/QWEN equal weight, HARNESS = H(EW), ace parse failures)

**Rule (gates.md).** If REACT is equal weight in at least 90% of its rebalance months, relabel the row "REACT (parse fallback = EW)" and report EW in its place. If the HARNESS fallback share is above 20%, describe the HARNESS row as partly H(EW) and make BASE the primary comparison row. HARNESS stays in the table. QWEN equal-weight months, critic replies with parse_ok = false, Solver equal-weight fallbacks, and truncated or unparsed replies by role are reported with no decision attached.

**Decision.** REACT is equal weight in 197/198 months (99.5% >= 90%): relabel the row "REACT (parse fallback = EW)" and report EW in its place; HARNESS equals H(EW) within 0.5 pp in 1/198 months (0.5% <= 20%): HARNESS stays the comparison row.

ReAct cells (pooled over runs and universes):

| row | test | cells | months | share |
|---|---|---|---|---|
| REACT | exactly EW | 18 | 197/198 | 99.5% |
| QWEN | exactly EW | 18 | 6/198 | 3.0% |
| HARNESS | H(EW) within 0.5 pp L1 | 18 | 1/198 | 0.5% |

By universe (fallback months / months):

| universe | REACT EW | QWEN EW | HARNESS H(EW) |
|---|---|---|---|
| tech18 | 33/33 | 1/33 | 0/33 |
| mag7 | 32/33 | 0/33 | 0/33 |
| balanced15 | 33/33 | 0/33 | 1/33 |
| sp30 | 33/33 | 0/33 | 0/33 |
| diversified40 | 33/33 | 0/33 | 0/33 |
| volatile25 | 33/33 | 5/33 | 0/33 |

H(EW) for HARNESS computed on price source: yesharnessgpt.

ace cells (critic parse failures, Solver equal-weight fallbacks, replies by role):

| system | cells | decisions | critic parse_ok=false / reviews | EW proposals | decisions with an EW proposal | role calls/truncated/unparsed |
|---|---|---|---|---|---|---|
| HARNESS+MEMORY | 18 | 198 | 0/0 | 0/198 | 0 | solver 599/5/0, reflector 180/0/0, consolidator 180/0/2 |
| HARNESS+DEBATER | 18 | 198 | 0/594 | 0/594 | 0 | solver 1745/0/0, debater 594/0/0 |
| DUAL | 18 | 198 | 0/589 | 0/589 | 0 | solver 1768/1/0, debater 589/0/0, consolidator 378/0/1, reflector 180/0/0 |
| ADAP | 18 | 198 | 0/396 | 3/594 | 2 | solver 1752/0/0, debater 396/0/0, reflector 180/0/0, consolidator 180/0/1 |
| REMO | 18 | 198 | 1/590 | 0/590 | 0 | solver 1770/2/0, debater 590/0/0, reflector 180/0/0, consolidator 184/0/2 |
| AUTOGOV | 18 | 198 | 1/590 | 0/590 | 0 | solver 1770/2/0, debater 590/0/0, reflector 180/0/0, consolidator 180/0/3 |
| DEBATER+STOP | 18 | 198 | 0/396 | 1/594 | 1 | solver 1745/0/0, debater 396/0/0 |

An exactly-EW Solver proposal is the equal_weight fallback or a genuine 100/N answer; the logs cannot tell them apart.

---

## 0.3_determinism: Determinism of logically identical pairs

**Rule (gates.md).** If no pair shows an identical-history divergence (identical request histories reproduce, and every divergence starts only after the inputs or the histories differ), attribute the noise floor to request history under prefix caching: every new run uses --no-enable-prefix-caching, and a 2-cell bit-identical pilot (rule stage1_pilot) must pass before any campaign. If any pair shows an identical-history divergence, identical histories also diverge: add a duplicate BASE cell (same asset order) to every study and report its gap as the noise floor.

**Decision.** 22 comparison(s) show an identical-history divergence (run1/mag7/debater-debater_stop, run1/balanced15/debater-debater_stop, run1/sp30/debater-debater_stop, run1/diversified40/debater-debater_stop ...; history_dependent 7, identical_history 22, none 24, undetermined 1): identical histories also diverge. Add a duplicate BASE cell (same asset order) to every study and report its gap as the noise floor.

| pair | run | universes | months | first divergence (month no.) | universes with no round-1 divergence | first-divergence class |
|---|---|---|---|---|---|---|
| debater-debater_stop | run1 | 6 | 66 | 1-2 | 0 | history_dependent 1, identical_history 5 |
| debater-debater_stop | run2 | 6 | 66 | 1-6 | 2 | history_dependent 3, identical_history 2, none 1 |
| debater-debater_stop | run3 | 6 | 66 | 1-3 | 0 | history_dependent 3, identical_history 3 |
| remo-autogov | run1 | 6 | 66 | 1-3 | 2 | identical_history 5, undetermined 1 |
| remo-autogov | run2 | 6 | 66 | 2-2 | 4 | identical_history 2, none 4 |
| remo-autogov | run3 | 6 | 66 | 1-2 | 2 | identical_history 5, none 1 |
| adap-debater_stop | run1 | 6 | 28 | - | 6 | none 6 |
| adap-debater_stop | run2 | 6 | 33 | - | 6 | none 6 |
| adap-debater_stop | run3 | 6 | 31 | - | 6 | none 6 |

First divergence per level (first 12 comparisons in order):

| cell | pair | months | round 1 | all rounds | executed | histories differ from | request log |
|---|---|---|---|---|---|---|---|
| run1/tech18 | debater-debater_stop | 11 | 2024-04-01 proposal r1 (explained) | 2024-03-01 review r2 (history_dependent) | 2024-03-01 executed (history_dependent) | 2024-02-01 | - |
| run1/mag7 | debater-debater_stop | 11 | 2024-02-01 proposal r1 (identical_history) | 2024-02-01 proposal r1 (identical_history) | 2024-02-01 executed (identical_history) | 2024-02-01 | - |
| run1/balanced15 | debater-debater_stop | 11 | 2024-02-01 proposal r1 (identical_history) | 2024-02-01 proposal r1 (identical_history) | 2024-02-01 executed (identical_history) | 2024-02-01 | - |
| run1/sp30 | debater-debater_stop | 11 | 2024-06-03 proposal r1 (explained) | 2024-02-01 review r1 (identical_history) | 2024-05-01 executed (history_dependent) | 2024-02-01 | - |
| run1/diversified40 | debater-debater_stop | 11 | 2024-05-01 proposal r1 (explained) | 2024-02-01 review r1 (identical_history) | 2024-04-01 executed (history_dependent) | 2024-02-01 | - |
| run1/volatile25 | debater-debater_stop | 11 | 2024-07-01 proposal r1 (explained) | 2024-02-01 review r1 (identical_history) | 2024-06-03 executed (history_dependent) | 2024-02-01 | - |
| run2/tech18 | debater-debater_stop | 11 | none | none | none | 2024-02-01 | - |
| run2/mag7 | debater-debater_stop | 11 | 2024-04-01 proposal r1 (explained) | 2024-03-01 proposal r2 (history_dependent) | 2024-03-01 executed (history_dependent) | 2024-02-01 | - |
| run2/balanced15 | debater-debater_stop | 11 | 2024-02-01 proposal r1 (identical_history) | 2024-02-01 proposal r1 (identical_history) | 2024-02-01 executed (identical_history) | 2024-02-01 | - |
| run2/sp30 | debater-debater_stop | 11 | 2024-07-01 proposal r1 (explained) | 2024-04-01 review r2 (history_dependent) | 2024-06-03 executed (history_dependent) | 2024-02-01 | - |
| run2/diversified40 | debater-debater_stop | 11 | none | 2024-02-01 review r2 (identical_history) | none | 2024-02-01 | - |
| run2/volatile25 | debater-debater_stop | 11 | 2024-08-01 proposal r1 (explained) | 2024-07-01 review r2 (history_dependent) | 2024-07-01 executed (history_dependent) | 2024-02-01 | - |
(42 more comparisons in the JSON.)

Identical inputs with different outputs:
- run1/tech18 debater-debater_stop: history_dependent at 2024-03-01 review r2 (source: decision log)
- run1/mag7 debater-debater_stop: identical_history at 2024-02-01 proposal r1 (source: decision log)
- run1/balanced15 debater-debater_stop: identical_history at 2024-02-01 proposal r1 (source: decision log)
- run1/sp30 debater-debater_stop: identical_history at 2024-02-01 review r1 (source: decision log)
- run1/diversified40 debater-debater_stop: identical_history at 2024-02-01 review r1 (source: decision log)
- run1/volatile25 debater-debater_stop: identical_history at 2024-02-01 review r1 (source: decision log)

Jobs: run1: job 4674404 on agc10 (vllm==0.25.1); run2: job 5486708 on agc08 (vllm==0.25.1); run3: job 5486710 on agc01 (vllm==0.25.1)
- vLLM log, job 4674404: version ?, enable_prefix_caching=True (run1_refresh_4674404.out)
- vLLM log, job 5486708: version ?, enable_prefix_caching=True (run1_refresh_5486708.out)
- vLLM log, job 5486710: version ?, enable_prefix_caching=True (run1_refresh_5486710.out)

---

## 0.4_ladder: No-LLM ladder and harness-strength sweep

**Rule (gates.md).** If HARNESS-R minus H(EW) has a month-clustered 95% CI containing 0 in at least 4 of the 6 universes, frame HARNESS as "a rule-based strategy plus an LLM increment", and use value added over H(EW) and over BASE as the yardstick. If memory proposals underperform their twins' proposals at every lambda in {0, 0.25, 0.5, 0.75, 1}, with the exposure stages on and off, the harness is not the cause of the memory gap: report that. If they underperform only at lambda = 1, report "substitution" as a finding. Live runs keep the harness unchanged either way.

**Decision.** Framing: frame HARNESS as "a rule-based strategy plus an LLM increment"; value added over H(EW) and BASE is the yardstick. Sweep: memory proposals underperform their twins at every lambda with the exposure stages on and off: the harness is not the cause of the memory gap. Live runs keep the harness unchanged. Integrity: H(p_final) equals the executed return in every ace decision (1386 of 1386). Alongside, without run1 (runs run2, run3, shown alongside as gates.md 0.1 requires): the same decisions.

Units: pp per month, net of 15 bps on turnover, at each cell's own state. 95% CIs are month-clustered wild bootstrap intervals.
Runs: run1, run2, run3 (0.1 verdicts from 0.1_integrity.json; run1 keep_flagged, run2 clean, run3 clean). Alongside without run1: same decisions.
Integrity: H(p_final) equals the executed return in every ace decision (1386 of 1386; tolerance 1e-9; max diff 0.000000000000; cached harness = ConvictionHarness: True).

### HARNESS - H(EW) at HARNESS's state (gate; 6 of 6 CIs contain 0)
| universe | mean | 95% CI | contains 0 |
|---|---|---|---|
| tech18 | 0.70 | [-0.88, 2.30] | True |
| mag7 | 0.26 | [-0.91, 1.44] | True |
| balanced15 | 0.71 | [-0.95, 2.39] | True |
| sp30 | 0.39 | [-1.62, 2.44] | True |
| diversified40 | 0.81 | [-1.29, 2.96] | True |
| volatile25 | 1.71 | [-0.48, 3.88] | True |

### Increments, pooled over universes and runs
| system | OVERLAY | SELECTION | DEBATE | n |
|---|---|---|---|---|
| HARNESS | 0.27 [-0.30, 0.85] | 0.76 [-0.76, 2.33] | 0 (no debate) | 198 |
| HARNESS+MEMORY | 0.27 [-0.30, 0.85] | 0.39 [-0.91, 1.70] | 0 (no debate) | 198 |
| HARNESS+DEBATER | 0.27 [-0.30, 0.85] | 0.57 [-0.87, 2.04] | 0.33 [-0.08, 0.74] | 198 |
| DUAL | 0.27 [-0.30, 0.85] | 0.43 [-1.11, 1.99] | -0.04 [-0.39, 0.29] | 198 |
| ADAP | 0.27 [-0.30, 0.85] | 0.53 [-0.87, 1.98] | 0.01 [-0.41, 0.44] | 198 |
| REMO | 0.27 [-0.30, 0.85] | 0.32 [-1.15, 1.77] | 0.04 [-0.34, 0.43] | 198 |
| AUTOGOV | 0.27 [-0.30, 0.85] | 0.27 [-0.97, 1.52] | 0.05 [-0.31, 0.41] | 198 |
| DEBATER+STOP | 0.27 [-0.30, 0.85] | 0.51 [-0.86, 1.93] | 0.06 [-0.29, 0.43] | 198 |

### Sweep: memory minus twin, final proposals, exposure on (path level, own states)
| pair | lam=0 | lam=0.25 | lam=0.5 | lam=0.75 | lam=1 |
|---|---|---|---|---|---|
| memory-harness | -0.41 | -0.40 | -0.39 | -0.39 | -0.38 |
| dual-debater | -0.55 | -0.51 | -0.51 | -0.52 | -0.52 |
| remo-debater | -0.58 | -0.54 | -0.54 | -0.55 | -0.54 |
| autogov-debater | -0.55 | -0.53 | -0.55 | -0.57 | -0.58 |
| adap-debater_stop | -0.04 | -0.02 | -0.03 | -0.03 | -0.03 |
| pooled (first twin) | -0.43 | -0.40 | -0.40 | -0.41 | -0.41 |
| pooled, exposure off | -0.53 | -0.52 | -0.54 | -0.54 | -0.54 |
Gate pools memory-harness, dual-debater, remo-debater, autogov-debater, adap-debater_stop; with logged twins only (dual-debater, remo-debater, autogov-debater, adap-debater_stop) memory is below at every setting: True.

### Path level: total return %, mean over runs (EW, H(EW) on the ace snapshot)
| universe | EW | H(EW) | QWEN | REACT | HARNESS | HARNESS+MEMORY | HARNESS+DEBATER | DUAL | ADAP | REMO | AUTOGOV | DEBATER+STOP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tech18 | 37.1 | 40.8 | 36.4 | 37.1 | 49.1 | 38.8 | 46.6 | 44.3 | 46.0 | 40.4 | 40.4 | 45.9 |
| mag7 | 64.4 | 71.1 | 49.2 | 64.4 | 73.8 | 65.1 | 72.2 | 70.2 | 64.7 | 58.7 | 55.6 | 65.8 |
| balanced15 | 34.8 | 36.2 | 33.5 | 34.8 | 44.4 | 38.4 | 43.5 | 32.9 | 38.2 | 39.6 | 34.4 | 41.4 |
| sp30 | 33.9 | 35.8 | 32.7 | 33.9 | 38.3 | 37.7 | 40.7 | 38.6 | 47.3 | 36.2 | 39.0 | 43.9 |
| diversified40 | 27.0 | 28.6 | 24.6 | 27.0 | 37.1 | 28.2 | 43.4 | 22.6 | 28.9 | 37.1 | 39.9 | 41.5 |
| volatile25 | 35.7 | 41.9 | 29.8 | 35.7 | 66.0 | 67.2 | 70.5 | 62.2 | 61.1 | 54.9 | 54.7 | 48.9 |

HARNESS pre-overlay reconstruction: 198 decisions, cash level identified in 1%, shape within 0.5pp of EW in 1%, max reproduction error 0.000007 pp.

---

## 0.5_memory: Memory mechanism: gap decomposition, exposure, placebo, critic, truncation, confirmation

**Rule (gates.md).** If exposure accounts for more than 50% of the memory gap (memory system minus its twin, split into exposure, selection and cost), describe memory's loss as mainly de-risking; otherwise describe it as selection. If ADAP's confirmation rate correlates with the graded month's EW return at r > 0.3 with a month-clustered p < 0.05, report it as the real-data evidence that motivates Study 2. If any arm has more than 1% truncated Solver replies (Solver truncated replies over Solver calls in the token sidecars, pooled over the arm's cells), raise the Solver's max_tokens uniformly for every arm in new runs.

**Decision.** Decomposition: describe memory's loss as selection (exposure share <= 50%). Confirmation: do not report it as motivating evidence (r <= 0.3 or month-block p >= 0.05). Truncation: keep the Solver's max_tokens (no arm above 1%). Alongside, without run1 (runs run2, run3, shown alongside as gates.md 0.1 requires): the same decisions.

Units: pp per month, path level (each system at its own states), 95% CIs month-clustered.
Runs: run1, run2, run3 (0.1 verdicts from 0.1_integrity.json; run1 keep_flagged, run2 clean, run3 clean). Alongside without run1: same decisions.

### (i) Memory gap = exposure + selection + cost
| pair | gap [CI] | exposure | selection | cost | exposure share | n |
|---|---|---|---|---|---|---|
| memory-harness | -0.38 [-1.11, 0.35] | -0.13 | -0.22 | -0.02 | 0.35 | 198 |
| dual-debater | -0.52 [-0.94, -0.11] | 0.06 | -0.57 | -0.01 | -0.11 | 198 |
| remo-debater | -0.54 [-0.95, -0.15] | 0.10 | -0.63 | -0.01 | -0.18 | 198 |
| autogov-debater | -0.58 [-1.12, -0.05] | 0.27 | -0.84 | -0.01 | -0.47 | 198 |
| adap-debater_stop | -0.03 [-0.31, 0.24] | -0.00 | -0.03 | 0.00 | 0.01 | 198 |
Pooled (adap-debater_stop, autogov-debater, dual-debater, memory-harness, remo-debater): exposure share -0.14, selection 1.12, cost 0.03.

### (ii) ADAP first exposure (18 cells, 3 never visible)
ADAP - DEBATER+STOP before: 0.00 [0.00, 0.00]; after: -0.06 [-0.56, 0.43].
After minus before: -0.06 [-0.56, 0.43], p = 0.876.
Cells with identical executed weights before first exposure: 18 of 18.

### (iii) Month-1 placebo (n = universes x runs, one month)
| comparison | n | mean L1 pp | identical | return diff pp [CI] |
|---|---|---|---|---|
| memory-debater | 18 | 10.91 | 0 | -0.19 [-0.48, 0.10] |
| reference debater-debater_stop | 18 | 1.39 | 13 | 0.05 [-0.00, 0.10] |

### (iv) Critic (directions over parsed replies; citations in the logged feedback text)
| system | reviews | accepts | accept % | parse fail | lessons/review | cites id % | cites threshold % | cites value % | directions % |
|---|---|---|---|---|---|---|---|---|---|
| HARNESS+DEBATER | 594 | 0 | 0.0 | 0 | 2.22 | 0 | 12 | 64 | decr 26, incr 74 |
| DEBATER+STOP | 396 | 0 | 0.0 | 0 | 2.20 | 0 | 12 | 57 | decr 24, incr 76 |
| DUAL | 589 | 4 | 0.7 | 0 | 1.82 | 5 | 34 | 66 | decr 26, incr 73, well 1 |
| REMO | 590 | 4 | 0.7 | 1 | 1.85 | 2 | 31 | 61 | decr 30, incr 69, well 1 |
| AUTOGOV | 590 | 3 | 0.5 | 1 | 1.86 | 3 | 32 | 66 | decr 37, incr 63, well 1 |
| ADAP | 396 | 0 | 0.0 | 0 | 2.04 | 0 | 13 | 61 | decr 28, incr 72 |
Feedback text read: feedback (first 300 characters); up to 12% of a system's reviews are exactly 300 characters (possibly cut).
Fisher: accepts 11/1859 when the critic saw memory vs 0/1296 without; p = 0.0039.

### (v) Solver truncations
| system | solver calls | truncated | rate % |
|---|---|---|---|
| HARNESS+MEMORY | 599 | 5 | 0.83 |
| HARNESS+DEBATER | 1745 | 0 | 0.00 |
| DUAL | 1768 | 1 | 0.06 |
| ADAP | 1752 | 0 | 0.00 |
| REMO | 1770 | 2 | 0.11 |
| AUTOGOV | 1770 | 2 | 0.11 |
| DEBATER+STOP | 1745 | 0 | 0.00 |

### (vi) ADAP confirmation rate vs graded month's EW return
n = 178; Spearman r = 0.132, month-block p = 0.2341 (10 months); mean rate up months 0.42, down months 0.29.

---

## 0.5b_lesson_backtest: Per-bullet backtest of the final playbooks, pre-sample and in-sample

**Rule (gates.md).** If at least 30% of the final playbook bullets show positive excess return with t > 2 both pre-sample (before 2024) and in 2024, the "no new information" diagnosis is wrong: the paper shifts emphasis to retrieval and governance and says so. Otherwise the diagnosis stands.

**Decision.** keep the "no new information" diagnosis (fewer than 30% of bullets pass in both windows). Alongside, without run1 (runs run2, run3, shown alongside as gates.md 0.1 requires): the same decisions.

Runs: run1, run2, run3 (0.1 verdicts from 0.1_integrity.json; run1 keep_flagged, run2 clean, run3 clean). Alongside without run1: same decisions.
Bullets in the gate: 546; parsed into rules: 224 (41%); backtested: 224.
Pass in both windows (t > 2): 0 = 0.0% of all bullets, 0.0% of parsed bullets.
Backtested bullets by pre-sample months with a contrast: <3: 127, 3-5: 72, >=6: 25. Among the 24 with at least 6 months in both windows, 0.0% pass both (sensitivity, not the rule).
Distinct (universe, rule) pairs: 191, of which 0 pass in both windows.

### Pooled over backtested bullets (signed excess, pp per month)
| window | bullets | mean of means | share t > 2 |
|---|---|---|---|
| pre | 185 | -0.35 | 3.6% |
| in | 210 | -0.26 | 2.2% |

### By system
| system | bullets | in gate | parsed | pass both |
|---|---|---|---|---|
| HARNESS+MEMORY | 96 | 96 | 41 | 0 |
| DUAL | 104 | 104 | 43 | 0 |
| ADAP | 148 | 148 | 68 | 0 |
| REMO | 97 | 97 | 30 | 0 |
| AUTOGOV | 101 | 101 | 42 | 0 |

### Top bullets by in-sample t (first 8)
| cell | id | pre n | pre mean | pre t | in mean | in t | text |
|---|---|---|---|---|---|---|---|
| run2/volatile25/adap | ris-00013 | 1 | -2.09 | - | 4.89 | 7.66 | Reduce allocation when an asset has 1M-Mom < -5% and 1M-Vol  |
| run2/balanced15/memory | ris-00016 | 5 | 0.12 | 0.06 | 5.02 | 2.48 | Assets with 1M-Mom < -5% and 1M-Vol < 20% should be allocate |
| run3/volatile25/remo | ris-00003 | 9 | -6.49 | -2.27 | 4.52 | 2.30 | Avoid assets with 1M-Mom < -5% and 1M-Vol > 30%. |
| run3/balanced15/adap | str-00016 | 3 | -2.14 | -1.02 | 1.71 | 2.26 | Cap allocation to any asset with 1M-Mom between -5% and 0% a |
| run1/balanced15/adap | ris-00012 | 5 | -1.97 | -1.21 | 1.56 | 2.02 | Decrease allocation for assets with negative 1M-Mom, especia |
| run2/volatile25/remo | ris-00005 | 3 | 8.97 | 1.88 | 5.21 | 1.83 | For assets with 1M-Mom < -5% and 6M-Mom < -10%, reduce the a |
| run2/volatile25/autogov | ris-00005 | 3 | 8.97 | 1.88 | 5.21 | 1.83 | For assets with 1M-Mom < -5% and 6M-Mom < -10%, reduce the a |
| run2/volatile25/dual | ris-00004 | 1 | 7.08 | - | 5.72 | 1.69 | Reduce allocation to less than 5% for assets with 1M-Mom < - |

### Unparsed bullets (reasons)
- no action direction: 90
- exception clause: 87
- threshold on an unsupported quantity: 50
- condition on a non-screener metric: 45
- screener field without a readable threshold: 24
- negated action: 13
- both directions: 5
- no screener condition: 5
- negated condition: 2
- SMA length without an SMA: 1
  - run1/tech18/memory [str-00006] If an asset's 1M-Mom is between -10% and 0% and 6M-Mom is positive, co (no action direction)
  - run1/tech18/memory [str-00007] If an asset's price is above its 200d-SMA and 1M-Mom is positive, cons (condition on a non-screener metric (strong momentum))
  - run1/tech18/memory [str-00009] Consider increasing allocation to assets with 1M-Mom > 5%, 6M-Mom > 10 (condition on a non-screener metric (strong momentum))
  - run1/tech18/memory [con-00001] When an asset's 1M-Mom is greater than 20% and 6M-Mom is positive, con (condition on a non-screener metric (strong momentum))
  - run1/tech18/memory [ris-00002] Assets with 1M-Mom < -10% and 6M-Mom < -20% should be allocated minima (threshold on an unsupported quantity (ed minimally (e.g., less than 5))

---

## 0.6_regimes: Decision-level pairs, regime features, noise components, position bias

**Rule (gates.md).** If the placebo rejection rate (the placebo pair, nominal 5% test) is above 10%, switch primary inference to month-block permutation. The moderator for S4 is fixed now as PERSIST3, with sign (+). The sign changes only if 2024 shows the opposite sign with abs(t) > 2 while the placebo pair is null, and that change is disclosed. If canonical order favours early labels (the position-bias test rejects at 5%), disclose it as the run-1 effect.

**Decision.** Placebo: placebo rejection rate 14% > 10%: switch primary inference to month-block permutation. PERSIST3: the PERSIST3 sign stays (+). Position bias: canonical order favours early labels (test rejects at 5%): disclose it as the run-1 effect.

Runs: run1, run2, run3; features through t. Pairs are path level (each system at its own states). Primary inference: month-block permutation.

### Universe profiles (2023 formation window, means)
| universe | n | DISP | PERSIST3 | CORR63 | UVOL21 | VOLSHOCK | TREND | BREADTH |
|---|---|---|---|---|---|---|---|---|
| tech18 | 11 | 7.14 | -0.06 | 0.37 | 20.18 | 0.84 | 12.69 | 0.81 |
| mag7 | 11 | 8.28 | -0.07 | 0.46 | 25.21 | 0.83 | 19.28 | 0.94 |
| balanced15 | 11 | 6.52 | -0.03 | 0.20 | 12.89 | 0.81 | 8.36 | 0.72 |
| sp30 | 11 | 7.21 | -0.18 | 0.24 | 14.69 | 0.85 | 9.13 | 0.75 |
| diversified40 | 11 | 7.11 | -0.08 | 0.22 | 12.94 | 0.84 | 6.94 | 0.68 |
| volatile25 | 11 | 10.44 | -0.08 | 0.22 | 19.80 | 0.86 | 12.05 | 0.74 |

### Pairs: mean d (pp/month) and one-feature slopes (pp per SD; exploratory, unadjusted: * p < 0.05 by the primary method, 49 slope tests; BH q values in the JSON; only the PERSIST3 sign check is confirmatory)
| pair | n | mean [CI] | DISP | PERSIST3 | CORR63 | UVOL21 | VOLSHOCK | TREND | BREADTH |
|---|---|---|---|---|---|---|---|---|---|
| memory-harness | 198 | -0.38 [-1.11, 0.36] | 0.20 | -0.26 | 0.02 | -0.01 | -0.09 | 0.02 | -0.14 |
| dual-debater | 198 | -0.52 [-0.94, -0.08] | 0.24 | 0.13 | 0.24 | 0.16 | -0.17 | 0.21 | 0.07 |
| remo-debater | 198 | -0.54 [-0.94, -0.14] | 0.04 | -0.03 | -0.16 | -0.24 | -0.16 | 0.18 | 0.21 |
| autogov-debater | 198 | -0.58 [-1.11, -0.03] | 0.23 | -0.20 | -0.22* | -0.26 | -0.16 | 0.26 | 0.30 |
| adap-debater_stop | 198 | -0.03 [-0.30, 0.24] | 0.10 | -0.06 | 0.19 | 0.22 | -0.02 | -0.04 | -0.27 |
| debater-debater_stop | 198 | 0.32 [-0.02, 0.68] | -0.10 | 0.06 | 0.23 | 0.17* | -0.03 | -0.41 | -0.60 |
| memory pooled | 990 | -0.41 [-0.84, 0.03] | 0.16 | -0.09 | 0.01 | -0.03 | -0.12 | 0.12 | 0.03 |

### Noise components (SD, pp/month; method of moments)
| pair | n | month | universe | run | run:universe | residual | total |
|---|---|---|---|---|---|---|---|
| memory-harness | 198 | 1.07 | 0.00 | 0.00 | 0.00 | 2.16 | 2.38 |
| dual-debater | 198 | 0.00 | 0.37 | 0.00 | 0.00 | 2.70 | 2.68 |
| remo-debater | 198 | 0.24 | 0.00 | 0.00 | 0.19 | 2.40 | 2.39 |
| autogov-debater | 198 | 0.62 | 0.27 | 0.00 | 0.00 | 2.66 | 2.66 |
| adap-debater_stop | 198 | 0.00 | 0.47 | 0.00 | 0.00 | 2.07 | 2.08 |
| debater-debater_stop | 198 | 0.35 | 0.49 | 0.00 | 0.00 | 2.38 | 2.40 |
| memory pooled | - | not computed for stacked pairs (several pairs share a run x universe x month cell) |  |  |  |  |  |
MDE for H1 with memory-harness's path-level components (8 universes, 408 decisions): 0.666 pp/month; with stream and universe terms 0.666. The gate is applied in power.json.

### Position bias (canonical run run1)
| weights | slope (first to last label) | 95% CI | p | n |
|---|---|---|---|---|
| executed, all harness-based systems (pp) | -1.72 | [-2.15, -1.27] | 0.001 | 11880 |
| executed, relative to EW weight | -0.35 | [-0.47, -0.23] | 0.001 | 11880 |
| pre-harness, ace systems (pp) | -1.85 | [-2.50, -1.17] | 0.001 | 10395 |
NVDA: {'mag7': {'canonical_index': 2, 'label': 'ASSET_C', 'mean_dev_pp': 4.6083981590909096}, 'sp30': {'canonical_index': 2, 'label': 'ASSET_C', 'mean_dev_pp': 3.3309720795454543}, 'tech18': {'canonical_index': 2, 'label': 'ASSET_C', 'mean_dev_pp': 2.8655498579545458}, 'volatile25': {'canonical_index': 0, 'label': 'ASSET_A', 'mean_dev_pp': 2.2739155170454546}, 'balanced15': {'canonical_index': 2, 'label': 'ASSET_C', 'mean_dev_pp': 1.1530856988636364}, 'diversified40': {'canonical_index': 2, 'label': 'ASSET_C', 'mean_dev_pp': -1.695284443181818}}

---

## 0.6_regimes_excl_run1: Decision-level pairs, regime features, noise components, position bias (excluding run1)

**Rule (gates.md).** If the placebo rejection rate (the placebo pair, nominal 5% test) is above 10%, switch primary inference to month-block permutation. The moderator for S4 is fixed now as PERSIST3, with sign (+). The sign changes only if 2024 shows the opposite sign with abs(t) > 2 while the placebo pair is null, and that change is disclosed. If canonical order favours early labels (the position-bias test rejects at 5%), disclose it as the run-1 effect.

**Decision.** Placebo: placebo rejection rate 0% <= 10%: keep the wild cluster bootstrap as primary inference. PERSIST3: the PERSIST3 sign stays (+). Position bias: not applicable: no canonical-order run (label seed 0) among the runs analysed.

Runs: run2, run3; features through t. Pairs are path level (each system at its own states). Primary inference: wild cluster bootstrap.

### Universe profiles (2023 formation window, means)
| universe | n | DISP | PERSIST3 | CORR63 | UVOL21 | VOLSHOCK | TREND | BREADTH |
|---|---|---|---|---|---|---|---|---|
| tech18 | 11 | 7.14 | -0.06 | 0.37 | 20.18 | 0.84 | 12.69 | 0.81 |
| mag7 | 11 | 8.28 | -0.07 | 0.46 | 25.21 | 0.83 | 19.28 | 0.94 |
| balanced15 | 11 | 6.52 | -0.03 | 0.20 | 12.89 | 0.81 | 8.36 | 0.72 |
| sp30 | 11 | 7.21 | -0.18 | 0.24 | 14.69 | 0.85 | 9.13 | 0.75 |
| diversified40 | 11 | 7.11 | -0.08 | 0.22 | 12.94 | 0.84 | 6.94 | 0.68 |
| volatile25 | 11 | 10.44 | -0.08 | 0.22 | 19.80 | 0.86 | 12.05 | 0.74 |

### Pairs: mean d (pp/month) and one-feature slopes (pp per SD; exploratory, unadjusted: * p < 0.05 by the primary method, 49 slope tests; BH q values in the JSON; only the PERSIST3 sign check is confirmatory)
| pair | n | mean [CI] | DISP | PERSIST3 | CORR63 | UVOL21 | VOLSHOCK | TREND | BREADTH |
|---|---|---|---|---|---|---|---|---|---|
| memory-harness | 132 | -0.51 [-1.27, 0.25] | 0.20 | -0.29 | 0.05 | 0.05 | -0.03 | 0.09 | -0.04 |
| dual-debater | 132 | -0.58 [-1.24, 0.09] | 0.33 | 0.15 | 0.36 | 0.14 | -0.37 | 0.29 | -0.05 |
| remo-debater | 132 | -0.61 [-1.13, -0.10] | 0.12 | -0.11 | -0.08 | -0.17 | -0.14 | 0.16 | 0.09 |
| autogov-debater | 132 | -0.56 [-1.25, 0.11] | 0.37 | -0.28 | -0.12 | -0.22 | -0.26 | 0.24 | 0.15 |
| adap-debater_stop | 132 | -0.14 [-0.52, 0.24] | 0.11 | -0.18 | 0.30 | 0.25 | -0.01 | 0.10 | -0.09 |
| debater-debater_stop | 132 | 0.28 [-0.10, 0.65] | -0.20 | -0.01 | 0.32 | 0.28 | 0.09 | -0.44 | -0.53 |
| memory pooled | 660 | -0.48 [-1.00, 0.04] | 0.23 | -0.14 | 0.10 | 0.01 | -0.16 | 0.18 | 0.01 |

### Noise components (SD, pp/month; method of moments)
| pair | n | month | universe | run | run:universe | residual | total |
|---|---|---|---|---|---|---|---|
| memory-harness | 132 | 1.03 | 0.11 | 0.00 | 0.00 | 2.30 | 2.44 |
| dual-debater | 132 | 0.49 | 0.40 | 0.00 | 0.00 | 2.84 | 2.87 |
| remo-debater | 132 | 0.32 | 0.05 | 0.00 | 0.00 | 2.55 | 2.51 |
| autogov-debater | 132 | 0.89 | 0.00 | 0.00 | 0.00 | 2.75 | 2.79 |
| adap-debater_stop | 132 | 0.34 | 0.55 | 0.00 | 0.00 | 2.08 | 2.14 |
| debater-debater_stop | 132 | 0.00 | 0.60 | 0.00 | 0.00 | 2.35 | 2.33 |
| memory pooled | - | not computed for stacked pairs (several pairs share a run x universe x month cell) |  |  |  |  |  |
MDE for H1 with memory-harness's path-level components (8 universes, 408 decisions): 0.654 pp/month; with stream and universe terms 0.661. The gate is applied in power.json.

### Position bias (canonical run -)
no canonical-order run (label seed 0) among the runs analysed

---

## 0.6_regimes_lag1: Decision-level pairs, regime features, noise components, position bias (features at info lag 1)

**Rule (gates.md).** If the placebo rejection rate (the placebo pair, nominal 5% test) is above 10%, switch primary inference to month-block permutation. The moderator for S4 is fixed now as PERSIST3, with sign (+). The sign changes only if 2024 shows the opposite sign with abs(t) > 2 while the placebo pair is null, and that change is disclosed. If canonical order favours early labels (the position-bias test rejects at 5%), disclose it as the run-1 effect.

**Decision.** Placebo: placebo rejection rate 0% <= 10%: keep the wild cluster bootstrap as primary inference. PERSIST3: the PERSIST3 sign stays (+). Position bias: canonical order favours early labels (test rejects at 5%): disclose it as the run-1 effect.

Runs: run1, run2, run3; features through t minus 1 trading day(s). Pairs are path level (each system at its own states). Primary inference: wild cluster bootstrap.

### Universe profiles (2023 formation window, means)
| universe | n | DISP | PERSIST3 | CORR63 | UVOL21 | VOLSHOCK | TREND | BREADTH |
|---|---|---|---|---|---|---|---|---|
| tech18 | 11 | 6.92 | -0.06 | 0.36 | 20.51 | 0.85 | 12.16 | 0.81 |
| mag7 | 11 | 7.30 | -0.07 | 0.46 | 25.61 | 0.84 | 18.84 | 0.95 |
| balanced15 | 11 | 6.39 | -0.01 | 0.20 | 13.24 | 0.83 | 7.99 | 0.70 |
| sp30 | 11 | 6.95 | -0.15 | 0.24 | 15.02 | 0.87 | 8.72 | 0.73 |
| diversified40 | 11 | 6.97 | -0.07 | 0.23 | 13.27 | 0.86 | 6.53 | 0.66 |
| volatile25 | 11 | 10.07 | -0.09 | 0.22 | 20.20 | 0.88 | 11.56 | 0.74 |

### Pairs: mean d (pp/month) and one-feature slopes (pp per SD; exploratory, unadjusted: * p < 0.05 by the primary method, 49 slope tests; BH q values in the JSON; only the PERSIST3 sign check is confirmatory)
| pair | n | mean [CI] | DISP | PERSIST3 | CORR63 | UVOL21 | VOLSHOCK | TREND | BREADTH |
|---|---|---|---|---|---|---|---|---|---|
| memory-harness | 198 | -0.38 [-1.11, 0.36] | 0.23 | -0.23 | 0.04 | -0.03 | -0.12 | 0.00 | -0.03 |
| dual-debater | 198 | -0.52 [-0.94, -0.08] | 0.17 | 0.16 | 0.26 | 0.18 | -0.17 | 0.17 | -0.01 |
| remo-debater | 198 | -0.54 [-0.94, -0.14] | -0.00 | -0.16 | -0.15 | -0.23* | -0.16 | 0.14 | 0.24 |
| autogov-debater | 198 | -0.58 [-1.11, -0.03] | 0.20 | -0.26 | -0.22 | -0.25 | -0.16 | 0.27 | 0.25 |
| adap-debater_stop | 198 | -0.03 [-0.30, 0.24] | 0.17 | -0.08 | 0.17 | 0.22 | -0.02 | -0.05 | -0.14 |
| debater-debater_stop | 198 | 0.32 [-0.02, 0.68] | -0.03 | -0.01 | 0.23 | 0.14 | -0.07 | -0.47 | -0.50 |
| memory pooled | 990 | -0.41 [-0.84, 0.03] | 0.15 | -0.11 | 0.02 | -0.02 | -0.13 | 0.11 | 0.06 |

### Noise components (SD, pp/month; method of moments)
| pair | n | month | universe | run | run:universe | residual | total |
|---|---|---|---|---|---|---|---|
| memory-harness | 198 | 1.07 | 0.00 | 0.00 | 0.00 | 2.16 | 2.38 |
| dual-debater | 198 | 0.00 | 0.37 | 0.00 | 0.00 | 2.70 | 2.68 |
| remo-debater | 198 | 0.24 | 0.00 | 0.00 | 0.19 | 2.40 | 2.39 |
| autogov-debater | 198 | 0.62 | 0.27 | 0.00 | 0.00 | 2.66 | 2.66 |
| adap-debater_stop | 198 | 0.00 | 0.47 | 0.00 | 0.00 | 2.07 | 2.08 |
| debater-debater_stop | 198 | 0.35 | 0.49 | 0.00 | 0.00 | 2.38 | 2.40 |
| memory pooled | - | not computed for stacked pairs (several pairs share a run x universe x month cell) |  |  |  |  |  |
MDE for H1 with memory-harness's path-level components (8 universes, 408 decisions): 0.666 pp/month; with stream and universe terms 0.666. The gate is applied in power.json.

### Position bias (canonical run run1)
| weights | slope (first to last label) | 95% CI | p | n |
|---|---|---|---|---|
| executed, all harness-based systems (pp) | -1.72 | [-2.15, -1.27] | 0.001 | 11880 |
| executed, relative to EW weight | -0.35 | [-0.47, -0.23] | 0.001 | 11880 |
| pre-harness, ace systems (pp) | -1.85 | [-2.50, -1.17] | 0.001 | 10395 |
NVDA: {'mag7': {'canonical_index': 2, 'label': 'ASSET_C', 'mean_dev_pp': 4.6083981590909096}, 'sp30': {'canonical_index': 2, 'label': 'ASSET_C', 'mean_dev_pp': 3.3309720795454543}, 'tech18': {'canonical_index': 2, 'label': 'ASSET_C', 'mean_dev_pp': 2.8655498579545458}, 'volatile25': {'canonical_index': 0, 'label': 'ASSET_A', 'mean_dev_pp': 2.2739155170454546}, 'balanced15': {'canonical_index': 2, 'label': 'ASSET_C', 'mean_dev_pp': 1.1530856988636364}, 'diversified40': {'canonical_index': 2, 'label': 'ASSET_C', 'mean_dev_pp': -1.695284443181818}}

---

## 0.7_same_state_noise: Same-state noise between debate rounds (sigma_shadow)

**Rule (gates.md).** sigma_shadow is the standard deviation (ddof = 1) of d12 over all states pooled (every run, universe and listed system), in pp/month. If sigma_shadow > 1.4 pp/month, add 2 staggered streams (starting Mar 2025 and Jul 2025) for BASE, MEM and SAGE in the held-out study. Otherwise keep the 3 planned streams.

**Decision.** sigma_shadow = 1.90 pp/month > 1.4 over 1186 states: add 2 staggered streams (starting Mar 2025 and Jul 2025) for BASE, MEM and SAGE in the held-out study. Alongside, without run1 (runs run2, run3, as gates.md 0.1 requires): sigma_shadow = 1.94, the same decision.

Runs: run1, run2, run3 (0.1 verdicts from 0.1_integrity.json: run1 keep_flagged, run2 clean, run3 clean).
Alongside, without run1: sigma_shadow 1.94 pp/month over 791 states.
1186 states with at least two round proposals in 108 cells; harnessed proposals logged in 100% of states (the rest replayed with ConvictionHarness on the ace snapshot). Replay check against logged harnessed round 1: max L1 0.000000 pp.

| rounds | states | mean d (pp) | SD d (pp/month) | mean abs d | identical |
|---|---|---|---|---|---|
| 1-2 | 1186 | -0.127 | 1.905 | 1.203 | 1% |
| 1-3 | 1177 | -0.077 | 2.034 | 1.275 | 1% |
| 2-3 | 1177 | +0.051 | 2.026 | 1.062 | 5% |

d12 month-clustered: 11 months, SD between month means 0.445, pooled within-month SD 1.865; mean -0.127 pp, CR1 se 0.134, wild cluster bootstrap p (two-sided) 0.369.

d12 by system:

| system | states | mean (pp) | SD (pp/month) |
|---|---|---|---|
| HARNESS+DEBATER | 198 | -0.267 | 1.874 |
| DUAL | 196 | +0.065 | 1.886 |
| ADAP | 198 | -0.123 | 1.972 |
| REMO | 198 | -0.118 | 2.023 |
| AUTOGOV | 198 | -0.174 | 1.847 |
| DEBATER+STOP | 198 | -0.140 | 1.827 |

d12 by universe:

| universe | states | mean (pp) | SD (pp/month) |
|---|---|---|---|
| tech18 | 198 | +0.011 | 1.428 |
| mag7 | 198 | -0.145 | 1.877 |
| balanced15 | 197 | -0.209 | 1.938 |
| sp30 | 198 | -0.142 | 1.627 |
| diversified40 | 197 | -0.256 | 2.302 |
| volatile25 | 198 | -0.019 | 2.134 |

d12 by run:

| run | states | mean (pp) | SD (pp/month) |
|---|---|---|---|
| run1 | 395 | -0.128 | 1.834 |
| run2 | 395 | -0.050 | 1.890 |
| run3 | 396 | -0.202 | 1.989 |

---

## 0.8_protocol_cost: Protocol (information lag) and cost (throughput)

**Rule (gates.md).** Report the lag effect: for each universe, the 2024 total return of EW and of H(EW) at info lag 1 minus info lag 0 (monthly rebalance, fees and engine rules, on the ace snapshot). Set the job plan from measured throughput: tokens per hour of LLM time from the token sidecars and the manifests' start and finish times (and per GPU-hour from sacct when given), and the number of 24-hour jobs each budget block needs at that rate. Neither number selects a method.

**Decision.** Lag effect (lag 1 minus lag 0, 2024 total return): H(EW) mean -0.15 pp (range -0.33 to +0.02) over 6 universes; EW +0.00 pp (EW reads no prices, so 0 by construction); job plan at 1.03M tokens per hour of LLM time: Stage 1 12M = 1 job(s), Study 2 3M = 1 job(s), Study 3 24M = 1 job(s), Study 4 43M = 2 job(s); conservative bound at the sacct rate (0.96M tokens per GPU-hour, 1 GPU(s) per job): Stage 1 1, Study 2 1, Study 3 2, Study 4 2 job(s); the rate was measured with the campaign's prefix-caching setting; re-measure if new runs change it.

Lag effect on the ace snapshot, window 2024-01-01 to 2024-12-31, tickers in run1's order:

| universe | N | EW % | H(EW) lag0 % | H(EW) lag1 % | lag effect pp | Sharpe lag0 | Sharpe lag1 | H(EW) mean cash % |
|---|---|---|---|---|---|---|---|---|
| tech18 | 18 | 37.13 | 40.82 | 40.61 | -0.21 | 1.59 | 1.58 | 0.0 |
| mag7 | 7 | 64.38 | 71.11 | 71.05 | -0.05 | 2.21 | 2.20 | 0.7 |
| balanced15 | 15 | 34.78 | 36.15 | 36.17 | +0.02 | 2.53 | 2.53 | 0.0 |
| sp30 | 30 | 33.88 | 35.78 | 35.64 | -0.14 | 1.97 | 1.95 | 0.0 |
| diversified40 | 40 | 27.01 | 28.58 | 28.42 | -0.16 | 1.91 | 1.89 | 0.0 |
| volatile25 | 25 | 35.71 | 41.85 | 41.52 | -0.33 | 1.66 | 1.64 | 0.0 |

Throughput by system (ace cells; LLM time = manifest finish minus start):

| system | timed cells | hours | tokens (M) | tokens/decision | k tokens/h | k completion/h |
|---|---|---|---|---|---|---|
| HARNESS+MEMORY | 18/18 | 2.5 | 2.04 | 10325 | 825.5 | 91.8 |
| HARNESS+DEBATER | 18/18 | 4.3 | 4.73 | 23905 | 1100.8 | 88.8 |
| DUAL | 18/18 | 6.7 | 6.94 | 35052 | 1040.7 | 89.3 |
| ADAP | 18/18 | 5.5 | 5.14 | 25974 | 937.1 | 90.4 |
| REMO | 18/18 | 6.0 | 6.43 | 32456 | 1068.6 | 88.4 |
| AUTOGOV | 18/18 | 6.1 | 6.47 | 32652 | 1065.5 | 88.4 |
| DEBATER+STOP | 18/18 | 3.7 | 3.97 | 20040 | 1064.7 | 89.5 |

By job:

| job | runs | ace cells | tokens (M) | cell hours | span hours | sacct hours | GPUs | k tokens/GPU-h |
|---|---|---|---|---|---|---|---|---|
| 4674404 | run1 | 42 | 11.98 | 11.7 | 12.3 | 12.5 | 1 | 960.5 |
| 5486708 | run2 | 42 | 11.89 | 11.7 | 12.4 | 12.5 | 1 | 947.6 |
| 5486710 | run3 | 42 | 11.86 | 11.4 | 12.0 | 12.1 | 1 | 979.0 |

Job plan (24-hour jobs; primary: tokens per hour of LLM time; bound: sacct rate):

| block | tokens (M) | LLM hours | jobs | sacct GPU-hours | jobs (sacct bound) |
|---|---|---|---|---|---|
| Stage 1 | 12 | 11.7 | 1 | 12.5 | 1 |
| Study 2 | 3 | 2.9 | 1 | 3.1 | 1 |
| Study 3 | 24 | 23.3 | 1 | 24.9 | 2 |
| Study 4 | 43 | 41.8 | 2 | 44.7 | 2 |
- ReAct cells (QWEN, REACT, HARNESS) record no token counts; their GPU time is not in these rates.
- The 2024 throughput was measured with the campaign's server settings (prefix caching as the campaign ran it). If 0.3 moves new runs to --no-enable-prefix-caching, the rate can be lower: re-measure it from the Stage 1 jobs before relying on the plan.

---

## power: Power and MDE for the held-out design, non-inferiority dilution, evidence budget

**Rule (gates.md).** If the measured noise gives an MDE for H1 above 0.30 pp/month at 8 universes (408 decisions per arm, 21 month clusters, one-sided alpha 0.05, power 0.80), add the next 2 baskets in maximin order. This is decided before any held-out call.

**Decision.** MDE 0.327 pp/month > 0.30: add the next 2 baskets in maximin order (decided before any held-out call; with 10 universes the MDE is 0.310)

Same-state paired mean, month clusters, one-sided alpha 0.05, power 0.80 (normal quantiles unless noted). Units pp/month.

Measured inputs: 0.1 keeps every run: primary 0.6 variant is all runs.
Primary scenario: 0.7_same_state (MDE 0.327; with 10 universes 0.310, with 5 streams 0.294).
Composition: gates.md 'power' defines how the measured noise of 0.6 and 0.7 combine (definitions added 2026-12-05, before any Step 0 output on campaign_2024); this code applies them as described in primary_rationale. Every scenario is reported.

### MDE for H1 (408 decisions per arm, 21 months, 8 universes unless noted)
| scenario | sigma_e | sigma_month | sigma_stream | sigma_univ | N | SE | MDE | power at -0.45 | power at -0.225 |
|---|---|---|---|---|---|---|---|---|---|
| plan_defaults | 1.20 | 0.30 | 0.00 | 0.00 | 408 | 0.091 | 0.226 | 1.00 | 0.80 |
| 0.6_path_level | 2.16 | 1.07 | 0.00 | 0.00 | 408 | 0.268 | 0.666 | 0.51 | 0.21 |
| 0.6_path_level_with_stream_and_universe | 2.16 | 1.07 | 0.00 | 0.00 | 408 | 0.268 | 0.666 | 0.51 | 0.21 |
| 0.7_sigma_shadow_plus_0.6_month | 1.90 | 1.07 | 0.00 | 0.00 | 408 | 0.263 | 0.654 | 0.53 | 0.21 |
| 0.7_same_state | 1.86 | 0.41 | 0.00 | 0.00 | 408 | 0.131 | 0.327 | 0.96 | 0.53 |
| 0.7_same_state_t_df20 | 1.86 | 0.41 | 0.00 | 0.00 | 408 | 0.131 | 0.339 | 0.96 | 0.53 |
| primary_with_10_universes | 1.86 | 0.41 | 0.00 | 0.00 | 510 | 0.125 | 0.310 | 0.98 | 0.56 |
| primary_with_5_streams | 1.86 | 0.41 | 0.00 | 0.00 | 680 | 0.118 | 0.294 | 0.98 | 0.60 |

### H4 non-inferiority (margin -0.20): probability the claim passes
Rows: activation rate; columns: effect when active (pp/month).
| activation | -1.00 | -0.50 | -0.25 | +0.00 | +0.25 |
|---|---|---|---|---|---|
| 0.05 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 0.10 | 0.89 | 1.00 | 1.00 | 1.00 | 1.00 |
| 0.15 | 0.32 | 0.93 | 0.99 | 1.00 | 1.00 |
| 0.25 | 0.01 | 0.40 | 0.83 | 0.98 | 1.00 |
| 0.50 | 0.00 | 0.01 | 0.24 | 0.80 | 0.99 |
| 1.00 | 0.00 | 0.00 | 0.02 | 0.45 | 0.96 |

### Evidence budget: months for t = 3 (IC shared across universes in a month)
| IC mean | IC monthly SD | names | universes | months |
|---|---|---|---|---|
| 0.02 | 0.0 | 12 | 4 | 511.4 |
| 0.02 | 0.0 | 12 | 8 | 255.7 |
| 0.02 | 0.1 | 12 | 4 | 736.4 |
| 0.02 | 0.1 | 12 | 8 | 480.7 |
| 0.05 | 0.0 | 12 | 4 | 81.8 |
| 0.05 | 0.0 | 12 | 8 | 40.9 |
| 0.05 | 0.1 | 12 | 4 | 117.8 |
| 0.05 | 0.1 | 12 | 8 | 76.9 |
| 0.1 | 0.0 | 12 | 4 | 20.5 |
| 0.1 | 0.0 | 12 | 8 | 10.2 |
| 0.1 | 0.1 | 12 | 4 | 29.5 |
| 0.1 | 0.1 | 12 | 8 | 19.2 |
| 0.2 | 0.0 | 12 | 4 | 5.1 |
| 0.2 | 0.0 | 12 | 8 | 2.6 |
| 0.2 | 0.1 | 12 | 4 | 7.4 |
| 0.2 | 0.1 | 12 | 8 | 4.8 |

---

## Checks that failed to run

None.
