# Step 0 and Stage 1 decision rules (gates)

Written 2026-12-02, before any Step 0 output was produced. Edited on
2026-12-05, still before any Step 0 output on campaign_2024 existed, in three
places: (1) the stage1_pilot rule now names the pilot that run_stage1.sh
JOB=determinism actually runs (the same HARNESS+DEBATER cell twice with
prefix caching off), instead of a BASE cell that no Stage 1 job runs twice;
(2) the power section gained definitions of how the measured noise of 0.6 and
0.7 combine into the MDE (the rule text itself is unchanged); (3) the
conventions below gained the run-selection line, which states how the 0.1
rule applies to the later checks. No other rule changed.

These rules were committed before any Step 0 output existed. They may not be
edited after outputs exist. A change is allowed only as a dated, disclosed
amendment in the "Amendments" section at the end of this file. The report
prints every amendment, and the text of a rule above it never changes.

How this file is used:
- Commit this file first and record its hash and time
  (`git log -1 --format='%H %cI' -- research/step0/gates.md`). Only then run
  `bash research/step0/run_step0.sh CAMPAIGN_DIR`.
- Each Step 0 module copies the rule of its check from this file into
  `OUT/<id>.json` (`gate.rule`), reports the measured values the rule depends
  on (`gate.outcome`) and states what the rule says to do now
  (`gate.decision`). `research/step0/report.py` records the SHA-256 of this
  file and whether it matches the committed version.
- The rule of a check is the quoted block (lines starting with `>`) under the
  heading that carries the check id. Do not rename the headings.
- Gates decide framing, power, protocol and expressiveness. No gate selects a
  method by its returns. Every number below comes from
  `research/docs/plan_full.md` (sections 3, 5.5 and 5.6); none was chosen by
  looking at 2024 returns.

Conventions used by every rule:
- Runs: run1 (canonical asset order, label seed 0), run2 and run3 (shuffled,
  seeds 2 and 3). "2024 inference" means every statistic, table and test
  computed on campaign_2024.
- Run selection: a run that 0.1 excludes is left out of the numbers of 0.4,
  0.5, 0.5b and 0.7 (and 0.6 through its primary variant, and power through
  0.6 and 0.7); "every run" in a rule below means every run 0.1 keeps. A run
  that 0.1 keeps but flags stays in, and the check also shows its numbers
  without that run. 0.2, 0.3 and 0.8 describe how the code and the servers
  behaved in every run, and report every run.
- A decision is one rebalance of one cell (run, universe, system). 2024 has
  11 per cell (February to December).
- Units: weights and returns in percentage points (pp) of portfolio value.
- One-month net return of a target at a state:
  `research.common.campaign.net_return(target, pre_weights, returns)`, with
  returns from the decision-day close to the next decision-day close (the last
  decision is held to the last trading day), and a fee of 0.15% of value times
  turnover (cash excluded).
- Month-clustered inference: `research.common.stats.wild_cluster_bootstrap_mean`
  with clusters = calendar month of the decision date, Webb weights,
  B = 9999, seed 0, unless a rule says otherwise.
- H(EW): equal weight passed through the conviction harness at the decision
  date, with no LLM.

---

## 0.1_integrity

Run integrity. Inputs: every `runK/git_diff_<job>.patch`, `ASSET_ORDER`,
`RUN_CONFIG`, `COMMIT` and the cell manifests.

> Run code means ace_harness/agents.py, memory.py, governance.py, autogov_v2.py, harnesses.py, risk_harness.py, market.py, engine_monthly.py, and any ReAct/*.py file.
> If a git_diff patch of any job of a run touches a run-code file, exclude that run from all 2024 inference. For run 1 this means runs 2-3 become the reported 2024 numbers.
> If a run's patches touch no run-code file, keep the run, flag it as run on a dirty tree, and show the runs-2-3 results alongside.
> If a run's manifests record git_dirty = true but no patch was saved, this rule cannot be applied to that run: read it by hand before it is used.

Reported without a decision attached: every other file a patch touches (to
be read by hand, as the plan requires), the manifests' git_sha and git_dirty,
whether RUN_CONFIG, COMMIT and the manifests name the same commit, and each
run's asset order with the run-1 label positions.

## 0.2_fallbacks

Fallback audit. Definitions:
- A REACT or QWEN equal-weight month: `target_allocations` (percent, keyed by
  ticker) whose largest minus smallest equity weight is below 0.01 pp and
  whose CASH is below 0.01 pp.
- A HARNESS fallback month: `target_allocations` within 0.5 pp L1 (the sum
  over assets and CASH of absolute differences) of `react_apply(EW)` at that
  date, computed on the HARNESS script's own price snapshot (source
  `yesharnessgpt`). If that snapshot is missing, the ace snapshot is used and
  the output says so.
- Shares are pooled over every run and universe.

> If REACT is equal weight in at least 90% of its rebalance months, relabel the row "REACT (parse fallback = EW)" and report EW in its place.
> If the HARNESS fallback share is above 20%, describe the HARNESS row as partly H(EW) and make BASE the primary comparison row. HARNESS stays in the table.
> QWEN equal-weight months, critic replies with parse_ok = false, Solver equal-weight fallbacks, and truncated or unparsed replies by role are reported with no decision attached.

## 0.3_determinism

Determinism. Pairs with identical decision logic, compared within each
(run, universe): HARNESS+DEBATER vs DEBATER+STOP (round 1, and all rounds);
REMO vs AUTOGOV (all rounds and executed); ADAP vs DEBATER+STOP in the months
before ADAP's first `governance.n_visible > 0`.

Definitions:
- Inputs of a request: the pre-trade state the prompt shows (portfolio value
  to the cent and each weight to 0.1 pp; the `info_*` fields at info lag > 0),
  the memory shown, and for round r > 1 the previous round's feedback and
  direction.
- First divergence: the first logged output (round proposal, critic review,
  executed weights, memory state, per-role token counts) that differs between
  the two cells, months in order. A difference caused by a stop rule (one cell
  ran fewer rounds or skipped a terminal review) is by design and is not a
  divergence.
- History before a request: every earlier logged output of the two cells and
  every earlier per-role token count (calls, prompt and completion tokens,
  which fingerprint each request and reply). When both cells have request
  logs (`_requests.jsonl`), the request and reply hashes are used instead.
- Classes of a first divergence: explained (its inputs differ);
  history-dependent (inputs identical, history differs); identical-history
  (inputs and history identical, output differs); undetermined (the memory
  shown was not logged and cannot be shown identical).

> If no pair shows an identical-history divergence (identical request histories reproduce, and every divergence starts only after the inputs or the histories differ), attribute the noise floor to request history under prefix caching: every new run uses --no-enable-prefix-caching, and a 2-cell bit-identical pilot (rule stage1_pilot) must pass before any campaign.
> If any pair shows an identical-history divergence, identical histories also diverge: add a duplicate BASE cell (same asset order) to every study and report its gap as the noise floor.

## 0.4_ladder

No-LLM ladder and harness-strength sweep, all universes. Definitions:
- HARNESS-R minus H(EW): per decision, the one-month net return of the
  HARNESS cell's executed target minus that of H(EW) at the same pre-trade
  state and on the same price snapshot, pooled over runs within a universe.
- Underperform at a lambda: the pooled mean one-month net return of the
  memory system's logged proposals through the lambda harness is below that of
  its twin's proposals through the same harness.

> If HARNESS-R minus H(EW) has a month-clustered 95% CI containing 0 in at least 4 of the 6 universes, frame HARNESS as "a rule-based strategy plus an LLM increment", and use value added over H(EW) and over BASE as the yardstick.
> If memory proposals underperform their twins' proposals at every lambda in {0, 0.25, 0.5, 0.75, 1}, with the exposure stages on and off, the harness is not the cause of the memory gap: report that.
> If they underperform only at lambda = 1, report "substitution" as a finding.
> Live runs keep the harness unchanged either way.

## 0.5_memory

Memory mechanism.

> If exposure accounts for more than 50% of the memory gap (memory system minus its twin, split into exposure, selection and cost), describe memory's loss as mainly de-risking; otherwise describe it as selection.
> If ADAP's confirmation rate correlates with the graded month's EW return at r > 0.3 with a month-clustered p < 0.05, report it as the real-data evidence that motivates Study 2.
> If any arm has more than 1% truncated Solver replies (Solver truncated replies over Solver calls in the token sidecars, pooled over the arm's cells), raise the Solver's max_tokens uniformly for every arm in new runs.

Reported without a decision attached: the ADAP first-exposure test, the
month-1 "memory is empty" placebo, critic statistics (directions; feedback
citing playbook ids or thresholds), Solver truncations by arm.

## 0.5b_lesson_backtest

Per-bullet backtest of the final playbooks.

> If at least 30% of the final playbook bullets show positive excess return with t > 2 both pre-sample (before 2024) and in 2024, the "no new information" diagnosis is wrong: the paper shifts emphasis to retrieval and governance and says so. Otherwise the diagnosis stands.

## 0.6_regimes

Decision-level pairs, regime features and noise. Three variants: all runs;
`--exclude_runs run1`; `--info_lag 1`. The primary variant is "all runs" if
0.1 keeps run 1, and `--exclude_runs run1` if 0.1 excludes it. The other
variants are reported alongside; a rule whose decision differs between
variants is flagged in the report.

> If the placebo rejection rate (the placebo pair, nominal 5% test) is above 10%, switch primary inference to month-block permutation.
> The moderator for S4 is fixed now as PERSIST3, with sign (+). The sign changes only if 2024 shows the opposite sign with abs(t) > 2 while the placebo pair is null, and that change is disclosed.
> If canonical order favours early labels (the position-bias test rejects at 5%), disclose it as the run-1 effect.

## 0.7_same_state_noise

Same-state noise. Definitions:
- Cells: HARNESS+DEBATER, DEBATER+STOP, DUAL, REMO, AUTOGOV and ADAP.
- A state is one decision with at least two logged round proposals.
- The harnessed proposal of a round is `rounds[].harnessed` when logged,
  otherwise ConvictionHarness applied to `rounds[].allocations` at the
  decision date (`research.common.harness_replay.ace_apply`).
- d12 = one-month net return of round 1's harnessed proposal minus that of
  round 2's, at that state, in pp.

> sigma_shadow is the standard deviation (ddof = 1) of d12 over all states pooled (every run, universe and listed system), in pp/month.
> If sigma_shadow > 1.4 pp/month, add 2 staggered streams (starting Mar 2025 and Jul 2025) for BASE, MEM and SAGE in the held-out study. Otherwise keep the 3 planned streams.

## 0.8_protocol_cost

Protocol and cost. Budget blocks (total tokens, plan section 5.6): Stage 1
about 12M, Study 2 about 3M, Study 3 about 24M, Study 4 about 43M.

> Report the lag effect: for each universe, the 2024 total return of EW and of H(EW) at info lag 1 minus info lag 0 (monthly rebalance, fees and engine rules, on the ace snapshot).
> Set the job plan from measured throughput: tokens per hour of LLM time from the token sidecars and the manifests' start and finish times (and per GPU-hour from sacct when given), and the number of 24-hour jobs each budget block needs at that rate.
> Neither number selects a method.

## power

Power, from the measured noise of 0.6 and 0.7. Definitions (how the measured
noise enters the MDE of a same-state paired mean with month clusters):
- Primary: both components from 0.7's d12. sigma_e = the pooled within-month
  SD of d12 (`sd_within_months`); sigma_month^2 = max(0,
  sd_between_months^2 - mean over months m of sigma_e^2 / n_m), the variance
  of the month means minus its sampling part.
- If 0.7 has no between/within-month split: sigma_e = sigma_shadow and
  sigma_month = 0.6's month component (the plan default 0.3 if 0.6 is
  missing). d12's month variance then sits in sigma_e, where it averages
  out, so this is a fallback, not a bound in either direction.
- If 0.7 is missing: 0.6's path-level components of the H1-analog pair
  (path-level noise also contains the noise of states that have diverged).
- Every other combination is reported alongside; only the primary one enters
  the rule.

> If the measured noise gives an MDE for H1 above 0.30 pp/month at 8 universes (408 decisions per arm, 21 month clusters, one-sided alpha 0.05, power 0.80), add the next 2 baskets in maximin order. This is decided before any held-out call.

---

## stage1_base

BASE on 2024 (`run_monthly --systems baseline`, 18 cells).

> BASE is within the noise of HARNESS when the mean, over the n (run, universe) cells, of BASE minus HARNESS total return lies within 1.96 x SD(p) / sqrt(n), where p are the HARNESS+DEBATER minus DEBATER+STOP total-return differences over the same n cells.
> If BASE is within the noise, both rows stay. Otherwise BASE becomes the comparison row, and the part of paper 1's "every HARNESS+ system is below HARNESS" that is a code-path effect is reported as such.

## stage1_pilot

Prefix-caching pilot and concurrency.

> Before any campaign that runs with --no-enable-prefix-caching, a 2-cell pilot (the same cell run twice on one server in one job with prefix caching off, same asset order, with --log_requests; run_stage1.sh JOB=determinism runs it as A3 vs A4, a HARNESS+DEBATER cell (--systems intra) with B3 in between) must be bit-identical: identical request and reply hashes for every call, identical executed weights in decisions.jsonl, and identical daily NAV in results.json.
> If the pilot is not bit-identical, do not start the campaign: take the 0.3 branch for identical-history divergence (a duplicate BASE cell in every study, its gap reported as the noise floor).
> Concurrent serving is used only if one cell run alone and the same cell run alongside 3 others are bit-identical by the same test.
> If prefix caching cannot be disabled, the HARNESS+MEMORY none and placebo shadows run in a separate open-loop job.

---

## Amendments

None.
