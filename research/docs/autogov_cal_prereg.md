# AUTOGOV-cal and REMO-cal: registration of the calibrated rubric critic

Exploratory 2024 diagnostic, reported whatever it shows.

This file is registered by the annotated git tag `autogov-cal-prereg` on the commit
the calibration job runs from. From that tag on, nothing below changes: not the
critic's prompts, parsing or decision rule, not the tau rule, not the
calibration set, not the run set, and not the registered analysis. A deviation
is recorded only as a dated entry in the "Deviations" section at the end of
this file, on a new commit; the calibration job and `load_tau` refuse a
calibration whose registration doc differs from the tagged one, whose tagged
`template_sha256` line is not the calibrating code's, or whose registered code
changed since the tag (section 5.3).

The critic's prompts, both templates and three renders on fixed literal inputs
are fingerprinted by `python -m ace_harness.critic_cal template-sha`
(`critic_cal.template_sha256()`). This is the registered value; the text in
section 3.3 is a copy for reading, and the line below is the authority:

template_sha256: c219ff8b49bf99b7e5321a0c6718086042a3876248f64b7948b504e3dedd9cdc

Registering (the user, on the cluster, in the checkout the job runs from; this
session cannot push tags):

```
git tag -a autogov-cal-prereg -m "AUTOGOV-cal registration: research/docs/autogov_cal_prereg.md at this commit" HEAD
git push origin autogov-cal-prereg
```

## 1. What is pre-specified and what is not

- **AUTOGOV-cal** was pre-specified: research/docs/plan_full.md:590 (Study 4
  arm table) and research/docs/sage_build_plan.md item 7: AUTOGOV as published,
  with the truthful harness text and the calibrated rubric critic.
- **REMO-cal was added after the 2024 results were seen.** It measures governed
  versus ungoverned cost under the same calibrated critic. It was not
  pre-specified, and the paper says so.
- **Amendment A1** (section 4) is a fidelity fix to AUTOGOV-cal's
  MemoryCheck/Probe, decided from the peer's text
  (paper/peer_paper_iclr2027.tex, Appendix, lines 1224-1268) before any
  calibrated run, and before any tau existed. **A1 was decided after the 2024
  results were seen**, which showed that the legacy AUTOGOV freeze never fired
  (paper/finance_facts.md F241/F242). Its rule is taken from the peer's
  Appendix, its window, threshold and probe period stay at the port's values
  (3, 1/3, 3), and no value in it was set from 2024 tokens or returns. It
  changes the mechanism behind the registered token-saving contrast
  1 - T(autogov_cal) / T(remo_cal), which any report of that contrast must
  disclose.
- Both arms are exploratory 2024 diagnostics. No value in this file was chosen
  from 2024 returns or tokens; REMO-cal and A1 were added after the 2024
  results were seen (above). The items, the tie rule, RUBRIC_MAX_TOKENS
  (reply-size estimate of about 520 tokens x 1.5 = 800) and the
  manipulation-check thresholds come from the plan, from the code, or from
  reply size.

## 2. Systems

Both are opt-in (`run_monthly --systems remo_cal autogov_cal`, which require
`--critic_tau_file`); every existing system, default, prompt and call sequence
is unchanged, and `ace_harness/tests/golden.json` is not regenerated.

| system | governance preset | governance_hash (K=3, no sizing, no RiskTuner) | critic |
|---|---|---|---|
| remo_cal | `remo`, unchanged | `06b5f27d7bbb` (= legacy REMO) | RubricCritic, tau from tau.json |
| autogov_cal | `autogov_cal` = `autogov` + `demand_signal="admitted"` (A1) | `043e04070168` (own hash, recorded in its manifest) | RubricCritic, tau from tau.json |
| legacy remo / autogov | unchanged | `06b5f27d7bbb` / `a7281e924a4e` | legacy Debater |

`demand_signal` gains the value "admitted"; no GovernanceConfig field is added,
so every existing preset's config_hash is unchanged (21 fields).

Only the critic differs from the legacy arms (plus A1 for AUTOGOV-cal). Solver,
Reflector, Curator (Consolidator) and RiskTuner are unchanged. A cal run refuses
to start without a tau.json that `critic_cal.load_tau` validates, and refuses
`--gov`/`--gov_tag`, `--info_lag` other than 0, `--init_memory`, a harness other
than the default ConvictionHarness, adaptive risk (it needs `--no_adaptive_risk`),
`--debater_sizing_context`, and any Solver setting other than the campaign's
(screener tool on, no context truncation, equal-weight fallback, max_tokens 800).
Temperature is 0.0 everywhere.

## 3. The critic (ace_harness/critic_cal.py, rubric_cal_v1)

### 3.1 Items and what is dropped

- Three items, each an integer 0-4, summed by code: **C1** evidence, **C3**
  state, **C4** cost (named "C3" everywhere, never "C3h"). Maximum total 12.
- **C2 is dropped**: it needs the unbuilt ledger and uses outcomes.
- **No state brief.** This is a registered deviation from
  sage_build_plan.md item 8, which calibrated the brief variant (and named
  about 594 proposals under four variants). tau is calibrated on this no-brief
  variant only.
- The prompt is the spec's section 3.4 prompt **with the sentence "should_store
  is used only if the proposal is accepted" removed**: it is false in both arms
  (REMO-cal never reads should_store; AUTOGOV-cal also reads it for freeze
  demand). The prompt says nothing about how should_store is used.
- A1 additions to the prompt: should_store keeps the peer's three-part "true
  ONLY if" rule with (c) "the experience memory shown does not already contain
  an equivalent entry; if it does, answer false and give that entry's id in
  cited_id" (peer tex ~2049-2052: "if store=false because already covered:
  cite the entry id"), and a "cited_id" output field.

### 3.2 What the critic is shown (code-computed at the decision's date, lag 0)

- the market screener the arm's Solver sees;
- drifted holdings (portfolio_value, cash_pct, allocations_pct; never the raw
  cash field);
- the proposal p, H(p) = ConvictionHarness.apply(p) (what will be executed),
  H(EW) (what an equal-weight proposal would execute) and D = H(p) - H(EW),
  every asset sorted by (-|D|, label), CASH last;
- the harness state: breadth (count, share, multiplier), vol targeting for p
  and EW (binds or not, estimated vol), the cash the harness adds to p
  ("harness-added cash" = H(p) CASH minus p CASH), the range of the step 1-2
  multipliers;
- the estimated turnover of executing H(p), sum over assets of |H(p)_a -
  holding_a| / 100, and the fee at engine_monthly.FEE_RATE (15 bps);
- from round 2: the deviation it named in the previous round and the
  code-computed change on that asset since (p and H(p) before and after), or
  that it named none, or that the deviation it named was not valid (and its
  feedback was passed on as written), or that its reply could not be parsed;
- the memory block, byte-identical to the legacy Debater's, when the arm shows
  memory (both arms show all memory; month 1 shows the empty-memory line).

tau never appears in any prompt. `critic_cal.check_harness` refuses any harness
other than ConvictionHarness with its default parameters.

### 3.3 The texts (copied from critic_cal.py; the sha above is the authority)

HARNESS_TEXT (checked against ConvictionHarness.apply):

```
After you, a fixed risk harness rewrites the proposal mechanically, in this order.
(1) Each asset you give a non-zero weight is multiplied by 1 + score, which lies between 0.45 and 1.80. score = 0.6 x (0.2 x 1-month + 0.3 x 3-month + 0.5 x 6-month momentum) + 0.4 x ((price / 50-day average - 1) + (50-day average / 200-day average - 1)), clipped to [-0.55, +0.80], with momentum and trend as decimals (+15% = 0.15). The momentum windows are about 20, 60 and 120 trading days: close to, but not the same as, the screener's 1M-Mom and 6M-Mom; your screener has no 3-month figure.
(2) Every asset is then multiplied by a rank tilt from x1.14 (highest score in the universe) to x0.86 (lowest). Together, steps 1 and 2 change an included asset's weight by x0.39 to x2.05, so the harness already favours momentum and trend and can make a large position larger.
(3) If the estimated annualised volatility of the result (last 126 trading days, covariance shrunk 25% toward its diagonal) is above 25%, all weights are scaled down so that it is 22%.
(4) All weights are multiplied by a breadth factor set by the share of the universe at or above its 200-day average: x1.15 (70% or more), x1.07 (55% to 70%), x1.00 (40% to 55%), x0.60 (20% to 40%), x0.30 (under 20%).
(5) Cash is 100% minus the asset weights; if the asset weights add up to more than 100%, they are scaled down to 100% and cash is 0.
Your CASH number is never read: it only shrinks all asset weights in proportion, and that shrink is undone whenever step 3 or the 100% cap in step 5 applies. Assets at zero stay at zero. There are no position caps, no stop-losses and no drawdown guard. Judge relative weights.
```

System prompt template (Python str.format; max_rounds = 3, max_lessons =
agents._MAX_LESSONS_PER_CALL, quality_bar = agents._LESSON_QUALITY_BAR,
memory_block = the legacy block or ""):

```
You are a portfolio Debater scoring a proposal against a fixed rubric BEFORE execution (round {round_num} of at most {max_rounds}). You do not decide accept or revise: code sums your three scores and accepts the proposal if and only if the total reaches a fixed threshold. Score each item on its own evidence; never adjust a score to reach a verdict.
You do NOT know future prices: judge only what is shown, never from hindsight.

HOW THE PROPOSAL WILL BE EXECUTED
{harness_text}

WHAT YOU ARE SHOWN (computed by code from data available today)
- the market screener;
- current holdings, drifted to today's close, before this rebalance;
- the proposal p; H(p), the weights the harness will execute; H(EW), what the harness would execute for an equal-weight proposal;
- D = H(p) - H(EW) per asset, largest |D| first (positive = overweight, negative = underweight);
- the harness state, and the estimated turnover and trading fee of executing H(p);
- from round 2 on: the deviation you named in the previous round and what changed on that asset since.

RUBRIC (each item an integer from 0 to 4; 4 = best)
C1 evidence. Take the largest positive and negative values of D. 4: each is backed by a screener value that the harness does not already reward (1M-Vol, price versus the 20-day average, or one screener metric contradicting another). 2: they only add momentum or trend, which steps 1-2 already reward; C1 is at most 2 in that case. 0: a large deviation is directly contradicted by the screener (for example a large overweight with negative 6M-Mom and price below the 200-day average, or a zero weight on the asset with the strongest signals). Use 1 and 3 for cases in between.
C3 state. 4: the proposal is consistent with the harness state shown. 0: it ignores a material fact in it, for example concentrating into names for which the harness will add more than 10 percentage points of cash, or relying on a CASH weight the harness will undo.
C4 cost. 4: the estimated turnover is small, or the C1 evidence justifies it. 0: large turnover relative to current holdings that the C1 evidence does not justify.

SYMMETRIC EVIDENCE RULE: a change you ask for, in EITHER direction (larger or smaller, add or drop), must name one asset, one screener metric and its value as shown. If you cannot name all three, set "deviation" to null and "should_refine" to false.

ALSO OUTPUT
- "deviation": the single largest deviation in D that the screener does not justify, as {{"asset": "ASSET_X", "direction": "overweight" or "underweight", "metric": "<screener field>", "value": "<value as shown>"}}, or null.
- "feedback": 1-3 sentences about that deviation only: what to change on that asset and why. Use "" if "deviation" is null.
- "lessons": at most {max_lessons} candidate lessons for the shared playbook. Lessons that argue for sizing up on strong signals are as valuable as lessons that argue for caution.
{quality_bar}
- "should_store": true ONLY if ALL hold: (a) at least one lesson is backed by the evidence shown; (b) it would apply in other months; (c) the experience memory shown does not already contain an equivalent entry; if it does, answer false and give that entry's id in "cited_id". Otherwise false.
- "cited_id": the id (shown in square brackets, give it without the brackets) of the experience memory entry that already covers your lesson, or "" if no entry does.
- "should_refine": true ONLY if you named a deviation that the Solver can fix in one more round and, from round 2 on, it is not the same asset and direction you named in the previous round with no change on that asset since; otherwise false.
{memory_block}
Respond ONLY with JSON, keys in this order, no other text:
{{"C1": 0-4, "C3": 0-4, "C4": 0-4, "deviation": {{"asset": "...", "direction": "...", "metric": "...", "value": "..."}} or null, "feedback": "...", "lessons": [{{"lesson": "short reusable rule with a specific condition", "confidence": "high|medium|low"}}], "should_store": true or false, "cited_id": "entry id or empty string", "should_refine": true or false}}
```

User prompt layout:

```
Date: {date}
Market screener:
{screener_text}

Current holdings (drifted to today's close, before this rebalance): Portfolio Value: ${value:,.2f} | Cash: {cash_pct:.1f}%

Weights in percent of portfolio value; D = H(p) - H(EW), largest |D| first:
asset | holding | p | H(p) | H(EW) | D
{asset} | {hold:.1f} | {p:.1f} | {hp:.1f} | {hew:.1f} | {d:+.1f}        <- every asset, sorted by (-|D|, label)
CASH | {hold_cash:.1f} | {p_cash:.1f} | {hp_cash:.1f} | {hew_cash:.1f} | {d_cash:+.1f}

Harness state:
- breadth: {k} of {n} assets ({ratio:.0%}) at or above their 200-day average -> x{mult:.2f}
- volatility targeting for p: {vol_p}; for EW: {vol_ew}
- cash the harness adds to p: {added:+.1f} pp (your CASH {p_cash:.1f}% -> executed {hp_cash:.1f}%)
- steps 1-2 multipliers in this universe today: x{mult_min:.2f} to x{mult_max:.2f}
Estimated turnover to execute H(p): {turnover_pct:.1f}% of portfolio value; estimated fee at {fee_bps:.0f} bps: ${fee_usd:,.0f}

vol_p:  {binds} (estimated {vol:.1f}% before scaling)   (binds / does not bind)
vol_ew: {binds} ({vol:.1f}%)
no asset weight: not applicable (no asset weight)

round >= 2 only, after a blank line, one of:
Previous round ({r}): you named {asset} {direction} ({metric} = {value}). Since then on {asset}: p {old_p:.1f} -> {new_p:.1f}, H(p) {old_h:.1f} -> {new_h:.1f}.
Previous round ({r}): you named no deviation.
Previous round ({r}): your deviation was not valid (it needs an asset of this universe, overweight or underweight, a screener metric and its value as shown), so it was not used; your feedback was passed to the Solver as written.
Previous round ({r}): your reply could not be parsed.
```

The third line ("not valid") is used when the previous reply parsed and named a
deviation (anything but null, an empty value or "none"/"null"/"n/a") that failed
the evidence rule (section 3.4). It was added in review, before the tag, and is
not in spec v2 section 3.5, which had only the other three lines: with only
those, such a round was followed by "you named no deviation", which is false
about the critic's own reply, whose feedback still reached the Solver. It can
only follow a REMO-cal round: in AUTOGOV-cal an invalid deviation makes
refine_signal false, so g_ref stops the task.

Memory block: `\n\nExperience memory context:\n{playbook_text}\n` when memory is shown, else "".

### 3.4 Parsing and the decision rule (registered)

- `parse_rubric`: the first JSON object in the reply. No object: parse
  failure (`no_json`). Each of C1, C3, C4 must be an int, an integral float or
  a digit string with an optional "+", in [0, 4] (a bool is refused); a
  missing or invalid item is a parse failure (`bad_item:<name>`).
- `deviation` is valid iff its asset is in the universe, its direction is
  overweight or underweight, its metric names a screener field (Price,
  20d-SMA, 50d-SMA, 200d-SMA, 1M-Mom, 6M-Mom, 1M-Vol) and its value contains a
  digit. Otherwise deviation = null and evidence_rule_ok = false (not a parse
  failure).
- `cited_id`: brackets stripped; `cites_memory` is true iff it is one of the
  ids in the memory text shown in this review (false when no memory is shown
  or the reply did not parse).
- Decision: total = C1 + C3 + C4; **accept iff the reply parsed and total >=
  tau**. verdict = "accept" or "revise". direction = "well_calibrated" if
  accepted or deviation is null, else overweight -> "decrease_risk",
  underweight -> "increase_conviction". refine_signal = parsed and not accepted
  and should_refine and evidence_rule_ok. store_signal = parsed and
  should_store. Missing flags default to false.
- **A parse failure is never an accept**: verdict "revise", no lessons, empty
  feedback, both signals false; in autogov_v2 it is not admitted, g_ref is
  ignored, it adds no freeze demand and nothing is stored; stop_reason is never
  "parse_fail".
- **Feedback rule**: the feedback goes to the Solver as written, even when
  evidence_rule_ok is false; direction is then "well_calibrated". ReMo passes
  rho regardless.
- Every review is logged in decisions.jsonl `rounds[].rubric` (scores, total,
  accept, parse result, deviation, flags, signals, cited_id/cites_memory, the
  prior round, the code-computed view, messages_sha256).

## 4. Amendment A1: AUTOGOV-cal's MemoryCheck and Probe follow the peer's Appendix

Decided from the peer's text before any calibrated run, and after the 2024
results were seen: they showed that the legacy AUTOGOV freeze never fired
(paper/finance_facts.md F241/F242). Its rule is the peer's; its window,
threshold and probe period stay at the port's values (3, 1/3, 3), and no value
in it was set from 2024 tokens or returns. The peer (tex 1224-1268): "Only admitted tasks contribute to this window"; the demand signal
of an admitted task is d_i = g_sto OR cites(rho, M); "a probe reopens it only if
the probe task is admitted and its experience is judged worth storing", and
"an experience that merely refers to existing memory ... does not by itself
reopen memory".

The legacy AUTOGOV port (demand_signal "gsto") counts the store flag of every
parsed review in every month, rejected rounds included (finding F4/CRIT-13),
which saturates the window. **The legacy arm stays as it is**; only AUTOGOV-cal
uses demand_signal "admitted" (autogov_v2.py block G, a new branch; the
existing branches are byte-identical):

- a month that is not admitted records no demand (it does not enter the window);
- an admitted month: g_sto = the accepted review's store_signal, cites = its
  cites_memory; demand = g_sto OR cites in an open month, demand = g_sto in a
  probe month (cites alone never reopens);
- the FreezeController is unchanged: it skips months with no demand, freezes
  when the window is full (3 recorded months, after at least 3 slow loops) and
  its mean is below 1/3 (no demand in the last 3 admitted months), and while
  frozen makes every 3rd month a probe that reopens memory on demand. The
  window, threshold and probe period are the port's (3, 1/3, 3), not the
  peer's (20, 0.1, 20), as in legacy AUTOGOV (finding F8, disclosed).
- Storage is the autogov preset's (unchanged): critic lessons are consolidated
  iff the month is not frozen, it is admitted, reviewed[-1].store_signal holds
  and the lessons are non-empty.
- **Not the peer's: memory can grow while frozen.** The slow loop (Reflector +
  Curator, block B) runs in every month whose mode is not "frozen", and a probe
  month has mode "probe" while memory is still frozen. So in a probe month the
  Reflector + Curator slow loop runs and can add bullets (and apply its bullet
  checks) even when the probe does not reopen memory; the peer consolidates
  nothing while frozen ("no new experience is consolidated until a later probe
  reopens memory", tex 1263-1264). A1 keeps block B byte-identical, so this
  holds in legacy AUTOGOV too. analyze_cal reports the probes that stayed
  frozen, how many of them ran the slow loop, and the bullets added in them.

REMO-cal has no freeze (preset remo, freeze_mode off) and stores the critic
lessons of every admitted month (storage_mode immediate_admitted).

## 5. Calibration of tau

### 5.1 The calibration set (exactly this; no outcomes)

The round-1 proposals logged in campaign_2024 by HARNESS+DEBATER (sysdir
debater), DEBATER+STOP (debater_stop) and ADAP (adap), runs 1-3, all six
universes. A record qualifies iff rounds[0] is round 1 and was reviewed; an
ADAP record additionally needs governance.n_visible == 0 (its critic was shown
no memory; a record without the key stops the job). That is about **549
records (198 + 198 + about 153), not the plan's 594**. Each is rescored once
(`research/stage1/calibrate_critic.py`, `select_round1`).

Disclosed properties of the set:
- ADAP's inclusion (n_visible == 0) depends on realized returns before the
  decision date through evidence gating: data from before t, never after.
- HARNESS+DEBATER and DEBATER+STOP share their decision logic, so many of
  their rows are near-duplicates. tau is a quantile, so this weights states,
  not outcomes.
- The calibration set is memoryless, while the live critic sees memory (even
  month 1 shows the empty-memory line). The 2024 logs hold no critic memory
  text, so no memory variant can be calibrated.
- Inputs: only each cell's decisions.jsonl and manifest; never its results,
  token sidecar, or any price after a decision date.

### 5.2 The tau rule (closest_to_half_upper)

Over the parsed rows, share(t) = fraction with total >= t, for t = 0..13. tau
is the t whose share is closest to 0.5, ties to the higher t (compared exactly,
as |2 x count(t) - n|). If every total is equal, every t is equally far from
0.5 and the rule gives tau = 13 (accept rate 0): a degenerate calibration,
reported as it is. If fewer than 90% of the rows parse, the calibration fails
(status "failed", no tau) and no cal arm can run.

### 5.3 The job

`JOB=critic_cal` in run_stage1.sh: alone, PREFIX_CACHING=off (vLLM's
--no-enable-prefix-caching, checked in the startup log), which needs a passed
stage1_pilot; the registration above must hold (the tag exists, HEAD contains
it, this doc is in the tagged commit and unchanged) and the tree must be clean.
Model Qwen/Qwen2.5-32B-Instruct-AWQ, temperature 0.0, max_tokens 800 for the
critic, max_rounds 3, playbook_text None, through the same
RubricCritic.intra_task_review the live arms call. Every request is logged in
full. Output: OUT_ROOT/critic_cal/tau.json (exactly
critic_cal.REQUIRED_TAU_KEYS, written once), calibration.md (counts and rates
only), the rows and the request logs. tau reaches a run only through
`--critic_tau_file`, which `load_tau` validates (status complete, the same
template sha, model, rubric version, items, max_rounds and max_tokens,
temperature 0, info_lag 0, prefix caching off, every row present, the
calibration cells exactly the registered set of section 5.1 (54 cells, every
sysdir with rows), parse rate >= 0.90, no outcomes, a clean tree, the
registration).

The registration as the calibration records it (tau.json `prereg`, required by
`load_tau`): the tag exists and HEAD contains it; this doc is in the tagged
commit and unchanged; the `template_sha256` line of this doc at the tag equals
the calibrating code's `template_sha256()`; and the registered code,
`critic_cal.REGISTERED_CODE_PATHS` (ace_harness/critic_cal.py, agents.py,
memory.py, autogov_v2.py, governance.py, risk_harness.py, run_monthly.py and
research/stage1/calibrate_critic.py), is unchanged between the tag and the
calibration's tree. run_stage1.sh refuses to calibrate otherwise, and refuses a
narrower RUNS/UNIVERSES scope. The template sha covers the prompt texts and
renders only; the code check covers parsing, the decision rule, governance,
the harness, the wiring, the tau rule and the selection.

No GPU smoke run precedes the tag; the CPU `--check_only` pass on the real logs
replaces it (no LLM call). If a GPU smoke run (CAL_LIMIT) is made anyway, only
its parse rate, truncations and crashes are read, its rows are deleted, and any
later change is logged under Deviations.

## 6. Run set, serving and cut order

- AUTOGOV-cal and REMO-cal x 6 universes (tech18, mag7, balanced15, sp30,
  diversified40, volatile25) x 3 runs (label seeds 0, 2, 3 = run1, run2, run3),
  2024-01-01..2024-12-31, PREFIX_CACHING=off, the same tau.json for every cell.
- Legacy REMO and AUTOGOV under the same serving (caching off, request logs),
  if capacity allows.
- **Cut order if time runs out:**
  1. drop the legacy caching-off REMO/AUTOGOV pair; use campaign_2024's REMO
     and AUTOGOV as the reference and label the serving difference;
  2. drop REMO-cal run3;
  3. drop REMO-cal entirely (this loses the governed-versus-ungoverned
     contrast).
- Never dropped: the calibration, and AUTOGOV-cal in all three runs.

## 7. Registered analysis (research/stage1/analyze_cal.py)

Header of the report: "Exploratory 2024 diagnostic, pre-registered in
research/docs/autogov_cal_prereg.md; reported whatever it shows."

Cells: remo_cal, autogov_cal, remo, autogov. Reference REMO/AUTOGOV cells come
from campaign_2024 when the legacy pair was not rerun, labelled with the
serving difference. Metrics from summarize_base.cell_metrics; by-role counts
from the token sidecars.

Per system:
- cells and decisions;
- round-1 accept rate over all records and over parsed records
  (rounds[0].rubric.accept);
- all-round accept and parse rates (rubric.parse_ok; parse failures are
  counted from rubric.parse_ok, since stop_reason "parse_fail" cannot occur);
- the stop_reason mix;
- reviews and Solver calls per decision;
- admitted share;
- storage-month share (record "consolidated");
- freeze events (n_freezes, governance.transition "froze"), frozen months
  (governance.mode "frozen"), probes and reopens;
- months whose slow loop (Reflector + Curator) was skipped (governance.slow_loop
  false), so the source of any saving is visible;
- probe months that stayed frozen (governance.transition "stayed_frozen"), how
  many of them ran the slow loop, and the bullets added in them
  (governance.n_new_bullets): memory that grew while frozen;
- identical-resubmission rate (round r+1 allocations equal round r's);
- tokens per decision, total and by role (solver, debater, reflector,
  consolidator);
- mean total return, volatility, Sharpe and MaxDD over cells.

Manipulation checks:
- MC1: round-1 accept rate over all decisions (rounds[0].rubric.accept; a
  reply that did not parse counts as not accepted) in [0.25, 0.75], per cal
  arm and pooled over both cal arms' decisions;
- MC2: AUTOGOV-cal storage share (share of its decisions with "consolidated"
  true) >= 0.20.
A failed manipulation check is reported next to the result; nothing is retuned.

Paired contrasts per (run, universe), with the mean over pairs, per-run means
and `stats.sign_flip_permutation(y, clusters=universe)` (6 clusters, exact):
- token saving 1 - T(autogov_cal) / T(remo_cal), its decomposition by role,
  and the return difference;
- the same for AUTOGOV - REMO;
- REMO-cal - REMO: the calibrated critic's effect under ReMo, the only pure
  critic contrast;
- AUTOGOV-cal - AUTOGOV: the calibrated critic plus A1 MemoryCheck/Probe under
  AutoGovern, not a pure critic effect (the two arms also differ in
  demand_signal, "admitted" versus "gsto");
- the first divergence month.

AUTOGOV-cal - REMO-cal and AUTOGOV - REMO differ in both the critic and the
freeze-demand rule, so comparing the two governed-versus-ungoverned contrasts
does not isolate either.

Integrity checks:
- data_hash equal across systems per (run, universe) and to the reference;
- the cal cells' governance_hash equals this commit's config_hash
  (remo_cal 06b5f27d7bbb, autogov_cal 043e04070168); a mismatch with a
  reference manifest is a WARN with the field diff;
- one tau-file sha and one template sha across all cal cells;
- every cal cell ran the calibration's registered code: its manifest git_sha
  equals tau.json's git_sha (recorded in the manifest's critic block), or the
  two commits do not differ in critic_cal.REGISTERED_CODE_PATHS;
- prefix_caching=off in RUN_CONFIG;
- git_dirty false.

## 8. Not fixed, disclosed

- F3: the monthly Reflector writes memory outside admission and g_sto (block
  B), in every arm; g_sto governs a small share of writes. In AUTOGOV and
  AUTOGOV-cal this includes probe months that stay frozen: in a probe month the
  Reflector + Curator slow loop runs and can add bullets even when the probe
  does not reopen memory; the peer consolidates nothing while frozen.
- F4/CRIT-13: legacy AUTOGOV's freeze demand counts every parsed review's store
  flag, rejected rounds included. Unchanged in the legacy arm; AUTOGOV-cal uses
  A1 instead.
- F8: the probe/reopen and window sizes differ from the peer's (3, 1/3, 3
  versus 20, 0.1, 20), in AUTOGOV and AUTOGOV-cal alike; and a probe month runs
  the slow loop before it is known whether the probe reopens memory (F3 above).
- F10: the critic sees only the final allocation of a round, not the Solver's
  trajectory.
- REMO-cal can resubmit an identical proposal after empty feedback and be
  accepted on a changed prior line; that is ReMo's design, and its rate and
  cost are reported.
- The legacy Debater's prompt (position caps and drawdown guards that the
  ConvictionHarness does not have) is unchanged in every legacy arm.

## 9. Monitoring

Blind until every arm finishes: only completeness, parse failures,
truncations, crashes and tokens are looked at. Never update a checkout while
one of its jobs is queued or running.

## Deviations

(none)
