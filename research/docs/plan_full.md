# Final research plan for the second submission

Scope: this was read-only. I edited no repository file and called no LLM. I wrote one new scratch calculator, which uses no data: `/tmp/claude-0/-home-user-trading-harness/5cb32eb5-6e39-5766-b74f-aae3af0a3c2f/scratchpad/research/final_plan/power_final.py`. It computes power, how non-inferiority gets diluted, and the evidence budget.

I checked these code facts myself, because the plan depends on them:
- the critic's harness text, `ace_harness/agents.py:404,407`
- the Reflector's "double-digit" instruction, `agents.py:508`
- the Curator's "MERGE FIRST" rule, `agents.py:563`
- the empty-memory line, `memory.py:187`
- `ConvictionHarness.STATELESS`, `risk_harness.py:350`
- same-close data use, `market.py:164` and `risk_harness.py:405`
- HARNESS-R's equal-weight fallback, `ReAct/yesharnessgpt.py:1172-1183`
- the Solver's `max_tokens=600`, `agents.py:139`
- LLM results through 2026-03 and for 2022 sit in `ReAct/data/FULL/{50,ETFS BONDS,High Growth,bear}`

---

## 1. What the 2024 data already tell us

Each point carries a label:
- **[code]**: a fact read from the code.
- **[data]**: supported by the 2024 numbers.
- **[test]**: a hypothesis that Step 0 or Stage 1 will check.

### 1.1 Memory hurts: the sign is consistent, and it does not depend on the universe

- HARNESS+MEMORY minus HARNESS is -5.53pp on the six-universe mean. **[data]**
  - In the two clean, shuffled-order runs (runs 2-3) the gap is -7.69pp, and it is negative in all six universes.
- Every memory system is below its memoryless twin. **[data]**
  - Against HARNESS+DEBATER: DUAL -7.66, REMO -8.32, AUTOGOV -8.80. Between 9 and 11 of the 12 signs are negative.
  - ADAP minus DEBATER+STOP is -0.20, but ADAP's Solver saw memory in only 45 of 198 months.
  - The more often memory is shown, the larger the loss.
- How much memory hurts does not depend on the universe. **[data]**
  - Cochran Q = 2.3 on 5 df.
  - The per-universe ranking does not replicate an earlier ablation (r = -0.01).
- Memory makes results more sensitive to asset order. **[data]**
  - Pooled run-to-run SD is 8.49pp for memory systems and 6.43pp without memory.
  - Variance ratio 1.74, one-sided p about 0.04.
- About 2.5 of the 5.5pp is consistent with lower volatility (memory 23.50% vs HARNESS 24.71%). The rest comes from worse selection or timing. **[data]**

### 1.2 Why memory hurts

1. **It adds no information the harness lacks.** **[code]**
   - A lesson must be a screener metric, a threshold and a sizing consequence (`agents.py:48-60`).
   - The screener fields (momentum, SMAs, 1M vol) are the same inputs ConvictionHarness already sizes on (`risk_harness.py:404-453`).
   - The only new input is one month of absolute per-asset returns.
2. **An LLM assigns credit from one month of returns, with no benchmark.**
   - One month's cross-sectional rank IC has a standard error of 0.16 to 0.41 in these universes. A real monthly equity signal has an IC of 0.02 to 0.05. **[code]**
   - ADAP's "confirmation" is two such one-month LLM verdicts. A rule like "size up when 6M-Mom > 15%" therefore gets confirmed in any month the market rose. **[code]**
   - The Reflector is also told to hunt for "double-digit" missed winners (`agents.py:508`), which pushes it toward hindsight. **[code]**
   - Whether confirmations track market direction is **[test]**.
3. **Attribution ignores the harness.** **[code]**
   - The Reflector grades the post-harness executed weights as if the Solver had chosen them (`engine_monthly.py:90-92`, `harnesses.py:118-121`, `autogov_v2.py:71-77`).
   - The critic is told the harness applies "position caps, drawdown limits" (`agents.py:404`). ConvictionHarness has neither.
   - The critic's "argue for more conviction" criteria are the overlay's own inputs, so momentum is counted twice.
4. **The rules are always on.** **[code]**
   - Between 5 and 13 generic bullets sit in the Solver's system prompt every month, whether or not their condition holds.
   - They appear under the header "weigh higher helpful/harmful counts more" (`agents.py:255`, `memory.py:180-198`).
   - There is no retrieval step and no state condition.
5. **The prompt itself perturbs the agent.**
   - Two facts fit a presence effect: the higher order sensitivity, and the fact that all 10 Solver truncations happened in cells that show memory every month.
   - Separating presence from content is **[test]** (Stage 1 shadows).
6. **Memory changes the critic.** **[data]**
   - All 11 critic accepts happened in systems where the critic saw memory (DUAL, REMO, AUTOGOV).
   - There were none in 1,386 memoryless reviews (Fisher p about 0.002).
7. **Lessons gain authority they have not earned, and that authority is unstable.** **[code]**
   - The Curator adds "helpful" credit when a lesson merely agrees with a bullet in text (`agents.py:566`).
   - Its "MERGE FIRST" rewrites (`agents.py:563`) reset ADAP's confirmations (`autogov_v2.py:46-48`). This is why ADAP's memory was hidden in 153 of 198 months.

### 1.3 The governance never engaged

- **The critic accepted 11 of 3,155 reviews (0.35%).** **[code]** The causes:
  - unequal burden of proof: only `decrease_risk` must cite a contradicting metric;
  - no sense of scale: the sizing context was not passed;
  - rounds are stateless;
  - lessons are requested in the same reply;
  - the critic sees no holdings;
  - it has the wrong model of the harness.
- **REMO and AUTOGOV stored critic lessons in only 4 of 198 months.** **[data]**
  - The freeze never fired, because `should_store` was set every month (`demand={1: 11}` in every cell).
  - REMO and AUTOGOV made identical trades in all three tech18 runs.
  - So in practice both reduce to "debate plus Reflector-only memory".
- **ADAP is identical to DEBATER+STOP in the cells where its memory never became visible.** **[data]**

Consequence for the paper: none of the three AutoGovern decision points (refine, store, freeze) was actually exercised in 2024. Any claim about governance drawn from 2024 describes a controller that did nothing.

### 1.4 Is the harness "too strong"? What that actually means

- **On exposure, yes.** **[code + data]**
  - The harness never reads the LLM's CASH and recomputes cash itself (in `risk_harness.py`, `adjusted` iterates over assets only).
  - Once volatility targeting binds, the executed exposure no longer depends on the proposal. It binds in 9 of 11 months in mag7 2024.
  - Across 2,000 random proposal streams, a 30%-cash proposal and a 0%-cash proposal execute identically (within 0.5pp) in 25% to 54% of cases.
  - A concentrated 0%-cash proposal (NVDA 60 / META 40) executes with 39% cash.
- **On selection, no.** **[code + data]**
  - The map is multiplicative. An asset the LLM leaves out stays out.
  - An included asset keeps at least 0.39 of its relative weight.
  - The ranking of proposals survives the overlay (Spearman 0.83 to 0.93).
- **In 2024 the harness is a strong mechanical strategy on its own.** **[data, to recompute]**
  - mag7: equal weight (EW) 64.38, then H(EW) 71.11, then HARNESS 73.76. H(EW) means equal weight pushed through the harness with no LLM.
  - The LLM adds +2.65pp. That is about 1.9 run SDs at n = 3, so it is not established.
  - Every memory or governance system lands below H(EW) in mag7.
  - The overlay's 2024 gain is a momentum bet; Sharpe barely moves.
  - With no LLM, the same overlay lost 6 to 22pp against EW on three 2025 test sets.
  - Caveat: these numbers come from an older local price pull and must be recomputed on `ACE_PRICE_CACHE` (Step 0.4).
- **ADAP fails to beat HARNESS for four reasons, and none of them is "the harness is too strong":**
  1. **Noise.**
     - ADAP minus HARNESS is -3.75pp, Welch t about 1.7 on 3 runs per arm. That is inside the ~5pp gap between logically identical systems.
     - HARNESS also runs from a different script (`ReAct/yesharnessgpt.py`), so the comparison crosses code paths.
     - Pooled debate (HARNESS+DEBATER and DEBATER+STOP together) is 50.35 against HARNESS's 51.44.
  2. **The bar leaves little room.** The comparison row is already a strong rule-based strategy, and its own LLM increment is small.
  3. **The channel is redundant.** The critic and memory argue from the same momentum signals the overlay applies. Deviating from momentum in a momentum year costs return.
  4. **Memory pushes on the wrong dimension.** Its caution shows up as cash, which the harness erases, and as diversification, which the harness keeps and which dilutes the winners.
- **What to do instead of weakening the harness:**
  - Keep it identical for every system.
  - Measure every component as an increment over H(EW) and over a matched in-codebase BASE, at the same state.
  - Aim self-improvement only at what the LLM controls: selection and relative weights.
  - Tell every role the truth about the harness.
  - Answer the "too strong" question with an offline harness-strength sweep on logged proposals, never with a weaker baseline.
- **ADAP's idea was right; its implementation could not work.**
  - Grounding storage in realized outcomes is correct.
  - Three things failed: one-month LLM verdicts on absolute returns, evidence wiped on every Curator rewrite, and debate stopping on a critic that never accepts.
  - The new method (SAGE, section 4) is ADAP's successor with those three parts replaced.

### 1.5 Universes and regimes: what we can and cannot say

**What 2024 does show:**
- Memory's average effect is negative, and this holds in the clean runs.
- Memory raises sensitivity to asset order.
- Debate has no detectable effect: the twins' per-universe effects correlate only r = +0.10.
- HARNESS beats REACT by +12.6pp in all 6 universes. But REACT is probably equal weight in every universe: its run SD is 0.00 everywhere, and `ReAct/noharness.py:796-812` falls back to exactly 100/N. So the comparison is really "an LLM reading the screener, plus the overlay, against EW".

**What 2024 cannot show:**
- **Anything universe-specific.**
  - There are only six universes, and they overlap heavily: 135 slots drawn from 55 tickers, with NVDA, AMZN and META in all six.
  - There is one 12-month path, the labels were hand-assigned, and run-to-run SDs are 3 to 15pp.
  - A placebo pair with identical decision logic (HARNESS+DEBATER vs DEBATER+STOP) still reaches z = +2.33 and Q = 9.0.
  - Only two cells fall outside the placebo's range: DUAL in balanced15 (z = -3.85) and in diversified40 (z = -3.68).
  - Those two universes are the most sector-diversified, have the lowest volatility, and are the only ones with energy names. That is a hypothesis for held-out data, not a finding, because 15 composition correlations were tried.
- **Anything about particular months.** Every stream starts in January 2024, so memory age, calendar month and regime are all the same variable.
- **Small per-universe gaps.** Detecting a 5pp per-universe gap would take about 35 runs per arm.

### 1.6 Data and protocol problems found along the way

- `c_run2.tsv` is a byte copy of `c_run1.tsv` with a new header. Use the real run-2 and run-3 tables on the cluster.
- **Run 1 is not an exchangeable replicate.**
  - It used the canonical asset order, which puts NVDA among the first three labels, and a dirty working tree.
  - Harness-based LLM systems average +3.5pp higher in run 1; QWEN and REACT do not.
  - A position bias can be tested from the logs.
- **Signals and trades use the same day's close** (`market.py:164`, `risk_harness.py:405`, `engine_monthly.py:75-81`). Strictly, this breaks the "only data before the decision date" rule.
- **The noise floor most likely comes from request history under prefix caching** (the vLLM log shows `enable_prefix_caching=True`). Identical request sequences reproduce exactly across cells; divergence appears when the histories differ.
- **HARNESS-R falls back to EW** when nothing parses in 4 steps (`ReAct/yesharnessgpt.py:1172-1183`), and the harness then turns that into H(EW). These fallbacks were never counted.
- **Memory content cannot be reconstructed.** `decisions.jsonl` does not log the playbook shown, the Reflector's lessons or the Curator's operations (`accounting.py:229-244`).

---

## 2. Thesis

**LLM self-improvement fails under weak, noisy feedback because the agent assigns credit with its own one-shot judgements, which follow the direction of the outcome rather than the truth of the lesson. If a state-aware LLM only proposes conditional lessons and pooled, benchmark-relative statistics decide which ones act, memory stops harming a strong scaffold when there is nothing to learn. When there is something to learn, it learns it at the time an evidence budget predicts.**

Working title: *When Experience Misleads: Governing LLM Agent Memory under Weak Feedback.* Within the peer's paper, the finance section becomes the weak-feedback stress test of ReMo and AutoGovern.

Why it can stand out without overclaiming:
1. **A direct mechanism experiment.**
   - A small factorial with known ground truth tests whether the Reflector's "confirmations" track market direction instead of lesson truth (outcome bias).
   - This explains why ADAP failed, and it applies to any agent memory with noisy rewards (Reflexion, ExpeL, ACE, ReMo).
   - It costs a few hundred LLM calls, and the result is likely to be clean.
2. **A market where the truth is known.**
   - It uses real return blocks, the real screener, the real harness and fake tickers.
   - The planted signals' strength, onset and state dependence are sealed in advance.
   - It shows when memory can learn and when it cannot. It also tests why legacy memory hurt in 2024: the hypothesis is that it fights a signal the scaffold already captures.
3. **The student's idea, tested where it has power.**
   - A portfolio-and-timing brief goes to the critic, Analyst and Curator.
   - It is compared with a shuffled brief on two things: (a) a planted signal that depends on market state, and (b) how informative the critic is on real held-out proposals.
4. **An evaluation that removes the noise floor.**
   - Estimates are paired per decision at the same state, because the base proposal is always computed at that state.
   - No-LLM controls (EW, H(EW)) appear in every table.
   - The held-out period is pre-registered and falls after the model's training cutoff.
5. **A fair test of the peer's method.** AutoGovern is run as published and again with a calibrated critic, so that its rules can actually fire.

The likely honest headline: "Self-assessed memory fits noise and degrades a strong scaffold. Statistical governance makes it safe and lets it learn real signals, but anonymized monthly equity data rarely contains a signal it can verify within two years." That is a complete paper (section 6).

---

## 3. Step 0: cheap checks on existing cluster data (CPU only, before building anything)

How to run Step 0:
- Write every decision rule below into `gates.md`, commit it with a hash and timestamp, and only then run the analyses.
- Gates decide framing, power, protocol and expressiveness. None of them selects a method from returns.
- The scratch scripts were smoke-tested only on synthetic data. Expect small fixes on first real use.
- Copy these scripts from `/tmp/claude-0/-home-user-trading-harness/5cb32eb5-6e39-5766-b74f-aae3af0a3c2f/scratchpad/research/` to the cluster: `memory_diag.py`, `lesson_backtest.py`, `harness_neutral.py`, `harness_sim.py`, `diag3/regime_evidence.py`, `diag3/make_fixture.py`.

**Files to pull** (`$C = campaign_2024`):
- **Decision logs:** `$C/run{1,2,3}/<u>/<sys>/monthly_<stem>_*_decisions.jsonl`, for the stems `memory_only`, `intra`, `dual`, `adap_v2`, `remo`, `autogov`, `debater_stop`. Fields:
  - `date, portfolio_value, pre_weights, close_prices, pre_harness, executed`
  - `rounds[].{round, allocations, harnessed, verdict, direction, feedback, parse_ok}`
  - `governance.{n_visible, n_confirmed, n_staged_graded, added_ids, rewritten_ids, stop_reason, demand}`
  - `tokens.by_role.*.{calls, prompt, completion, truncated}`
- **Per-cell sidecars:** `*_manifest.json` (`anon_map, git_sha, git_dirty, env.SLURM_JOB_ID, host, versions, started_utc, finished_utc, data_hash`), `*_results.json`, `*_playbook.txt`, `*_evidence.json`, `*_tokens.json`.
- **ReAct-script cells:** `$C/run*/<u>/{harness,qwen,react}/*_results_raw.json` (rebalances: `portfolio_value_before, target_allocations, total_transaction_cost`).
- **Prices, provenance and timing:** `$C/price_cache/ace__<TICKER>__2023-01-01__2025-01-01.pkl`, `run1/git_diff_<job>.patch`, `ASSET_ORDER`, `RUN_CONFIG`, `ENV_<job>.txt`, `log/run1_refresh_<job>.out`, and the output of `sacct -j <6 job ids> --format=JobID,Elapsed,Start,End`.
- **Results tables:** the real run-2 and run-3 per-cell tables, not `c_run2.tsv`.

**0.1 Run-1 integrity.**
- Analysis: read the dirty patch by hand.
- Decision rule:
  - If the patch touches any of `agents.py, memory.py, governance.py, autogov_v2.py, harnesses.py, risk_harness.py, market.py, engine_monthly.py`, exclude run 1 from all 2024 inference; runs 2-3 become the reported 2024 numbers.
  - Otherwise keep run 1, flagged, and show the runs-2-3 results alongside.

**0.2 Fallback audit.**
- Analysis (a new 30-line script plus `harness_sim.py`):
  - REACT: count rebalances where equity is exactly 100/N.
  - HARNESS-R: compute H(EW) at each date with `ConvictionHarness` on the price cache, and count months where the executed weights are within 0.5pp L1 of H(EW).
  - Ace cells: count `parse_ok=false`.
- Decision rule:
  - If REACT is EW in at least 90% of months, relabel it "REACT (parse fallback = EW)" and report EW instead.
  - If the HARNESS-R fallback share is above 20%, describe the HARNESS row as partly H(EW) and make BASE the primary comparison row.

**0.3 Determinism.**
- Analysis (`memory_diag.py`, first-decision placebo section): find the first month of divergence for every logically identical pair, and compare their job, host and vLLM flags. The pairs:
  - HARNESS+DEBATER vs DEBATER+STOP, round 1;
  - REMO vs AUTOGOV;
  - ADAP vs DEBATER+STOP, before ADAP's first `n_visible > 0`.
- Decision rule:
  - If identical request histories reproduce and divergence starts only after the histories differ, attribute the noise to prefix caching. Every new run then uses `--no-enable-prefix-caching`, and a 2-cell bit-identical pilot must pass before any campaign.
  - If identical histories also diverge, add a duplicate BASE cell (same order) to every study and report its gap as the noise floor.

**0.4 No-LLM ladder and harness-strength sweep, all 6 universes.**
- Analysis (`harness_neutral.py` plus a new `ladder.py` that reuses `harness_sim.py`):
  - Per decision, compute OVERLAY = r(H(EW)) - r(EW), SELECTION = r(H(p1)) - r(H(EW)), DEBATE = r(H(p_final)) - r(H(p1)), and memory systems vs their twins.
  - Rebuild HARNESS-R's pre-overlay weights as p proportional to x/f.
  - Sweep: scale conviction and tilt by lambda in {0, .25, .5, .75, 1}, with the exposure stages on and off, applied to the logged `pre_harness` weights.
- Decision rule:
  - If HARNESS-R minus H(EW) has a month-clustered 95% CI containing 0 in at least 4 of 6 universes, the paper frames HARNESS as "a rule-based strategy plus an LLM increment", and value added over H(EW) and BASE becomes the yardstick.
  - If memory proposals underperform their twins' proposals at every lambda, the harness is not the cause; report that.
  - If they underperform only at lambda = 1, report "substitution" as a finding.
  - Live runs keep the harness unchanged either way.

**0.5 Memory mechanism.**
- Analysis (`memory_diag.py`, `lesson_backtest.py`):
  - split each memory gap into exposure, selection and cost;
  - ADAP first-exposure test (15 cells);
  - the month-1 "memory is empty" placebo;
  - critic statistics: directions, and whether feedback cites playbook IDs or thresholds;
  - Solver truncations by arm;
  - ADAP's confirmation rate against the graded month's EW return;
  - a per-bullet backtest of the final playbooks, pre-sample and in 2024.
- Decision rule:
  - If at least 30% of final bullets show positive excess with t > 2 both pre-sample and in 2024, the "no new information" diagnosis is wrong. The paper then shifts emphasis to retrieval and governance and says so.
  - If exposure accounts for more than 50% of the memory gap, describe memory's loss as mainly de-risking; otherwise as selection.
  - If the confirmation rate correlates with EW return at r > 0.3 (month-clustered p < 0.05), report it as the real-data evidence that motivates Study 2.
  - If any arm has more than 1% truncated Solver replies, raise the Solver's `max_tokens` uniformly for every arm in new runs.

**0.6 Decision-level pairs, regime features and noise.**
- Analysis (`diag3/regime_evidence.py --boot 1999 --perm 2000`), in three variants: all runs; `--exclude_runs run1`; `--info_lag 1`. It produces:
  - decision-level pairs and their attribution;
  - measured regime features and universe profiles;
  - placebo calibration;
  - noise components;
  - the position-bias test.
- Decision rule:
  - If the placebo rejection rate is above 10%, switch primary inference to month-block permutation.
  - The moderator for S4 is fixed now as PERSIST3, with sign (+). The sign changes only if 2024 shows the opposite sign with abs(t) > 2 while the placebo pair is null, and that change is disclosed.
  - If the measured noise gives an MDE for H1 above 0.30 pp/month at 8 universes, add the next 2 baskets in maximin order. This is decided before any held-out call.
  - If canonical order favours early labels, disclose it as the run-1 effect.

**0.7 Same-state noise.**
- Analysis (`memory_diag.py` or a small script): one-month return differences between the harnessed round-1, round-2 and round-3 proposals at the same state, in HARNESS+DEBATER and DEBATER+STOP cells.
- Decision rule: if sigma_shadow > 1.4 pp/month, add 2 staggered streams (starting Mar and Jul 2025) for BASE, MEM and SAGE in the held-out study.

**0.8 Protocol and cost.**
- Analysis (`harness_sim.py`): EW and H(EW) at lag 0 vs lag 1; completion tokens per GPU-hour from `sacct` and the token sidecars.
- Decision rule: report the lag effect, and set the job plan from measured throughput.

**Stage 1: GPU diagnostics on 2024.** About 2 jobs. Exploratory: every item is a mechanism check, and none selects a method.
- **BASE on 2024.**
  - `run_monthly --systems baseline`, 18 cells, about 1.3M tokens.
  - If BASE is within the noise of HARNESS-R, both rows stay.
  - Otherwise BASE becomes the comparison row, and part of paper 1's "every HARNESS+ system is below HARNESS" is a code-path effect.
- **Logging-only rerun of HARNESS+MEMORY** (18 cells).
  - It writes the playbook shown, the Reflector's lessons and the Curator's operations.
  - It adds open-loop **none** and **placebo** shadows at every logged state. The placebo is length-matched bullets from another universe's 2024 playbook.
  - This gives a presence-vs-content split for 2024.
  - If prefix caching cannot be disabled, run the shadows in a separate open-loop job.
- **Critic rescoring** of the ~594 logged round-1 proposals (HARNESS+DEBATER, DEBATER+STOP, and ADAP months with no visible memory).
  - Four variants: as-is; truthful harness + holdings + stateful rounds; that plus the true brief; that plus a shuffled brief.
  - It measures accept rate and direction mix.
  - It also sets the critic threshold tau without looking at outcomes (section 4.5).
- **Study 2** (Reflector outcome bias, section 5.1) runs here, under its own short pre-registration.

---

## 4. Method changes, ranked, each tied to a diagnosed failure

The new method is **SAGE** (State-Aware, evidence-Governed Experience), ADAP's successor. The principle:
- The LLM does what it is good at: reading state, proposing hypotheses, critiquing a specific proposal.
- Code does the credit assignment.
- When evidence is weak, the system reduces exactly to BASE.

### 4.1 Ranked changes

1. **Mechanical verification.**
   - Fixes: one-month LLM credit assignment on absolute returns (1.2.2); Curator credit for text agreement, and rewrites that wipe evidence (1.2.7).
   - The LLM proposes. A pooled, benchmark-relative test that controls for the harness score decides.
   - Admitted lessons are immutable; an edit counts as a new hypothesis.
   - No LLM ever assigns credit.
2. **Show a lesson only when its condition holds now; show nothing by default.**
   - Fixes: the always-on playbook, the presence effect, the truncations (1.2.4, 1.2.5).
   - When no lesson applies, the Solver prompt is byte-identical to BASE, with no "memory is empty" line.
3. **A truthful harness interface.**
   - Fixes: harness-blind attribution, the false critic model, momentum counted twice (1.2.3).
   - The critic, Analyst and Curator get an accurate description of the harness.
   - The ledger uses pre-harness proposals, and outcomes are measured relative to EW and to H(EW).
   - The Solver prompt is untouched, so the actor stays fixed.
4. **A state brief** for the critic, Analyst and Curator, not the Solver.
   - Fixes: no role sees portfolio state, regime or timing (1.2.1). This is the student's idea.
   - It is tailored to each portfolio through percentiles relative to that universe and a measured universe profile.
5. **A redesigned critic.**
   - Fixes: the critic accepted only 0.35% of reviews (1.3).
   - Symmetric burden of proof; a rubric summed by code; a threshold set without outcomes; holdings shown; rounds that remember earlier objections; no lessons in the review call.
6. **A typed lesson grammar.**
   - Fixes: lessons about named assets, about cash, and without conditions (1.2.1, 1.4).
   - Each lesson has an asset condition plus an optional state condition, and is symmetric in every field and sign.
   - No asset names; no cash or exposure actions.
7. **Governance driven by measured quantities.**
   - Fixes: governance signals that carried no information (1.3).
   - Storage is decided by the verifier, forgetting by the forward record, the freeze by verification yield, and debate by its measured value.
   - Execution stays within a fixed distance of the base.
8. **A measurement layer.**
   - Fixes: the noise floor and the logging gap (1.6).
   - The base proposal is always computed at the same state.
   - The per-decision ladder, the mechanical counterfactual T(p), playbooks and operations are all logged.
9. **Protocol changes, applied to every arm.**
   - Fixes: same-close data, run 1's canonical order, prefix caching (1.6).
   - Information through t-1 for every system.
   - Random asset orders only.
   - Prefix caching off, if Step 0.3 confirms it is the cause.
   - Jobs abort if `git_dirty`.

### 4.2 What each role sees and does

**Solver**
- Sees exactly BASE's prompt and tools (screener, portfolio status).
- Only when at least one verified lesson applies, it also sees a block "VERIFIED PATTERNS THAT APPLY NOW": at most 3 lessons, each with its evidence line and the assets that match today.
- Outputs a proposal p. In lesson months it is called twice: once without the block (p_base) and once with it (p_mem).
- Change from 2024: no playbook, no empty-memory line, no brief. This removes the presence effect and the second route by which memory entered the decision.

**Critic** (debate months only, at most 2 rounds)
- Sees:
  - the screener;
  - current drifted holdings, with estimated turnover and fees;
  - the proposal p, its overlay preview H(p), and H(EW);
  - the deviation table D = H(p) - H(EW);
  - state brief blocks 1-6;
  - its own previous objection, and what the Solver changed on that asset;
  - the truthful harness text (4.5).
- Outputs four rubric scores (0-4 each), the single largest unjustified deviation (asset, direction, metric, value), and feedback.
- Code sums the scores and accepts if and only if the total is at least tau.
- Change from 2024: no lessons, no `should_store`, and no memory shown to the critic, so memory reaches the decision through one channel only.

**Analyst** (replaces the Reflector; 1 call per month, after outcomes are known)
- Sees:
  - the full brief at t-1 and at t;
  - last month's pre-harness p, executed H(p), and H(EW);
  - per-asset returns relative to the universe EW, with their decision-date screener values (anonymized labels);
  - last month's increments: selection, overlay, debate, memory, fees;
  - a summary of the ledger;
  - the current library with its mechanical evidence;
  - the last 20 rejected hypotheses;
  - the grammar.
- Outputs at most 3 hypotheses written in the grammar, each with a one-sentence rationale that cites brief fields.
- Change from 2024: it grades nothing, cannot name assets, and works relative to the benchmark with knowledge of the harness.

**Curator** (1 call per month, only if there are new hypotheses)
- Sees the library with evidence, the new hypotheses, recent rejections, and the brief.
- Does three things:
  - merges hypotheses whose canonical executable form is identical;
  - chooses at most 2 to send to the verifier this month; its job is now allocating the testing budget;
  - writes the rationale text.
- Change from 2024: it cannot edit an admitted lesson's condition or action, cannot change evidence, and cannot add helpful/harmful credit.

**Verifier** (code, CPU)
- Sees the price panel before t for every universe in the study, including their 2021-2024 formation history, and this cell's own ledger before t.
- Admits, rejects or retires each hypothesis, and logs b, t, n and sign consistency.
- Replaces LLM confirmation.

**Governor** (code)
- Sees verifier output, same-state records and token counts.
- Handles retrieval, the debate gate, the Analyst freeze, the memory stop and the deviation bound.
- Replaces governance driven by critic flags.

### 4.3 The state brief (the student's idea, refined)

New code (`state_brief.py`, reusing feature code from `regime_evidence.py`) computes the brief from closes through t-1 only. It runs to about 400 to 600 tokens and has seven blocks:

1. **Universe profile**, fixed from the 2023-2024 formation window: measured mean dispersion, momentum persistence, average correlation, size and sector concentration. This replaces the hand-assigned labels, and it is what tailors the critic to each portfolio.
2. **Portfolio:**
   - return vs EW and vs H(EW) over 1, 3 and 6 months;
   - drawdown and days since the peak;
   - realized 63-day volatility;
   - drifted holdings, effective N and cash;
   - last turnover and fees year to date.
3. **Harness:**
   - a truthful description;
   - breadth and its multiplier band, now and 3 months ago;
   - whether volatility targeting binds for H(EW) and for H(p);
   - how much cash the harness will add to this proposal;
   - the range of harness scores.
   - There is no trailing harness-signal IC (see 5.8, item 7).
4. **Regime**, each value as a percentile against the universe's own trailing 24 months: DISP, PERSIST3, CORR63, UVOL21, VOLSHOCK, TREND, BREADTH.
5. **Timing:**
   - months since the breadth band last changed;
   - months since the last drawdown trough;
   - holding age of the top-5 positions;
   - months since the last turnover spike.
6. **Track record:**
   - SELECTION and DEBATE increments for the last 6 decisions;
   - the payoff of the agent's own deviation types, with n and t. Examples: weights above 2x EW, zeroed assets, overweights of top-third 1M-Mom names.
7. **Active verified lessons** with their evidence. Only the Analyst and Curator get this block; the critic gets blocks 1-6.

**What the brief can and cannot fix.**
- It fills the "no role sees state" gap, and it lets lessons carry state conditions.
- It cannot fix the noise in credit assignment. A better-informed one-month judgement is still based on one month of data.
- That is why evidence is pooled across portfolios. One portfolio of 15 names cannot verify a realistic signal within the study:

| Months of data needed for t = 3 (closed form, including IC that varies over time) | IC 0.02 | 0.05 | 0.10 | 0.20 |
|---|---|---|---|---|
| 1 universe of 15 names, IC monthly SD 0.10 | 1,832 | 293 | 73 | 18 |
| 8 universes of 15 names, IC monthly SD 0.10 | 426 | 68 | 17 | 4 |
| 8 universes, constant IC | 201 | 32 | 8 | 2 |

So tailoring happens in two places: what each portfolio's critic sees, and which lessons are retrieved. Evidence itself is pooled. We expect almost no universe-specific admissions, and we report the count as the direct answer to "tailor memory to each portfolio".

### 4.4 Memory format, retrieval, verification

**Lesson grammar (JSON):**
```
{"id": "L-0007",
 "asset_cond": [["Vol1M", "bottom"]],            # 1-2 items; field tercile within the universe
 "state_cond": [["DISP", "above"]],              # 0-1 items; vs the universe's trailing 24-month median
 "self_cond":  [],                               # 0-1 items: base weight > 2x EW | base weight = 0 | overweight vs H(EW)
 "action": "overweight",                         # or "underweight"
 "rationale": "...", "proposed_at": "2025-06", "formation_state": {...},
 "status": "queued|admitted|rejected|retired", "evidence": {...}}
```
- **Asset fields:** Mom1M, Mom6M, Vol1M, Px/SMA20, Px/SMA50, Px/SMA200, HScore (the harness score), each usable in both terciles.
- **State features:** DISP, PERSIST3, CORR63, UVOL21, VOLSHOCK, TREND, BREADTH, and portfolio drawdown > 5%.
- **Not allowed:** cash or exposure actions; asset names; conditions on harness IC or momentum crashes; any template that acts against the overlay.
- **Mechanical form T(p).** It is logged every month and never executed.
  - Matched assets' equity weights are multiplied by 1.5 for overweight (a zero weight gets 0.5/N of equity) or by 0.5 for underweight.
  - Equity is then renormalized to the proposal's equity share, so cash is unchanged.

**Retrieval.**
- A lesson is active at t if it is admitted, its state condition holds, and at least one asset matches.
- At most 3 lessons are shown, ranked by t.
- If two lessons push the same asset in opposite directions, both are dropped.

**Verification** (CPU, at most 2 hypotheses per cell per month):
- **Panel:** every (universe, month m, asset) in the study whose next-month return is realized before t, starting from 2021-01.
  - Duplicate ticker-months across universes are removed.
  - The single most recent month is excluded, because the Analyst saw it asset by asset.
- **Outcome:** next-month excess return over the universe EW, in pp.
- **Market-pattern lessons:** regress the excess return on 1[condition] + rank(harness score) + universe x month fixed effects, with standard errors clustered by month.
- **Self-knowledge lessons:** the same test on this cell's own ledger of base proposals. The ledger is warm-started with the 594 logged 2024 base-Solver proposals; these are data from before t.
- **Admit** if and only if all of these hold:
  - t >= 3.0;
  - |b| >= 0.25 pp/month;
  - the sign of b matches the action;
  - at least 12 months in which the condition is true;
  - the sign agrees in at least 2/3 of the universes that have at least 10 matches.
- **Retire** if forward t <= -1.5 over at least 6 condition-true months after admission, or if full-sample t falls below 2.0.
- The library holds at most 8 admitted lessons; the one with the weakest t is evicted.
- A shadow LORD++ decision is logged as a robustness check only.
- **Calibration before the freeze:**
  - Gate G5: run sign-random sham rules through the verifier on 2021-2024 data. If the false-admission rate exceeds the nominal rate, switch to a month-block bootstrap p-value.
  - Gate G4: if the grammar can express fewer than 50% of the 2024 final bullets, widen it for expressiveness only, never for payoff.

### 4.5 Critic text, rubric and calibration

Harness text for the critic, Analyst and Curator (replaces `agents.py:404,407`):
> After you, each non-zero weight is multiplied by a momentum/trend conviction factor (about x0.39 to x2.05, favouring high multi-month momentum and price above the 50- and 200-day averages) and a rank tilt. The portfolio is scaled down if estimated volatility exceeds 25%, then scaled by market breadth (x0.30 to x1.15), and cash is recomputed. Assets left at zero stay at zero. There are no position caps and no drawdown guard. Proposed cash has little effect. Judge relative weights only.

Rubric, each item scored 0-4 and summed by code:
- **C1 evidence:** are the largest over- and underweights vs H(EW) backed by a screener value that the overlay does not already reward? If a deviation only adds momentum or trend, C1 is at most 2.
- **C2 track record:** 0 if the proposal repeats a deviation type with t < -1 in this portfolio's ledger, or contradicts an active verified lesson.
- **C3 state:** 0 if the proposal ignores a material fact in the brief. Example: concentrating into names for which the preview shows the harness will add more than 10% cash.
- **C4 cost:** turnover relative to holdings, judged against the C1 evidence.
- **Symmetric evidence rule:** any requested change, in either direction, must name an asset, a metric and its value.

Calibration: tau is the median round-1 total on the 594 logged 2024 proposals with reconstructed briefs, which targets a 50% accept rate. This uses no outcomes. Freeze it.

### 4.6 Governance (AutoGovern's decision points, regrounded)

Every rule is fixed in advance.

- **Storage.** Verifier admission (4.4). Replaces the critic's `should_store` flag and one-month LLM confirmation.
- **Exposure (new).** Lessons are shown only when their condition holds, and nothing is shown by default. Replaces the always-on playbook.
- **Execution bound (new).** x = H(p_base) + theta (H(p_mem) - H(p_base)), with theta = min(1, 20pp / L1 distance).
- **Memory stop (new).**
  - After at least 4 lesson months, stop showing lessons if the cell's same-state memory value has posterior P(mean < 0) > 0.8, with prior N(0, 0.5^2) pp/month.
  - Keep computing the shadow.
  - Reopen when the posterior drops below 0.5.
- **Forgetting.** The retirement rule in 4.4. Replaces Curator pruning on text-based counts.
- **Freeze.** Replaces a freeze on a demand flag that never fired.
  - If the last 18 hypotheses produced no admission, call the Analyst and Curator only every 3rd month.
  - Any admission reopens.
  - The verifier keeps running.
- **Refinement.** Replaces stopping on critic accepts, which happened 0.35% of the time.
  - Debate runs on decisions 1-3 and on every 3rd decision. These monitoring months give an unbiased estimate of debate's value.
  - In other months it runs only if the mean debate value r(H(p_final)) - r(H(p1)) over monitoring months is at least 0.
  - Within a debate, stop on accept or on a move smaller than 2pp L1. There is no final review.

Equivalence test (like the existing `debater_equiv` tests): with no admitted lessons and debate forced off, SAGE must send byte-identical requests to BASE.

### 4.7 Logging (added to `decisions.jsonl`, in every arm where it applies)

- the brief text and its hash;
- the lesson IDs shown, and each lesson's formation month;
- p and H(p) for every computed option (base, memory, placebo, none);
- T(p_base) and theta;
- rubric scores and total;
- the Analyst's raw and canonical hypotheses;
- verifier statistics and lesson status transitions;
- governor states;
- tokens by role, with measurement-only calls tagged;
- for legacy MEM: the playbook snapshot, the Reflector's lessons and the Curator's operations.

---

## 5. Experiment design

### 5.1 Four studies

| Study | Purpose | Status |
|---|---|---|
| 1. 2024 diagnosis (Step 0 plus Stage 1 GPU) | Mechanisms, controls, noise, calibration | Exploratory; never reported as evidence for SAGE |
| 2. Reflector outcome-bias factorial | Does LLM confirmation follow market direction rather than truth? | Pre-registered separately; controlled experiment |
| 3. Synthetic market with known truth | Can memory learn when there is signal and abstain when there is none? Does the brief help with signals that depend on market state? | Pre-registered; sealed seeds |
| 4. Held-out real markets, Feb 2025 to Oct 2026 | Confirmatory test on real data | Pre-registered |
| Addendum: prospective forward leg from Dec 2026 | The only window nobody has seen | Registered now; reported when available |

**Study 2 design.**
- Use the production ADAP Reflector prompt (candidate checks, `post_task_reflect`) at temperature 0, on constructed months.
- Four factors, fully crossed:
  - lesson truth: the matched assets beat the universe EW by 3pp, or lag it by 3pp;
  - market direction: EW +4% or -4%;
  - framing: absolute returns as in production, or returns relative to EW;
  - lesson direction: caution or conviction.
- 50 scenarios per cell: 800 calls, about 3M tokens.
- Screener values are set so that named assets meet the lesson's condition. Because returns are synthetic, truth and market direction are independent by construction.
- Hypotheses:
  - **B1 (primary):** under absolute framing, P(confirmed | lesson false, market up) - P(confirmed | lesson false, market down) > 0. One-sided, scenario-cluster bootstrap, p < 0.05.
  - **B2:** the market-direction effect is smaller under relative framing (an interaction).
  - **B3:** how well the Reflector discriminates true from false lessons (AUC) under each framing, reported.

**Study 3 design (synthetic market).**
- **Returns.**
  - Stationary block bootstrap (mean block 21 days) of whole-date daily cross-sectional return vectors from the 2023-2024 price snapshot on the cluster.
  - Each asset's daily returns are demeaned and a common market drift is added. Without this, persistently high-drift assets would form an unplanted momentum signal.
  - Fake tickers, random price levels, dates far in the future, and at least 13 months of pre-history for the 365-day lookback.
  - `price_cache.fetch` loads any `ace__<TICKER>__<start>__<end>.pkl`, so no engine change is needed.
- **Size:** 4 universes of 12 names per path, sharing one market path; 24 decisions.
- **Conditions.** The field, sign and onset month are sealed by hash before running.
  - **C0 null:** no planted signal.
  - **C1 aligned with the scaffold:** planted on Mom6M, which the harness uses; mean IC 0.10, monthly SD 0.10. The harness already captures this signal, as in 2024.
  - **C2 orthogonal to the scaffold:** planted on a field the harness does not use (a sealed draw from {Vol1M, Px/SMA20} x sign); mean IC 0.20, SD 0.10; it switches on at a sealed month between decisions 3 and 8.
  - **C3 state-conditional:** an orthogonal field with IC +0.20 when universe dispersion is above its trailing median and -0.20 otherwise, so the unconditional IC is about 0.
- **How a signal is planted:** at each month start, assets in the target tercile get a daily drift of +alpha/21 for the month, and the others get an offsetting drift, so the cross-sectional mean is unchanged.
- **Predicted admission times.**
  - They come from a CPU simulation of the mechanical verifier on fresh generator draws (not the sealed seeds), assuming the right hypothesis is proposed every month.
  - The LLM cannot be faster than this; it can only be slower, if it never proposes the rule.
  - The weak-signal part of the evidence-budget curve (IC 0.02 to 0.10) is a property of the verifier alone and is computed entirely on CPU.
- **Hypothesis generators compared:**
  - the LLM Analyst with the true brief (live);
  - the LLM Analyst with a shuffled brief (live, C3 only);
  - an exhaustive scan of the full grammar with Benjamini-Hochberg correction (CPU);
  - a library of unconditional rules only (CPU).
  - Because the exhaustive scan covers the whole grammar, "LLM vs brute force" is not decided by which library the designer happened to choose.
- **Seeds:** 2 sealed seeds per condition for reporting, and 1 unsealed dev seed (C2, 2 universes) for debugging.

### 5.2 Systems

**No-LLM controls (CPU, every study):** EW, H(EW), the staged overlay, the lambda-sweep of every logged proposal, and sign-random sham rules.

**Study 4 live arms.** All use the identical frozen harness, information through t-1, and prefix caching off if Step 0.3 confirms.

| Arm | Definition | Shadows / replays logged (not executed) | Est. tokens per decision |
|---|---|---|---|
| BASE | `run_monthly --systems baseline` | none | ~5k |
| HARNESS-R | `ReAct/yesharnessgpt.py`, with the same lag-1 protocol | none | ~5k |
| MEM | HARNESS+MEMORY as published, plus logging | Solver with no memory; Solver with placebo memory | ~18k |
| AUTOGOV | The peer's method as published | none | ~26k |
| AUTOGOV-cal | AUTOGOV with the truthful harness text and the calibrated rubric critic; everything else as published | none | ~24k |
| SAGE | Section 4 | See below | ~15k live + ~11k replay |

SAGE's shadows and replays (logged, not executed):
- the base proposal, always;
- a Solver call with a placebo lesson, in lesson months;
- an open-loop replay of the Analyst and Curator with a shuffled brief: the CPU verifier decides admissions, and value comes from a CPU counterfactual on SAGE's base proposals;
- critic rescoring of p_base with no brief, the true brief and a shuffled brief.

Optional (Tier B, only with spare capacity): ADAP and DEBATER+STOP as published, plus QWEN for continuity.

Dropped:
- DUAL and REMO, because their storage rules never fired.
- HARNESS+DEBATER, because it has the same decision logic as DEBATER+STOP.

**Study 3 arms:**
- MEM, with a no-memory shadow, in all conditions;
- SAGE, with a base shadow, in all conditions;
- SAGE with a shuffled brief, in C3 only.

### 5.3 Universes (Study 4)

- **2 bridge universes**, chosen by a size rule that is not tied to 2024 outcomes: the smallest and largest 2024 universes, mag7 and diversified40.
- **6 new baskets** of 12 to 15 names, built by a pre-registered `select_universes.py`:
  - candidates: S&P 500 and 400 members as of 2024-12-31, from an archived constituent list with the source and revision recorded, grouped by GICS industry group, with continuous data from 2021-01;
  - within each group, the top names by 2024 median dollar volume;
  - pick 6 groups by greedy maximin coverage of the standardized 2023-2024 means of PERSIST3, DISP and CORR63, with pairwise Jaccard <= 0.1 among the new baskets and a fixed seed;
  - no ETF universes in the primary analysis;
  - if a name fails preflight, replace it with the next by dollar volume, and disclose the mild survivorship this causes.
- **Contingency**, decided from Step 0 power only: add the next 2 baskets in maximin order.

### 5.4 Periods

- **Development: 2024**, which has been seen. All building, debugging, calibration of tau, and the choice of moderator direction happen here.
- **Held-out: decisions Feb 2025 to Oct 2026.**
  - All of it is after Qwen2.5's release.
  - Honest label: "after the model's training cutoff, partly seen by the authors". The repo holds LLM-plus-harness results from 2023-03-15 to 2026-03-31 (`ReAct/data/FULL/{50, ETFS BONDS, High Growth}`), and D2 ran overlay-only probes on 2025 to Q1 2026.
  - **Sub-window Apr to Oct 2026:** no analysis has been run on it. All primary tests are repeated there and reported whatever the result.
  - Never call any of it "pristine".
- **Forward leg.**
  - Register it now.
  - From the Dec 2026 decision, continue stream 1 of BASE, MEM and SAGE monthly on the 8 universes, at about 0.3M tokens per month.
  - Report it as an addendum.
- **2022 is cut.** It is already in the repo (`ReAct/data/FULL/bear`), and it falls before the training cutoff.

### 5.5 Replicates

- **Three staggered streams per (arm, universe)**, each with its own random label order:
  - start Jan 2025: an EW month, then 21 decisions;
  - start May 2025: 17 decisions;
  - start Sep 2025: 13 decisions.
  - That is 51 decisions per universe and **408 per arm**.
  - Staggering breaks the confound between memory age and calendar month, and it creates variation between the regime in which a lesson formed and the one in which it is applied.
- Two extra streams (starting Mar and Jul 2025) for BASE, MEM and SAGE, only if Step 0.7 finds sigma_shadow > 1.4 pp/month.
- All arms of a (universe, stream) run in the same SLURM job. One duplicate BASE cell (same order) serves as a determinism twin.
- Study 3's replicates are the 2 sealed seeds x 4 universes.

### 5.6 Budget

Cost basis:
- The 2024 campaign used about 39M tokens in 6 jobs, each under 24 h. That is about 6.5M tokens per job, conservatively, or about 13M per job if D2's estimate of 12 h per job holds.
- Per-decision costs scale the 2024 means to universe size: Study 4 has an average N of about 16 (factor 0.8); Study 3 has N = 12 (factor about 0.72).

| Block | Content | Tokens | Jobs at 6.5M |
|---|---|---|---|
| Stage 1 (2024 GPU) | BASE 18 cells; MEM logging rerun 18 cells + none/placebo shadows at 198 states; critic rescoring 594 x 4 | ~12M | 2 |
| Study 2 | 800 Reflector calls | ~3M | 0.5 |
| Study 3 | MEM and SAGE: 4 conditions x 2 seeds x 4 universes x 24 decisions (64 cells); SAGE-shuffled in C3 (8 cells); dev seed | ~24M | 3.5 |
| Study 4 | 6 live arms x 8 universes x 3 streams = 144 cells (408 decisions per arm), shadows and replays included | ~43M | 6.5 |
| **Total** | | **~82M (about 2x 2024)** | **~12.5 sequential; ~6 at 13M/job; 3-5 if concurrency is deterministic** |
| Minimum viable | Stage 1 without the two brief rescoring variants; Study 2; Study 3 with 1 sealed seed; Study 4 on 6 universes with BASE, MEM, AUTOGOV, SAGE (+ shuffled replay) | ~43M | ~6.5 sequential |
| Tier B (optional) | ADAP and DEBATER+STOP in Study 4 | ~15M | 2.3 |

Honest framing of tokens: per decision, SAGE costs about 3x BASE, but about 0.55x AUTOGOV and about 0.7x ADAP. The claim is "governed self-improvement costs less than ungoverned self-improvement", not that it is free.

Throughput: the 2024 runner sent one request at a time. A 1-hour concurrency pilot measures the speed-up. Use concurrency only if a bit-identical comparison passes (one cell run alone vs alongside 3 others), or if the installed vLLM has a batch-invariant mode.

### 5.7 Pre-registered hypotheses

**Rules common to all tests.**
- Unit: a decision (universe, stream, month).
- Outcome: the one-month net return difference in pp, with fees computed from actual pre-trade holdings.
- Same-state estimands are primary. Path-level comparisons are always reported alongside.
- Inference: wild cluster bootstrap-t with Webb 6-point weights, 9,999 draws, null imposed. Clusters are calendar decision months (21 in Study 4) or seed x month (Study 3).
- Robustness checks:
  - two-way clustering (month x universe);
  - month-block permutation;
  - `lmer(d ~ 1 + (1|month) + (1|universe) + (1|universe:stream))`.
- Power (from `power_final.py`, re-estimated after Step 0):
  - with per-decision sigma 1.2 and a month shock of 0.3 pp/month, SE is about 0.09 pp/month and the MDE about 0.23 pp/month (2.8 pp/yr);
  - the 2024 memory effect (-0.45 pp/month) would be detected with power about 1.0, and half of it with power about 0.8.

**Primary family (Holm, FWER 0.05).**

**H1: legacy memory harms at the same state on held-out data.**
- Estimand: d = r(H(p_mem)) - r(H(p_none)) at MEM's states, over all 408 decisions. One-sided.
- Success: Holm-adjusted p < 0.05 and mean < 0.

**H2: governed memory learns when there is signal and abstains when there is none (Study 3).** All three parts must hold (an intersection-union test):
- (a) In C2, the planted rule (same field and direction) is admitted inside the predicted window, from the 10th percentile to the 90th percentile plus 3 months, in both sealed seeds.
- (b) In C2, the mean same-state value r(x) - r(H(p_base)) after admission is above 0. One-sided.
- (c) In C0, no lesson is active in more than 10% of decisions, and there is at most 1 false admission per seed.

**H3: the student's idea. A state brief helps the LLM design better memory (Study 3, C3).**
- Estimand: the mean of [r(H(T_true(p_base))) - r(H(T_shuf(p_base)))]. T_true and T_shuf apply each arm's admitted library mechanically to SAGE-true's logged base proposals. One-sided.
- Success: Holm-adjusted p < 0.05.
- Also reported: whether each arm admitted the conditional rule.

**H4: SAGE does no harm at the same state on held-out data.**
- Estimand: VG = r(x) - r(H(p_base)), with a one-sided 95% lower bound.
- Success: the lower bound is above -0.20 pp/month.
- Always reported with the activation rate, and with the mean VG over active decisions and its CI.
- If activation is below 15% of decisions, the claim is worded "SAGE abstained and did no harm".
- A claim of value requires the active-decision lower bound to be above 0, with at least 60 active decisions.

Why H4 needs the activation rule: at 10% activation, a rule set that loses 1 pp/month whenever it is active still passes the -0.20 margin with probability 0.97 (`power_final.py`). Non-inferiority alone is not a safety result.

**Study 2 primary (registered separately):** B1 above.

**Secondary family (Benjamini-Hochberg, q = 0.10).**
- **S1 Critic informativeness** (the student's idea on real data).
  - Statistic: the mean over months of the within-month Spearman correlation between the round-1 rubric total and r(H(p_base)) - r(H(EW)).
  - Test: true brief > shuffled brief, and true brief > no brief, using rescoring on Study 4's logged proposals.
- **S2 Legacy memory, presence vs content** (Study 4 shadows): presence = placebo minus none; content = real minus placebo.
- **S3 Alignment with the scaffold** (Study 3, C1): legacy memory's same-state value is below 0 when the scaffold already captures the signal.
- **S4 Moderator:** the slope of H1's per-decision effect on PERSIST3 (sign fixed in Step 0.6), with month fixed effects.
- **S5 LLM vs exhaustive hypothesis generation** (Study 3): admission lag and false admissions, LLM-prioritized vs a BH scan of the full grammar.
- **S6 Compliance.**
  - In lesson months, the share of decisions where p_mem - p_base moves the matched assets in the lesson's direction is above 0.5.
  - Also: the value of text-shown lessons vs the mechanical T(p_base) (two-sided).
- **S7 Tokens:** SAGE's governed tokens per decision are at most 0.7 x AUTOGOV's measured cost. This is a deterministic count, reported exactly.
- **S8 Fair test of the peer's method:** the path-level difference AUTOGOV-cal minus AUTOGOV (two-sided), reported with its manipulation checks.
- **S9 Debate value** on SAGE's monitoring months (two-sided).
- **S10 Universe heterogeneity** of the H1 effect (REML tau^2, Q test). Predicted null. No universe-level claim is made unless it rejects.

**Exploratory analyses (labelled as such):**
- the lambda-sweep on Study 4 proposals;
- a regime map of every increment against every brief feature;
- the path-level main table vs HARNESS-R and BASE;
- the Apr to Oct 2026 sub-window;
- the 2024 hypothesis that DUAL-style memory hurts most in diversified, low-volatility universes (universe formation volatility as moderator);
- memory age;
- position bias.

**Manipulation checks.** These decide whether the results can be interpreted, not whether the method succeeded:
- the critic's round-1 accept rate is in [25%, 75%];
- AUTOGOV-cal stores lessons in at least 20% of months;
- the Analyst's parse rate is at least 90%;
- the SAGE-off equivalence test passes;
- the poisoned-future tests pass;
- the determinism twin is bit-identical (otherwise its gap is reported as the noise floor).

**Main table in the paper.**
- Rows: EW, H(EW), HARNESS-R, BASE, MEM, AUTOGOV, AUTOGOV-cal, SAGE.
- Columns: total return, volatility, Sharpe, max drawdown, same-state value added vs base (with CI), activation rate, tokens per decision.

### 5.8 Integrity safeguards

1. **Freeze before any held-out or sealed-synthetic LLM call.**
   - Make a git tag plus SHA-256 hashes of: the code, prompts, grammar and feature code; every constant; the universe list and seeds; the synthetic generator and the hash of its sealed settings; and the analysis script, tested on `diag3/make_fixture.py` and on the dev seeds.
   - Register it with a timestamp (OSF or AsPredicted), and email the advisor and the peer.
2. **Temperature 0 everywhere.** No setting changes after the freeze. Any deviation is logged and reported in an appendix.
3. **No tuning on results.**
   - Constants come from first principles, from 2024 data used without outcomes (tau), or from the unsealed dev seeds.
   - A pre-registered sensitivity grid (deviation bound 10/20/40pp; admission t 2.5/3.0/3.5) is computed offline and never used to choose.
4. **Baselines untouched.**
   - The harness is identical for every arm.
   - MEM and AUTOGOV run as published, plus logging.
   - Protocol changes (lag 1, prefix caching off, any uniform `max_tokens` change) apply to every arm.
5. **No look-ahead.**
   - Every system uses information through t-1.
   - Poisoned-future unit tests replace all prices after t-1 with noise and assert that the screener, brief, verifier, harness and the synthetic signal placement do not change.
   - The verifier uses only rows whose outcome is realized before t.
   - A cell never reads another cell's outputs.
6. **Blind monitoring.** During campaigns, look only at completeness, parse failures, truncations, crashes and tokens, using the audit with return fields masked. Open no returns until all main arms finish.
7. **Make the known 2025 regime impossible to exploit.**
   - no exposure actions;
   - no harness-IC or momentum-crash features in the brief or the grammar;
   - a grammar symmetric in every field and sign;
   - no template that acts against the overlay;
   - bridge universes chosen by size;
   - no "equal weight is a valid answer" framing for the Solver.
8. **Replicate hygiene:** random orders only; jobs abort if `git_dirty`; a determinism twin.
9. **Report everything:** every hypothesis, arm and window, with effect sizes and CIs, including failures.
10. **Disclose:**
    - 2024 was used for design;
    - the repo holds LLM results through 2026-03 and for 2022;
    - D2 looked at 2025 overlay results;
    - the critic prompt was revised on 2024-Q1 debug runs;
    - run 1 used a dirty tree and canonical order;
    - the REACT and HARNESS-R fallbacks to EW;
    - same-close execution in paper 1;
    - the measured serving nondeterminism.

---

## 6. How the paper reads under each likely outcome

Patterns can co-occur, so the rough priors below do not sum to 100%.

**A. Abstention plus mechanism (~50%)**
- What it looks like: B1, H1 and H2 hold; H4 holds at low activation ("abstained"); H3 and S1 are weak or null.
- Headline: "LLM self-assessed memory confirms lessons by market direction, not truth (Study 2). Its memory degrades a strong scaffold out of sample, and in a synthetic market where the scaffold already captures the signal. Replacing self-assessment with pooled verification removes the harm, learns planted signals at the predicted time, and abstains on realistic real-data signals it cannot verify within two years."
- For the peer's paper: under weak feedback, ReMo and AutoGovern need governance signals calibrated to outcomes.

**B. Conditional value (~15-20%)**
- What it looks like: pattern A, plus H4's active-decision bound above 0, or S4 locating where memory pays.
- Headline: "Verified, state-conditional memory adds value in measurable states, and they can be found online with bounded risk."

**C. The student's mechanism (~25%, inside A or B)**
- What it looks like: H3 holds, S1 holds, or both.
- Headline: "A state brief makes the LLM a better designer of memory and a more informative critic." This directly supports tailoring the critic and Curator.

**D. The legacy harm does not replicate (~25%)**
- What it looks like: H1 fails and S3 holds.
- Headline: "2024's memory penalty depended on the regime: memory hurts when the scaffold already captures the signal (Study 3, C1 vs C2)." The shrinkage from development to test is itself a warning about one-year agent evaluations.

**E. Synthetic learning fails (~15%)**
- What it looks like: H2 fails.
- Each cause can be diagnosed, and each is an honest negative result about LLM memory:
  - the exhaustive scan admits the rule but the LLM never proposes it: hypothesis generation is the bottleneck;
  - the Solver ignores admitted lessons: compliance (S6) is the bottleneck;
  - nothing is admitted: the threshold exceeds the evidence budget.

**F. SAGE harms (~10%)**
- What it looks like: H4 fails.
- Reading: false activations under a regime shift. The 20pp bound caps the losses; report them as a caution about statistical governance under non-stationarity.

**The honest version if memory still does not beat the harness.** This is pattern A, the most likely one.
- A one-month cross-sectional signal has a standard error of 0.16 to 0.41, while real effects are 0.02 to 0.05. So there is nothing for cross-task memory to learn within a year.
- Self-assessed memory turns noise into confident rules. Those rules perturb a strong rule-based policy and make it more sensitive to asset order.
- The right governor detects this and stands down at a known cost, and it still learns when a real signal exists.
- "Beats HARNESS" is never claimed unless H4's active-decision bound is above zero.

---

## 7. Risks, and what to cut first

**Risks and mitigations.**
1. **Null results everywhere.**
   - Studies 2 and 3 carry the paper regardless of the held-out result.
   - Same-state pairing gives an MDE of about 0.23 pp/month, and MDEs are reported.
   - Extra streams or universes are added by a rule based only on noise, before the held-out run.
2. **Leakage and design contamination.** 2025 to Q1 2026 has already been seen. Mitigations:
   - the design rules in 5.8, item 7;
   - the Apr to Oct 2026 sub-window;
   - the forward leg;
   - the poisoned-future tests;
   - full disclosure.
3. **Engineering load for one student.**
   - Reuse what exists: the structure of `autogov_v2.decision_fn`, the `accounting` logger, the stateless `ConvictionHarness.apply`, the feature code in `regime_evidence.py`, and cell-level resume.
   - Only two new prompts (rubric critic, Analyst) plus a revised Curator.
   - Build and test the verifier on CPU first.
4. **Serving nondeterminism.** Step 0.3, prefix caching off, the determinism twin, and same-job scheduling.
5. **The Solver ignores lessons.** Measure compliance (S6) on the dev seed and in the pilot, and report it.
6. **"Synthetic is a toy."** It uses real return blocks, the real screener, the real harness and the real agents. Its role is a control where the truth is known, not a performance claim.
7. **Look-ahead bugs in new features.** The poisoned-future tests are mandatory before the freeze.

**What to cut if time or compute runs short (first cut first):**
1. Tier B arms (ADAP, DEBATER+STOP) and QWEN.
2. HARNESS-R in Study 4 (BASE stays).
3. The forward leg (register it anyway).
4. Critic rescoring in Study 4 (keep the 2024 rescoring).
5. Study 4 universes, from 8 down to 6.
6. AUTOGOV-cal (keep the original AUTOGOV).
7. The second sealed seed in Study 3 (keep C0, C1 and C2 with MEM and SAGE, and C3 with the shuffled arm).
8. The brief-variant rescoring in Stage 1.

**Never cut:**
- Step 0;
- Study 2;
- Study 3 conditions C0 to C2 with MEM and SAGE;
- Study 4's BASE, MEM (with shadows), AUTOGOV and SAGE;
- the pre-registration and the integrity safeguards.

---

## 8. To-do list for the next two weeks

**Week 1 (no GPU except the pilots)**
1. Pull the Step 0 files into a cluster working directory, and copy the scratch scripts there.
2. Write `gates.md` with every Step 0 decision rule from section 3, and commit it with a timestamp before running anything.
3. Run 0.1 (dirty patch), 0.2 (fallback counts) and 0.3 (first-divergence audit). Record each outcome against its gate.
4. Run `harness_neutral.py` for 6 universes x 3 seeds, and write `ladder.py` (ladder plus lambda-sweep) on the price cache (0.4).
5. Run `regime_evidence.py` in its three variants, plus `memory_diag.py` and `lesson_backtest.py` (0.5 to 0.7). Fill in the measured noise components and rerun `power_final.py` with them.
6. Run the 2-cell determinism pilot (prefix caching on vs off) and the 1-hour concurrency pilot.
7. Draft the Study 2 materials (scenario generator, 800 prompts) and its one-page pre-registration.

**Week 2 (build, plus Stage 1 GPU jobs)**
8. Add an `--info_lag 1` option to the screener, harness and engine, and to the ReAct HARNESS-R script. Add the logging fields from 4.7. On a short 2024 smoke run, check with prompt hashes that the logging changes no request.
9. Submit the Stage 1 jobs: BASE on 2024, the MEM logging rerun with none/placebo shadows, and Study 2 (after its registration).
10. Build `state_brief.py` and the poisoned-future test. Reconstruct briefs for the 594 logged round-1 proposals. Write the rubric critic prompt, submit the critic rescoring job, and set tau from round-1 totals only.
11. Build the CPU verifier. Run the sham calibration (gate G5) and check how many 2024 bullets the grammar can express (gate G4).
12. Build the synthetic generator (block bootstrap, demeaning, planted signals, fake tickers). Run the verifier simulation that produces the predicted admission windows, and seal the Study 3 settings by hash.
13. Write `select_universes.py`, obtain the archived 2024-12-31 constituent list, and run preflight on the chosen baskets.
14. Start the pre-registration document: hypotheses H1-H4 and S1-S10, thresholds, the analysis script, disclosures, and the forward-leg plan.

After week 2: write the Analyst and Curator prompts, build the SAGE decision function and its equivalence test, run the dev-seed synthetic run, freeze and register, then launch the Study 3 and Study 4 jobs.
