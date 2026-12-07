# Second submission: research plan (short version)

This is the short version. The full plan (889 lines, with every decision rule, file path and power calculation) is at
`research/docs/plan_full.md`.

Nothing in the repo has been changed and no jobs have been run.

---

## 1. Diagnosis

### 1.1 Why ADAP doesn't beat HARNESS

**The gap isn't real yet.**
- ADAP minus HARNESS is -3.75pp, inside the noise. Two systems with the same decision logic already differ by 4.91pp.
- HARNESS also comes from a different script (`ReAct/yesharnessgpt.py`), so the comparison also changes code paths.
- Pooled debate (50.35%) vs HARNESS (51.44%) shows the same thing.

**"Is the harness too strong?" Half right.**
- **Exposure (how much is invested): the harness decides this, not the LLM.**
  - The harness never reads the LLM's CASH.
  - When portfolio volatility is above 25%, the harness rescales the whole portfolio to exactly 22% volatility, whatever the LLM proposed. That happens in 9 of 11 months in mag7.
  - Example: a 0%-cash proposal of NVDA 60 / META 40 actually executes with 39% cash.
- **Selection (which assets, at what relative weight): the LLM still decides this.**
  - An asset the LLM leaves out stays at zero.
  - The ranking of proposals survives the overlay (Spearman 0.83 to 0.93).

**The harness alone is a strong strategy in 2024.**
- If you give the harness plain equal weight with no LLM, which we call H(EW), the mag7 numbers are:

  | | EW | H(EW) | HARNESS |
  |---|---|---|---|
  | mag7 return | 64.38% | 71.11% | 73.76% |

- So the LLM adds about 2.65pp on top of the harness, which isn't established at 3 runs.
- These numbers come from older local prices and must be recomputed on the cluster price cache.

**Memory pushes on the wrong lever.**
- Its caution shows up as cash, which the harness erases.
- It also shows up as diversification, which dilutes the winners in a momentum year.

**The critic misunderstands the harness.**
- It is told the harness has "position caps, drawdown limits" (`ace_harness/agents.py:404`). It has neither.
- Its "argue for more conviction" criteria (momentum across windows, price above both SMAs, breadth) are the overlay's own inputs. Momentum gets counted twice.

**Fix: don't weaken the harness.** Weakening it would be rigging. Instead:
1. Keep the harness identical for every system.
2. Report every system as an increment over H(EW) and over a matched in-codebase BASE.
3. Aim memory only at what the LLM controls, which is selection.
4. Tell every role the truth about the harness.

### 1.2 Why memory hurts (ranked)

1. **One month is a terrible teacher.**
   - The Reflector judges one month of absolute returns.
   - A one-month cross-sectional signal has a standard error of 0.16 to 0.41. Real monthly stock signals are around 0.02 to 0.05.
   - So a rule like "size up when 6M momentum > 15%" gets "confirmed" in any month the market rose.
   - The Reflector is also told to hunt for "double-digit" missed winners (`agents.py:508`), which invites hindsight.
2. **Lessons repeat the harness.** Lessons are written in screener fields, and those are the same inputs the harness already sizes on. The only new information is last month's returns.
3. **Credit goes to the wrong step.** The Reflector grades the post-harness weights as if the Solver had chosen them.
4. **Memory is always on.**
   - 5 to 13 bullets sit in every Solver prompt whether or not they apply.
   - In month 1 there is a "memory is empty" line.
   - All 10 Solver truncations happened in cells that show memory every month.
   - Memory systems are more sensitive to asset order: run-to-run SD 8.49pp vs 6.43pp without memory (p about 0.04).
5. **Lessons gain authority they haven't earned, and lose evidence they have.**
   - The Curator gives "helpful" credit when a lesson merely agrees with a bullet in wording.
   - Its "MERGE FIRST" rewrites reset ADAP's evidence. That is why ADAP's memory was hidden in 153 of 198 months.
6. **Memory changes the critic.**
   - All 11 critic accepts happened in systems where the critic saw memory.
   - There were 0 accepts in 1,386 memoryless reviews (p about 0.002).

About 2.5 of the 5.5pp memory loss lines up with lower volatility. The rest is worse selection or timing.

### 1.3 Which universes?

**2024 cannot answer this, and the paper shouldn't pretend it can.**
- Memory's harm does not differ significantly across universes (Cochran Q = 2.3 on 5 df).
- The six universes overlap heavily: NVDA, AMZN and META are in all six.
- There is one 12-month path, and the universe labels were assigned by hand.
- Detecting a 5pp per-universe effect would take about 35 runs per arm.

**One lead to test (not a claim):** DUAL's two outlier cells are balanced15 and diversified40. Those are the most diversified universes, have the lowest volatility, and are the only ones with energy names.

**Universe evidence has to come from new data.** That means new universes chosen by measured profile, and regime features measured month by month.

### 1.4 Governance never switched on

- The critic accepted 11 of 3,155 reviews (0.35%).
- ReMo and AutoGovern stored critic lessons in 4 of 198 months.
- The freeze never fired.
- REMO and AUTOGOV traded identically in all three tech18 runs.

So none of AutoGovern's three decision points (refine, store, freeze) was actually exercised in 2024.

---

## 2. Thesis

Self-improving LLM memory fails under noisy feedback because the agent grades its own lessons with one-shot judgements. Those judgements follow the market's direction, not whether the lesson is true.

The fix:
- The LLM reads the portfolio state and proposes conditional lessons.
- Pooled, benchmark-relative statistics decide which lessons act.

With that fix, memory:
- stops hurting a strong scaffold when there is nothing to learn;
- learns real signals when they exist, at a time we can predict in advance.

Working title: *When Experience Misleads: Governing LLM Agent Memory under Weak Feedback.*

In the peer's paper, finance becomes the weak-feedback stress test of ReMo and AutoGovern.

---

## 3. The method: SAGE (State-Aware, evidence-Governed Experience)

SAGE is ADAP's successor. It keeps ADAP's right idea (store only what outcomes support) and replaces the three parts that broke.

**Principle:**
- The LLM reads state, proposes hypotheses and critiques proposals.
- Code assigns credit.
- With no verified lesson active, SAGE is exactly BASE.

| Role | What it sees | What it does | Change from 2024 |
|---|---|---|---|
| Solver | BASE's exact prompt. In addition, only when a verified lesson applies today: at most 3 lessons, each with its evidence and the assets it matches. | Proposes weights. | No always-on playbook, and no "memory is empty" line. |
| Critic | Screener; current holdings, turnover and fees; a preview of what the harness will do to the proposal; the state brief; its own previous objection; a truthful description of the harness. | Scores a 4-item rubric (evidence, track record, state, cost). Code sums the scores and accepts above a threshold. | Same burden of proof in both directions. Threshold set to about a 50% accept rate, without looking at returns. No lessons in the review call. |
| Analyst (replaces Reflector) | The state brief before and after the month; returns relative to equal weight; what the harness added; the current library. | Proposes at most 3 conditional rules, e.g. "when dispersion is high, overweight low-volatility names". | Grades nothing. No asset names, no cash actions. |
| Curator | The library, new hypotheses, recent rejections. | Merges exact duplicates and picks at most 2 hypotheses to test this month. | Cannot edit evidence or award credit. |
| Verifier (code) | Every universe's price history before the decision date, 2021 onward. | A pooled regression of next-month return relative to EW, controlling for the harness score. Admits a rule if t >= 3, the effect is at least 0.25pp/month, and its sign is consistent across universes. | Replaces LLM "confirmation". |
| Governor (code) | Verifier output, same-state comparisons, tokens. | Shows a lesson only when its condition holds now. Caps how far memory can move a portfolio (20pp). Turns memory off if it is losing at the same state. Runs debate only if debate has measurably paid. | Replaces governance driven by critic flags. |

**Your idea, the state brief, is the core of SAGE.** It is 400 to 600 tokens, built from prices through the previous day only, and goes to the critic, Analyst and Curator. It has these blocks:
- **Universe profile.** Measured dispersion, momentum persistence and correlation, which replace the hand-assigned labels.
- **Portfolio.** Return vs EW and vs H(EW), drawdown, volatility, holdings, turnover.
- **Harness state.** Is vol targeting binding? How much cash will the harness add to this proposal?
- **Regime.** Each feature as a percentile against the universe's own last 24 months.
- **Timing.** Months since the last regime change or drawdown trough, and holding ages.
- **Track record.** What the agent's own kinds of deviation have paid.

**The caveat on the brief.** A better-informed judgement based on one month is still based on one month. So:
- the brief decides **what** lessons get proposed and **when** they apply;
- pooled evidence decides **whether** a lesson is true.

**How SAGE maps onto AutoGovern.**

| AutoGovern decision point | In SAGE |
|---|---|
| store | verifier admission |
| refine | debate only when it has measurably paid |
| freeze | slow the Analyst when nothing gets admitted |

So SAGE plugs straight into the peer's framework.

---

## 4. Evidence: four studies

| # | Study | Question | Cost |
|---|---|---|---|
| 1 | 2024 diagnosis (CPU on existing logs, plus 2 GPU jobs) | Mechanisms, controls, noise, critic calibration | ~12M tokens |
| 2 | **Reflector outcome-bias experiment** | Does the Reflector "confirm" false lessons when the market goes up? | ~3M tokens (800 calls) |
| 3 | **Synthetic market with known truth** | Does memory learn when there is a signal and abstain when there isn't? Does the state brief help when the signal depends on the regime? | ~24M tokens |
| 4 | Held-out real data, decisions Feb 2025 to Oct 2026 | The confirmatory test | ~43M tokens |

### Study 2: Reflector outcome bias

This is probably the single most standout result, and it is the cheapest.

- **Design.** We build months where we control everything:
  - whether the lesson is true;
  - whether the market went up or down;
  - whether returns are shown absolute or relative to equal weight;
  - whether the lesson is cautious or aggressive.
- **Prediction.** The Reflector confirms false lessons more often in up months.
- **Why it matters.** This would explain ADAP's failure. It also applies to any agent memory with noisy rewards: Reflexion, ExpeL, ACE, ReMo.

### Study 3: synthetic market with known truth

- **Setup.**
  - Real 2023-24 daily return blocks, resampled.
  - Fake tickers, run through the real screener, the real harness and the real agents.
  - We plant signals whose strength and start date are sealed in advance.
- **Four conditions.**

  | Condition | Planted signal | What it tests |
  |---|---|---|
  | C0 | None | Memory should abstain. |
  | C1 | A signal the harness already uses (momentum) | Like 2024. Tests whether legacy memory fights it. |
  | C2 | A signal the harness ignores | Memory should learn it on schedule. |
  | C3 | A signal that flips with dispersion | Your idea: does the true brief beat a shuffled brief? |

- **Fair comparison.** The LLM's hypotheses are compared against an exhaustive scan of the whole rule grammar. So "LLM vs brute force" is not decided by design.

### Study 4: held-out real data

- **Arms:** BASE, HARNESS, MEM (legacy memory), AUTOGOV as published, AUTOGOV with a calibrated critic, and SAGE.
- **Universes: 8.**
  - 2 bridge universes: mag7 and diversified40, chosen by size.
  - 6 new baskets, picked by a pre-registered script to cover different measured profiles (momentum persistence, dispersion, correlation), with little overlap between baskets.
- **Streams.** 3 staggered start dates (Jan, May, Sep 2025), so memory age and calendar month stop being the same thing. That gives 408 decisions per arm.
- **Same-state pairs.**
  - Every month we also compute what the base Solver would have done at that exact state.
  - Each comparison is then a paired, per-decision difference instead of a whole-path return.
  - The smallest detectable effect is about 2.8pp/yr. The 2024 memory effect would be detected with power about 1.0.
- **Pre-registered hypotheses.**

  | | Hypothesis |
  |---|---|
  | H1 | Legacy memory hurts at the same state. |
  | H2 | SAGE learns planted signals and abstains on the null. |
  | H3 | The state brief helps SAGE learn the regime-dependent signal. |
  | H4 | SAGE does no harm. |

  - H4 is always reported with how often SAGE actually acted. "Did no harm" by rarely acting is not a safety claim.
- **Universe and regime question.** Answered by regressing the per-decision memory effect on measured regime features, with momentum persistence fixed in advance as the main moderator.

---

## 5. Problems in the 2024 setup to fix or disclose

1. **2025 is not unseen.**
   - The repo already has LLM-plus-harness results from 2023-03 to 2026-03, and a 2022 bear-market set (`ReAct/data/FULL/`).
   - We also know the harness overlay alone lost 6 to 22pp against EW in 2025.
   - The honest label is "after the model's training cutoff, partly seen by the authors".
   - The design must make that knowledge impossible to exploit: no cash/exposure actions, and no rules that lean against the overlay.
   - Truly unseen: decisions Apr to Oct 2026 (reported separately), plus a forward leg from Dec 2026.
2. **REACT is probably plain equal weight in all 6 universes.**
   - Its run SD is 0.00 everywhere, and it falls back to 100/N.
   - HARNESS's own script can also fall back to equal weight, which the harness turns into H(EW). These fallbacks were never counted.
3. **Run 1 is different from runs 2 and 3.**
   - It used the canonical asset order, with NVDA among the first three labels, and a dirty tree.
   - Harness-based LLM systems average +3.5pp higher in run 1 (HARNESS+MEMORY +9.6pp). QWEN and REACT don't.
   - This may be a position bias.
4. **Signals and trades use the same day's close.** This is a small look-ahead. Fix: every system uses information through the previous day.
5. **The noise floor probably comes from vLLM prefix caching.**
   - In mag7, REMO and AUTOGOV sent identical requests yet ended about 9pp apart in one run.
   - Temperature stays at 0.0. This is a server flag, checked with a 2-cell pilot.
6. **The memory content was never logged.** The shown playbook, the Reflector lessons and the Curator operations were not saved, so a logging rerun is needed.

---

## 6. Likely outcomes, honestly

| Outcome | Rough chance | Headline |
|---|---|---|
| A. Abstention plus mechanism | ~50% | The Reflector confirms by market direction. Legacy memory hurts out of sample. SAGE removes the harm, learns planted signals on schedule, and mostly abstains on real stocks. |
| B. Conditional value | 15-20% | Verified state-conditional memory adds value in states we can measure. |
| C. Your mechanism holds | ~25% (inside A or B) | The state brief makes the critic more informative and memory better designed. |
| D. Legacy harm doesn't replicate | ~25% | 2024's memory penalty depended on the regime: memory hurts when the scaffold already captures the signal. |
| E. Synthetic learning fails | ~15% | Each cause can be diagnosed (the LLM never proposes the rule, the Solver ignores it, or the bar is too high). |
| F. SAGE harms | ~10% | The 20pp cap limits the damage. Report it as a caution. |

**The plain truth.** No honest plan can promise "our system beats the harness on real stocks". On real monthly stock data a verifiable signal is rare, so SAGE will probably abstain most of the time.

What makes the paper stand out:
- the outcome-bias mechanism (Study 2);
- the known-truth market (Study 3);
- a governor that knows when to stand down.

We claim "beats HARNESS" only if the active-decision bound is above zero.

---

## 7. Scope and budget

The 2024 campaign used ~39M tokens in 6 jobs.

| Version | Content | Tokens | 24h jobs |
|---|---|---|---|
| Full | Everything above | ~82M | ~12.5 sequential |
| **Minimum viable (recommended)** | Step 0; Study 2; Study 3 with 1 sealed seed; Study 4 on 6 universes with BASE, MEM, AUTOGOV, SAGE | ~43M | ~6.5 |

**Token claim, honestly.** Per decision, SAGE costs about 3x BASE, about 0.55x AUTOGOV and about 0.7x ADAP. So the claim is "governed self-improvement costs less than ungoverned", not that it is free.

**New code needed:**
- `state_brief.py`
- the verifier
- a rubric critic prompt and an Analyst prompt
- a revised Curator
- a synthetic price generator
- `select_universes.py`
- extra logging
- a lag-1 option

---

## 8. First two weeks

**Week 1 (CPU only, plus two short pilots)**
1. Pull the Step 0 files from the cluster (section 9).
2. Write `gates.md`, every decision rule written down before any analysis, and commit it.
3. Run the cheap checks:

   | Check | What it does |
   |---|---|
   | dirty-patch read | inspect run 1's uncommitted changes |
   | fallback counts | count equal-weight fallbacks (REACT, HARNESS, ace cells) |
   | first-divergence audit | find where logically identical pairs split |
   | no-LLM ladder | EW -> H(EW) -> HARNESS -> debate -> memory, per decision, on all 6 universes |
   | memory mechanism | exposure vs selection split, and confirmation rate vs market return |
   | regime features | per-decision regime features and noise |

4. Run the prefix-caching determinism pilot and a concurrency pilot.
5. Draft the Study 2 materials and its one-page pre-registration.

**Week 2 (build, plus the first GPU jobs)**
6. Add the lag-1 option and the extra logging. Verify with prompt hashes that they change no request.
7. Submit: BASE on 2024, the legacy-memory logging rerun with no-memory and placebo shadows, and Study 2.
8. Build `state_brief.py` with a "poisoned future" test (scramble all prices after t-1 and check that nothing changes).
9. Write the rubric critic and set its threshold from 2024 proposals without returns.
10. Build the verifier and calibrate it on sham rules.
11. Build the synthetic generator and seal the Study 3 settings by hash.
12. Write `select_universes.py`.
13. Start the pre-registration.

---

## 9. Step 0 files to pull from the cluster (`$C = campaign_2024`)

- **Decision logs:** `$C/run{1,2,3}/<universe>/<system>/monthly_*_decisions.jsonl`
- **Per-cell sidecars:** `*_manifest.json`, `*_results.json`, `*_playbook.txt`, `*_evidence.json`, `*_tokens.json`
- **ReAct-script cells:** `$C/run*/<universe>/{harness,qwen,react}/*_results_raw.json`
- **Prices:** `$C/price_cache/ace__<TICKER>__2023-01-01__2025-01-01.pkl`
- **Run 1 provenance:** `run1/git_diff_<job>.patch`, `ASSET_ORDER`, `RUN_CONFIG`, `ENV_<job>.txt`, the run logs, and `sacct` timings for the 6 jobs
- **Results tables:** the real run-2 and run-3 per-cell tables

The Step 0 scripts are already written. They were tested only on synthetic data in the cluster's file formats, so expect small fixes on first real use:
- `memory_diag.py`
- `lesson_backtest.py`
- `harness_neutral.py`
- `harness_sim.py`
- `diag3/regime_evidence.py`

They are all in `research/step0/` (rebuilt after the scratch folder was wiped).
