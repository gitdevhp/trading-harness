# Finance material: what changed from the draft, and why

Fact ids (F###) and claim ids (C##) refer to `paper/finance_facts.md`. The draft is `paper/finance_extension_v_user.tex`.

## New files

- `finance_section.tex`: subsection 5.4 for the peer paper, "Stress Test: Governance Without a Verifiable Signal". About 770 words of prose plus one table (Table 5). It goes right after Section 5.3 (AutoGovern results).
- `finance_appendix.tex`: appendix section "Financial Portfolio Management Stress Test", with 11 subsections and 12 tables.
- `finance_standalone.tex` and `finance_standalone.pdf`: a wrapper you can compile and send. Run `pdflatex finance_standalone` twice from `paper/`. It compiles with no errors, no overfull boxes and no undefined references. Page count: the main section takes pages 1 and 2 (about 1.3 pages of text plus the table, under a 3-line note at the top). The appendix takes pages 3 to 13, about 10.5 pages.
- `note_to_peer.md`: a short message you can send to the peer.

## The framing changed

The draft was a separate "extension" section. It had its own Findings F1 to F9 and argued that debate and memory work in some market regimes and not others. The new section is a stress test of the peer's own thesis (F030): AutoGovern governs self-improvement using signals the critic can see (F031), so the obvious place to test it is a domain where the critic has nothing it can check. Monthly portfolio management is that domain. The results line up with the peer's vocabulary as follows.

1. The governance signals almost never fire. The critic accepted 11 of 3,155 reviews (F141). AutoGovern stored no critic lesson, its early stop fired twice and its freeze never triggered (F240 to F242). The 224 lessons that could be tested carry no signal (F149, F151).
2. The marginal value of refinement and memory is zero or negative, or cannot be told apart from zero (F117 to F119, F155, F198).
3. Governance still saves tokens without losing return (F091, F095), but the savings do not come from AutoGovern's critic signals (F093).
4. A pre-registered test shows that one month of returns does not let the Reflector verify a lesson (F212, F217, F218). B1 failed, and the section says so.
5. Prefix caching made identical runs diverge (F175, F177, F181, F183).

The section ends on the boundary condition: governance needs a signal that can verify marginal value, and without one the right decision is to stop spending.

## System names

The caps names stay in the tables. The peer's terms are introduced once, in the Setup paragraph and in Table 7:

| System | Peer term |
|---|---|
| HARNESS | single attempt, in FinanceHarness's role (F019) |
| HARNESS+DEBATER | refinement only (F020) |
| HARNESS+MEMORY | memory only (F021) |
| DUAL | stores every month, no admission (F022) |
| REMO | ReMo, Algorithm 1 (F023) |
| AUTOGOV | AutoGovern, Algorithm 2 (F024) |
| ADAP | AutoGovern with outcome-grounded storage (F025) |
| DEBATER+STOP | refinement only with ADAP's stops (F026) |

BASE, EW and H(EW) are new rows (F015, F116, F126).

## Changes, claim by claim

- C01 (ReMo "reduces token expenditure"): removed. The 38% saving belongs to AutoGovern, measured against ReMo (F028, F029). The new text cites it as "the 38% average saving of Section 5.3".
- C02 (intro summary): replaced. The old summary said debate helps in high-dispersion markets and that ADAP has the smallest spread. The new findings are listed above. The appendix states that ADAP's spread, 3.19, is close to its memoryless twin's, 3.30 (F086), and that ADAP's Solver saw memory in 45 of 198 months (F247).
- C03 and C07 (REACT as a ReAct loop): the row is relabelled "EW (REACT)" with a footnote. REACT fell back to equal weight in 197 of 198 months, which is the registered relabel (F105, F107). Its 38.81% is reported as the equal-weight benchmark, with the highest Sharpe of any row (F044). The reasoning-loop interpretation is dropped.
- C04 ("rerunning would reproduce every number exactly"): replaced by the determinism results. With prefix caching on, runs are not reproducible (F175, F181, F110). With caching off, the pilot cell is bit-identical (F177).
- C05 and C16 (what the run spread measures, and the variance paragraph): the spread now mixes serving noise with label-order effects, including the run-1 position bias (F163, F164, F183, F188). Differences in spread between systems are not interpreted. The claims about "slightly different replies", memory states amplifying noise, and mag7 being low dispersion are dropped (F037).
- C06 and C20 (the "5 pp" noise rule): dropped. The appendix reports the registered BASE gate: band 4.789 pp, BASE minus HARNESS -3.005, both rows stay (F190). The logically identical pair's own gap of 4.911 has t = 2.01 (F194). The server noise is attributed to prefix caching (F175, F177).
- C08 ("degrades significantly"): dropped. QWEN trails EW in all six universes, by 0.73 to 15.13 pp (F077).
- C09 (the harness narrative): replaced by the registered framing, "a rule-based strategy plus an LLM increment" (F115). H(EW) returns 42.38% with no LLM and supplies 28.3% of HARNESS's lead over EW (F127, F128). SELECTION is 0.76 [-0.76, 2.33] (F118). HARNESS minus H(EW) has a CI containing 0 in all six universes (F114).
- C10 and C25 ("debate is the dominant extension", comparisons against HARNESS only): replaced. DEBATE is 0.33 [-0.08, 0.74] (F119). BASE now sits next to HARNESS, and comparisons against BASE are given as descriptive (F102, F190). The logically identical pair's DEBATE estimates differ by 0.27 (F120).
- C11, C12, C14, C21, C26 (dispersion, rotation and regime stories; universe labels): all dropped. Universes are now described by composition and by their measured 2023 profiles (F036 to F041), and NVDA's membership in all six is stated. The appendix says 2024 supports no regime claim: 2 of 49 slopes reach p < 0.05, one of them on the placebo pair (F159), and the registered PERSIST3 slope has t = -0.865 (F161).
- C13 (memory penalty of 5.53 pp): kept as the campaign number. It is now set against the identical-code rerun (49.68%, rerun minus HARNESS -1.76; F183, F185, F186), the per-decision gap (-0.38 [-1.11, 0.36] permutation; F155) and the same-state shadows (-0.078 [-0.669, 0.506], exploratory; F198).
- C15 (interference mechanism): dropped. The new text keeps what was measured. DUAL, REMO and AUTOGOV trail HARNESS+DEBATER per decision with CIs that exclude 0 (month-block permutation, all runs; F155). The loss is in selection (F136). Without run 1, only REMO's CI excludes 0 (F156, F158). The new text mentions the 11 monthly clusters each time this result carries weight.
- C17 and C24 ("26% vs 38%"): dropped. The matching pair is AUTOGOV vs REMO, and AUTOGOV uses 0.6% more tokens (F093). ADAP's 25.9% saving against DUAL is reported as its own comparison (F091).
- C18 ("useful experiences continue to arrive"): replaced. The critic marked lessons new every month (F242), yet 0 of 224 testable rules passed (F149).
- C19 and C22 ("realized returns confirm a lesson", "evidence-gated memory"): replaced by "the Reflector judges that the next month's returns confirm it" (F025, F027), followed by the Study 2 results (F212, F217, F218) and the 2024 check, r = 0.132, p = 0.23 (F147). The appendix says ADAP stays close to DEBATER+STOP because the two executed identical weights until ADAP's memory first became visible (F137, F247). It does not explain why ADAP's memory stayed hidden (F267).
- C23 (regime-detection governor): replaced by the planned design. It covers verified, state-conditional lessons (F254 to F256), the synthetic market (F257) and the held-out 2025-26 study (F258, F261). Every item is labelled as planned.

## Numbers that changed or were added

- H(EW) is 42.38% and HARNESS 51.44%, taken from the two-decimal sources. The one-decimal 42.40% and 51.45% are not used (F127, F265).
- EW is 38.82% in Table 5, from the Step 0.8 backtest. The appendix keeps the campaign's REACT row at 38.81% and explains the difference in a footnote (F044, F107, F127).
- New rows: EW and H(EW) (F126), BASE (F191, F192, F100), and the HARNESS+MEMORY rerun (F183, F184, F187).
- Memory gaps with all runs use month-block permutation as the primary method, because the placebo rejection rate was 14%. The wild bootstrap CIs are shown next to them. Without run 1, the wild bootstrap is primary (F154 to F156).
- The token table gains a BASE column and a "Relative to BASE" row (F100, F101).
- Not shown: H(EW)'s cross-universe Sharpe and the run SDs of BASE and the rerun. The fact sheet has no value for them, so those cells are blank.

## Removed

- The six per-universe tables of all metrics. One per-universe total-return table replaces them (Table 9). It adds EW, H(EW), BASE and the rerun. The full per-universe metrics remain in your draft if the peer wants them back.
- Finding headings F1 to F9, the Discussion and the regime-governor future work.
- The draft's QWEN interpretation ("cannot effectively translate market knowledge"), the Calmar "3% more return per unit of drawdown" sentence, and the volatile25 Sortino story.

## Status labels used in the text

- Registered: the Step 0 gates (0.2 to 0.8 and power), the two Stage 1 gates (pilot and BASE), and the Study 2 decisions on B1 and B3.
- Exploratory: the memory shadows, the pilot comparisons other than A3 vs A4, the regime slopes, the Reflector's lesson flavour and the reproducibility of byte-identical prompts.
- Descriptive: the HARNESS+MEMORY rerun (no rule attached), the Study 2 cells and congruence effects, and plain counts.
- 2024 as a whole is described as development data, so its results are diagnostics (F018).

## What to check before sending

1. F104: the Step 0 analysis code ran with uncommitted changes in the working tree. Commit the code, rerun the report or confirm that the outputs match, and only then cite Step 0.
2. F206: the `study2-prereg` tag is not in this local clone. Confirm the tag and its date on the cluster before the paper calls Study 2 "pre-registered".
3. The paper says the HARNESS+MEMORY rerun used the campaign's serving setting, prefix caching on. That comes from the task brief and `research/stage1/README.md`, because `memlog_compare.md` does not state it. Check `prefix_caching.memlog` in the Stage 1 `RUN_CONFIG` or `manifest.json`.
4. F241: "early stop fired twice" is a count from your draft that Step 0 did not re-check. The other governance counts (F239, F240, F243 to F247) are corroborated by Step 0 call counts.
5. Prefix caching for future runs: the pilot allows prefix caching off, but gate 0.3 chose the duplicate-BASE noise floor (F112, F177, F262). The future-work paragraph therefore says only that the pilot "allows" caching off. Confirm what the held-out plan will actually use.
6. The port of AutoGovern: the appendix says AUTOGOV's freeze counts three months with no new lesson, in place of the peer's sliding window of admitted tasks (F024). Check that the peer agrees with this description of the port.
7. The note to the peer suggests checking whether their own vLLM runs had prefix caching on. Their appendix gives vLLM 0.23.0 but says nothing about caching.
8. Cross-references: the section uses the peer's labels `sec:remo`, `sec:finding2`, `sec:autogov-bridge`, `sec:autogov-eval`, `alg:remo`, `alg:autogov`, `tab:financegym` and `app:memory-check`. The standalone file stubs them with the numbers they carry in the peer paper (Sections 3, 4.3, 5.1 and 5.3, Algorithms 1 and 2, Table 1, Appendix E). In the peer paper they resolve on their own. The systems table uses `>{\raggedright\arraybackslash}p{...}`, which needs the `array` package. The peer already loads `colortbl`, which loads `array`.
9. `research/docs/plan_full.md` has figures from before Step 0, for example its Fisher counts. Nothing in the new text cites the plan for a result (F266).
10. Length: the brief allowed about 650 to 800 words. The section has about 770 words of prose, or about 870 tokens if every number counts as a word.
