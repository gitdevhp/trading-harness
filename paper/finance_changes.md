# Finance material: what changed from the draft, and why

Fact ids (F###) and claim ids (C##) refer to `paper/finance_facts.md`. The draft is `paper/finance_extension_v_user.tex`.

## Files

- `finance_section.tex`: subsection 5.4 for the peer paper, "Stress Test: Governance Without a Verifiable Signal". About 860 words of prose (numbers counted as words) plus one table (Table 5). It goes right after Section 5.3 (AutoGovern results).
- `finance_appendix.tex`: appendix section "Financial Portfolio Management Stress Test", with 11 subsections and 12 tables.
- `finance_standalone.tex` and `finance_standalone.pdf`: a wrapper you can compile and send. Run `pdflatex finance_standalone` twice from `paper/`. It compiles with no errors, no overfull boxes and no undefined references. The main section takes page 1 and most of page 2 (about 1.2 pages of text plus a table and caption of about half a page, under a 3-line note at the top). The appendix takes pages 3 to 14.
- `note_to_peer.md`: a short message you can send to the peer.

## The framing

The draft was a separate "extension" section with its own Findings F1 to F9. It argued that debate and memory work in some market regimes and not others. The new section is a stress test of the peer's own thesis (F030). AutoGovern governs self-improvement using signals the critic can see (F031), so the place to test it is a domain where the critic has almost nothing to check. The opening also reconciles the result with the peer's FinanceGym gain (F033): the peer's financial tasks have reference answers or rubrics, and monthly allocation has neither. The results, in the peer's vocabulary:

1. The critic's signals almost never fired. The critic accepted 11 of 3,155 reviews (F141), against an admitted fraction of 81.0% to 99.4% of AppWorld tasks for the peer's gpt-oss-120b critic (F035). ReMo's rule stored critic lessons in 4 of 198 months and AutoGovern's in none (F240). None of the 224 testable memory entries passed the registered backtest in both windows, though most match too few months to pass (F149, F152).
2. Refinement and memory added no measurable value. The refinement increment is 0.33 [-0.08, 0.74] (F119). HARNESS+MEMORY's registered gap to HARNESS is -0.38 [-1.11, 0.36] across code paths (F155, F016), and the exploratory same-state replay gives -0.078 (F198). DUAL, REMO and AUTOGOV trail HARNESS+DEBATER with intervals that exclude zero (F155), but the section calls this fragile: the identical-logic pair differs by 0.32 [-0.02, 0.68], the pooled gap is -0.41 [-0.84, 0.03], and only REMO's gap survives without run 1 (F155, F156, F158).
3. AutoGovern saved no tokens over ReMo (+0.6%, F093). DEBATER+STOP's 16.3% saving is a final review that cannot change the trade (F095, F246). ADAP's 25.9% saving over DUAL comes with skipping that review, half as many consolidator calls and memory shown in 45 of 198 months (F091, F244, F247), and ADAP still uses 30.0% more tokens than its memoryless twin for a gap of -0.03 [-0.30, 0.24] (F096, F155).
4. A pre-registered test shows that the production outcome judge could not tell true from false lessons from one month of absolute returns (F217). With relative returns it discriminated somewhat (F218), but the framings do not differ detectably (F219). B1 failed, and the section says so (F212).
5. Serving noise: the campaign ran with prefix caching on (F008). Logically identical systems diverged with identical histories in 22 of 54 comparisons (F110). In a one-cell pilot, identical runs diverged with caching on (exploratory) and were bit-identical with caching off on a second server (registered gate, F175, F177, F271). The main text keeps one clause in the Table 5 caption; the rest is in the appendix.

The section ends on the boundary condition, stated as a need rather than a prescription: governance needs a signal that verifies marginal value, and 11 decision months cannot rule out per-decision gains up to 0.74 pp/month (F119). It also says the test probes the premise of governance and the critic signals, and does not exercise AutoGovern's controller, because AUTOGOV behaved as REMO (F111, F273).

## System names

The caps names stay in the tables. The main text introduces the peer's terms once, in the Setup paragraph and in Table 5's row groups; the appendix systems table gives the full mapping.

| System | Peer term |
|---|---|
| HARNESS | single attempt, in FinanceHarness's role (F019) |
| BASE | the same single attempt in the code base of the self-improving systems (F015) |
| HARNESS+DEBATER | refinement only (F020) |
| HARNESS+MEMORY | memory only, but without a critic: all its memory comes from the monthly reflection (F021) |
| DUAL | refinement and memory, stores every month, no admission (F022) |
| REMO | port of ReMo, Algorithm 1 (F023) |
| AUTOGOV | port of AutoGovern, Algorithm 2, with a three-month freeze window (F024, F270) |
| ADAP | AutoGovern with outcome-grounded storage (F025) |
| DEBATER+STOP | refinement only with ADAP's stops (F026) |

The main text says "port" and states both deviations: a monthly reflection adds lessons outside the admission and storage rules in every memory system, and AUTOGOV's freeze counts three months instead of the peer's window of admitted tasks. The code roles are renamed to the peer's terms: "solver" and "consolidator" in lower case, "memory entries" for playbook bullets, and "outcome judge" for ADAP's use of the Reflector call (the appendix says once that it is the Reflector role in our code).

## Changes, claim by claim

- C01 (ReMo "reduces token expenditure"): removed. The 38% saving belongs to AutoGovern, measured against ReMo (F028, F029). The new text cites it as "the 38% average saving of Section 5.3".
- C02 (intro summary): replaced by the findings above. The appendix states descriptively that ADAP's spread, 3.19, is close to its memoryless twin's, 3.30 (F086).
- C03 and C07 (REACT as a ReAct loop): the row is relabelled "EW (REACT)" with a footnote and appears only in the appendix. REACT fell back to equal weight in 197 of 198 months, which is the registered relabel (F105, F107). Its 38.81% is the equal-weight benchmark, with the highest Sharpe of any row, 1.99 against 1.98 for H(EW) (F044, F268). The main text says that equal weight has a higher Sharpe than any LLM system (F269).
- C04 ("rerunning would reproduce every number exactly"): replaced by the determinism results (F110, F175, F177, F181). The pilot's caching-on comparison is labelled exploratory, and the appendix says caching and server instance are confounded (F271).
- C05 and C16 (what the run spread measures): the spread now mixes serving noise with label-order effects, including the run-1 position bias (F163, F164, F183, F188). Differences in spread are not interpreted.
- C06 and C20 (the "5 pp" noise rule): dropped. Table 5's caption gives the registered band (4.79 pp, F190) and the identical-logic pair's 4.91 pp (F083). The main text says DEBATER+STOP's lower return reflects serving noise, because its stopping rules never changed a decision (F246). The text no longer attributes the noise to prefix caching as a cause.
- C08 ("degrades significantly"): dropped. QWEN trails the campaign's equal-weight (REACT) cells in all six universes, by 0.73 to 15.13 pp (F077).
- C09 (the harness narrative): moved to the appendix with the registered framing, "a rule-based strategy plus an LLM increment" (F115). OVERLAY 0.27 and SELECTION 0.76 are reported there (F117, F118).
- C10 and C25 (debate as the dominant extension, comparisons against HARNESS only): replaced. Refinement is 0.33 [-0.08, 0.74] (F119). BASE sits next to HARNESS in Table 5. The appendix gives the HARNESS+MEMORY campaign row and rerun against BASE (-2.53, +1.24; F102).
- C11, C12, C14, C21, C26 (regime stories, universe labels): dropped. The appendix says 2024 supports no regime claim (F159, F161). The limitations now add that 2024 may lie partly within the model's pretraining data (F258) and that the universes were chosen by hand (F041).
- C13 (memory penalty of 5.53 pp): kept in the appendix as the campaign number, next to the identical-code rerun (49.68%; F183, F185, F186), the registered gap (F155) and the shadows (F198). The rerun's serving setting is no longer stated as fact (F272).
- C15 (interference mechanism): dropped. The text keeps what was measured (F136, F155, F156, F158) and the identical-logic and pooled caveats.
- C17 and C24 ("26% vs 38%"): the matching pair is AUTOGOV vs REMO, +0.6% (F093). The paragraph now leads with it.
- C18 ("useful experiences continue to arrive"): replaced by the backtest result, with its low power stated (F149, F152, F242).
- C19 and C22 ("realized returns confirm a lesson"): replaced by "the outcome judge must confirm a critic lesson from the next month's returns" and the Study 2 results (F212, F217 to F219). The 2024 check (r = 0.132, p = 0.23; F147) now carries the caveat that 10 clusters cannot rule out a moderate association.
- C23 (regime-detection governor): replaced by the planned design (F254 to F261), labelled as planned.

## Review round: what changed in this pass

- Shadows: "22 first decisions" was wrong. The 22 are the decisions that saw only the empty-memory line (18 first decisions and 4 later ones whose memory had been emptied), and their interval is clustered by universe (6 clusters). Fixed in the appendix and in F197 and F203.
- Table 5 rebuilt around the peer's comparisons: single attempt (HARNESS, BASE), refinement only, memory only, refinement and memory, plus the identical-logic row. Columns: return with run SD, Sharpe, tokens (x10^3), critic accepts, and one effect column (refinement increment or registered gap to the memoryless twin). EW, H(EW) and the rerun moved to the appendix table. HARNESS+MEMORY now shows its registered gap (-0.38) with a code-path dagger; the exploratory replay is in the text only.
- Main text: port caveat, FinanceGym reconciliation, model outside the peer's Section 4.1, gpt-oss-120b critic and task-level admitted fraction, one-sided p for B1, framing difference for B3, Sharpe and volatility caveat, interval clustering notes, and a closing that keeps the 0.74 upper bound. The early-stop count from the draft (F241) is no longer used.
- Appendix: look-ahead limited to the harness; HARNESS's separate harness implementation; uncommitted Step 0 code and the narrow meaning of "registered"; d12 direction and the serving-noise share of round-to-round variation; share wording; placebo and pooled caveat for the memory gaps; Fisher independence caveat; low power of the lesson backtest; NVDA in five of six universes; -0.61 instead of -0.62 for the run-2/3 rerun gap (F186); "indistinguishable from" in place of "matches"; pretraining and universe-selection limits.

## 2026-12-30: governed vs ungoverned savings

- Cost paragraph (main text): says outright that the 38% compares a governed system with its ungoverned counterpart, and that the two governed systems that engaged did save: DEBATER+STOP 16.3% fewer tokens than HARNESS+DEBATER with the same decisions, ADAP 25.9% fewer than DUAL at a slightly higher return (47.69% vs 45.14%, inside the noise band). Adds that both are within a point of BASE and that HARNESS's 3.0 pp lead over BASE is inside the band too (F275, F276).
- Half-page version: one sentence on ADAP's 26% saving at a similar return; wording tightened elsewhere (no caveat dropped) so it still fits the space left on the peer's last page of main text.
- Appendix token subsection: ADAP's +2.55 pp over DUAL, inside the band (descriptive), and 4 of 6 universes better in return and Sharpe (F087).
- Note to peer: one line on where governance did save tokens.
- New: full_paper.tex (peer paper + full section + appendix) and full_paper_short.tex (half-page variant), with preview PDFs. Figures show as placeholders and citations as "?" because his fig/ and .bib are not in the repository.

## Status labels used in the text

- Registered: the Step 0 gates (0.2 to 0.8 and power), the two Stage 1 gates (pilot A3 vs A4, and BASE), and the Study 2 decisions on B1 and B3. "Registered" means only that the reporting rule was fixed before the analysis ran; the plan classifies all 2024 diagnostics as exploratory (F018), and the appendix says so.
- Exploratory: the memory shadows, the pilot comparisons other than A3 vs A4, the regime slopes, the judge's lesson flavour and the reproducibility of byte-identical prompts.
- Descriptive: the HARNESS+MEMORY rerun (no rule attached), the Study 2 cells and congruence effects, the up/down confirmation rates, and plain counts.

## What to check before sending

1. F104: the Step 0 analysis code ran with uncommitted changes in the working tree. Commit it, regenerate the report or confirm the outputs match, and then cite Step 0. The appendix now discloses this.
2. F206: the `study2-prereg` tag is not in this local clone. run_stage1.sh refuses to run Study 2 without the tag, which suggests it existed on the cluster, but confirm the tag and its date before the paper calls Study 2 "pre-registered".
3. F272: the HARNESS+MEMORY rerun's serving setting is not in `memlog_compare.md`. The paper no longer states it; the appendix says the job script's default is prefix caching on. Check `prefix_caching.memlog` in the Stage 1 `RUN_CONFIG`.
4. F241: "early stop fired twice" is not used. If you want the count back, verify it from the AUTOGOV decision logs; REMO and AUTOGOV made identical review and solver-call counts (F273).
5. Why AUTOGOV stored no critic lesson despite 3 accepts (F139, F240) is not explained in the text. The storage rule also needs a novelty judgement, but the logs were not re-read for those 3 months.
6. The port of AutoGovern: AUTOGOV's freeze uses a window of 3 months and tau 1/3, against the peer's W = P = 20 admitted tasks and theta = 0.1 (F270). The note asks the peer whether "port" is acceptable.
7. The abstract: the note suggests the peer narrow "across general agentic and financial tasks" or point to Section 5.4.
8. Prefix caching for future runs: the pilot allows caching off, but gate 0.3 chose the duplicate-BASE noise floor (F112, F177, F262). Confirm what the held-out plan will use.
9. Cross-references: the section uses the peer's labels `sec:setup`, `sec:autogov-bridge`, `sec:autogov-eval`, `alg:remo`, `alg:autogov`, `tab:financegym`, `tab:ablation-k` and `app:memory-check`, plus "Finding 1" by name (the peer's Section 4.2 has no label). The standalone file stubs them with the numbers they carry in the peer paper. The systems table uses `>{\raggedright\arraybackslash}p{...}`, which needs the `array` package; the peer loads `colortbl`, which loads `array`.
10. Length: the section is about 920 words (860 before the governed-pairs sentences of 2026-12-30), longer than the 450 to 500 a reviewer asked for. The extra length is the caveats other review findings required in the main text (port, identical-logic pair, B1, framing, Sharpe, FinanceGym). If the peer wants it shorter, the Study 2 paragraph and the Sharpe sentence can move to the appendix with a one-line pointer.
