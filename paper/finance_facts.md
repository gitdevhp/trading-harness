# Finance section: fact sheet (single source of truth)

Every number the new finance section states must appear here with its id. If a number is not here, do not write it.

Path keys used in the Source fields:

- TEX = paper/finance_extension_v_user.tex (the user's current draft; its tables hold the paper-1 campaign numbers)
- PEER = paper/peer_paper_iclr2027.tex
- S0 = research/results/step0_2024/REPORT.md
- GATES = research/step0/gates.md
- DET = research/results/stage1_2024/determinism_report.md
- MEMLOG = research/results/stage1_2024/memlog_compare.md
- BASE = research/results/stage1_2024/base_summary.md
- SHAD = research/results/stage1_2024/shadows_analysis.md
- S2 = research/results/stage1_2024/study2_analysis.md
- PREREG = research/study2/PREREG.md
- PLAN = research/docs/plan_full.md
- SAGE = research/docs/sage_build_plan.md
- CODE = the named file under research/

Status tags:

- [design]: how the campaign or study was run.
- [peer]: a fact from the peer paper.
- [paper-1]: a campaign number from the draft's tables (2024, prefix caching on).
- [registered]: the outcome of a rule written before the data were analysed (GATES for Step 0 and Stage 1, PREREG for Study 2). The rule's decision is quoted.
- [no decision]: a number a registered check reports with no decision attached (GATES lines 70-73, 90, 144-146).
- [exploratory]: labelled exploratory by its source. No claim of an effect may rest on it.
- [descriptive]: a registered descriptive quantity (Study 2) or a plain count.
- [computed]: derived here from the sources; the snippet or method is given. The full script is in Appendix A.
- [registered reading]: a descriptive Study 2 estimate whose interpretation rule was fixed in advance (PREREG section 6).
- [draft count]: a governance count stated only in TEX that the new evidence does not contradict.
- [planned]: a design parameter of future work. No result exists.

Units: total return in % over 2024; "pp" means percentage points; per-decision effects are pp of one-month net return ("pp/month"). Step 0 intervals are 95% month-clustered intervals over the 11 decision months of 2024 (February to December) unless a fact says otherwise. With 11 clusters, say so whenever an interval carries an argument.

---

## A. Setup facts

- F001 [design] Period and cadence: the 2024 calendar year, rebalanced monthly; each cell has 12 monthly periods and 11 rebalancing decisions (February to December 2024). Source: GATES:44-45; TEX:361.
- F002 [design] Universes and sizes (number of assets): tech18 18, mag7 7, balanced15 15, sp30 30, diversified40 40, volatile25 25. Source: S0:551-556 (N column); TEX:122-132.
- F003 [design] Runs: run1 uses the canonical asset order (label seed 0); run2 and run3 use shuffled orders (seeds 2 and 3). Source: S0:47-49; GATES:35-36.
- F004 [design] run1 ran on a dirty tree; its only patch changed the SLURM time limit in run_run1_refresh.sh (72:00:00 to 24:00:00) and touched no run code; run2 and run3 are clean. Source: S0:47-54.
- F005 [computed] Decisions per system: 11 decisions x 6 universes x 3 runs = 198; the seven ace systems together make 7 x 198 = 1,386 decisions. computed: `11*6*3 = 198; 7*198 = 1386`; matches S0:106-112 (198 per system) and S0:177 (1386).
- F006 [design] Cells per run: 42 ace cells (7 systems x 6 universes) and 18 ReAct-script cells (QWEN, REACT, HARNESS x 6 universes). Source: S0:59-61.
- F007 [design] Model and decoding: Qwen2.5-32B-Instruct-AWQ served by vLLM, temperature 0, default repetition penalty 1.05. Source: TEX:72-74, 139-140.
- F008 [design] Serving: all three campaign jobs ran vllm==0.25.1 with enable_prefix_caching=True. Source: S0:162-165.
- F009 [design] Assets are shown as ASSET_A, ASSET_B, ...; the model never sees company names or tickers. Source: TEX:71-72.
- F010 [design] The harness condenses price levels, the 20-, 50- and 200-day moving averages, 1- and 6-month momentum and 1-month volatility into a structured prompt; it adjusts the LLM's weights with a momentum and trend overlay, scales toward a 22% volatility target when estimated portfolio volatility is above 25%, then scales by market breadth. Source: TEX:67-77.
- F011 [design] One-month net return runs from the decision-day close to the next decision-day close (the last decision is held to the last trading day), with a fee of 0.15% of value times turnover (15 bps). Source: GATES:47-51; S0:175.
- F012 [design] The 2024 campaign used the decision day's close for signals and trades (information lag 0); Step 0.8 measures lag 1 against it. Source: S0:543, 547; PLAN:149.
- F013 [computed] Every cell starts at a portfolio value of 1,000,000. computed: MEMLOG:11, `(1348880.26 - 1378876.50)/1e6*100 = -3.000` equals the reported total-return difference; the same holds for all 18 rows (max mismatch 0.0004 pp).
- F014 [design] QWEN, REACT and HARNESS record no token counts. Source: TEX:137-138; S0:586.
- F015 [design] HARNESS cells come from a separate script (ReAct/yesharnessgpt.py). The seven ace systems and BASE (`run_monthly --systems baseline`: the same Solver and harness inside the ace codebase) share one code path. Source: CODE research/step0/ladder.py:40-41; GATES:212.
- F016 [design] Step 0 pairs HARNESS+MEMORY with BASE when present and otherwise with HARNESS; BASE was not in the campaign, so the Step 0 pair "memory-harness" compares across code paths. Source: CODE research/common/campaign.py:63-64; S0:239.
- F017 [design] Step 0 default inference: wild cluster bootstrap, Webb weights, B = 9999, seed 0, clusters = calendar month of the decision date. 2024 has 11 decision months, so these intervals rest on 11 clusters. Source: GATES:44-45, 52-54; S0:507.
- F018 [design] 2024 is development data the authors have seen. The plan labels the whole 2024 diagnosis (Step 0 plus Stage 1) exploratory and never evidence for the new method. Source: PLAN:535, 625.

Mapping of the finance systems to the peer's terminology (introduce once, keep caps names in tables):

- F019 [design] HARNESS = single attempt (K = 1), no memory, run inside the domain scaffold; it plays the role FinanceHarness plays in the peer's FinanceGym results. Source: TEX:79-81; PEER:335, 390-395.
- F020 [design] HARNESS+DEBATER = refinement only (M empty, K > 1). Source: TEX:81-83; PEER:336.
- F021 [design] HARNESS+MEMORY = memory only (K = 1). Source: TEX:81-83; PEER:337.
- F022 [design] DUAL = refinement plus memory (K = 3) under a fixed policy that stores every month's lessons, with no admission rule. Source: TEX:83-84.
- F023 [design] REMO = ReMo with Algorithm 1 admission: a month's critic lessons are stored only if the critic accepts the final proposal. Source: TEX:84-85; PEER:320-322.
- F024 [design] AUTOGOV = AutoGovern (Algorithm 2): the critic may stop the debate early; critic lessons are stored only when the month is admitted and the critic judges them new; memory updates freeze after three consecutive months in which the critic marks no lesson as new. Source: TEX:86-89; PEER:720-733.
- F025 [design] ADAP = AutoGovern with outcome-grounded storage: a critic lesson is stored only after the Reflector judges that the next month's realized returns confirm it; the Solver sees only confirmed lessons; the debate skips the final review and stops once the allocation stops changing. Source: TEX:89-93; PREREG:20-23.
- F026 [design] DEBATER+STOP = refinement only with ADAP's stopping rules and no memory. Source: TEX:93-94.
- F027 [design] ADAP's "confirmation" is an LLM judgement: the Reflector (`Debater.post_task_reflect`) reads one month of absolute per-asset returns with no benchmark. Source: PREREG:20-23.

Peer paper facts the section may cite:

- F028 [peer] AutoGovern uses fewer tokens than ReMo in all eight peer settings (AppWorld and Formula), 38% fewer on average and up to 72% fewer, while maintaining comparable task performance. Source: PEER:165, 745.
- F029 [peer] The 38% compares AutoGovern with ReMo, the full configuration under fixed policies. Source: PEER:339, 745.
- F030 [peer] Thesis: "treating agent self-improvement as inference computation whose marginal value should be governed over time". Source: PEER:166.
- F031 [peer] AutoGovern governs three decision points: whether to attempt another refinement round (g_ref), whether an admitted experience is worth storing (g_sto), and whether memory stays open (freeze and probe). Source: PEER:720-733.
- F032 [peer] The peer evaluates AutoGovern at K = 3. Source: PEER:735.
- F033 [peer] FinanceGym with gpt-oss-120b: plain ReAct 18.7, FinanceHarness 31.9, FinanceHarness + ReMo 32.8 (overall score). Source: PEER:414.
- F034 [peer] Memory admission depends on the critic's verdict, not on ground truth, so incorrectly admitted experience can persist. Source: PEER:331.
- F035 [peer] On AppWorld the admitted fraction rises from 81.0% at K = 1 to 99.4% at K = 5 while specificity falls from 35.0% to 1.0%. The critic is gpt-oss-120b (ReMo with gpt-oss-120b on AppWorld test_normal, Table 2 = tab:ablation-k), and the admitted fraction counts tasks, (TP+FP)/N, after up to K rounds, not individual reviews. Source: PEER:497, 500, 517-522.

Universe profiles (Step 0, 2023 formation window, means over month-start dates before 2024):

- F036 [no decision] DISP (cross-sectional SD of trailing 21-day returns, pp): tech18 7.14, mag7 8.28, balanced15 6.52, sp30 7.21, diversified40 7.11, volatile25 10.44. Source: S0:354-359; definition CODE research/step0/regime_evidence.py:14-15.
- F037 [computed] DISP ranking, highest first: volatile25 (10.44), mag7 (8.28), sp30 (7.21), tech18 (7.14), diversified40 (7.11), balanced15 (6.52). computed: sort of F036.
- F038 [no decision] PERSIST3 (mean of the last 3 cross-sectional Spearman correlations between consecutive 21-day returns): tech18 -0.06, mag7 -0.07, balanced15 -0.03, sp30 -0.18, diversified40 -0.08, volatile25 -0.08; negative in all six. Source: S0:354-359; definition CODE research/step0/regime_evidence.py:16-19.
- F039 [computed] PERSIST3 ranking, most persistent first: balanced15 (-0.03), tech18 (-0.06), mag7 (-0.07), diversified40 and volatile25 (-0.08), sp30 (-0.18). computed: sort of F038.
- F040 [no decision] CORR63 (mean pairwise daily-return correlation): tech18 0.37, mag7 0.46, balanced15 0.20, sp30 0.24, diversified40 0.22, volatile25 0.22. UVOL21 (EW index volatility, %): 20.18, 25.21, 12.89, 14.69, 12.94, 19.80 in the same order. Source: S0:354-359.
- F041 [no decision] NVDA is a member of all six universes. Source: S0:390.
- F042 [computed] Campaign compute: the ace cells used 11.98M, 11.89M and 11.86M tokens in the three jobs, 35.73M in total, at 1.03M tokens per hour of LLM time. Source: S0:545, 574-576; computed: `11.98+11.89+11.86 = 35.73`.

## B. Paper-1 performance and token facts (campaign, prefix caching on)

These are the campaign numbers from TEX. They stay valid as campaign outcomes, with two caveats: the REACT row is equal weight (F105), and the HARNESS+MEMORY row did not reproduce in an identical-code rerun (F183 to F187).

Cross-universe means, mean (run SD) over 3 runs:

- F043 [paper-1] QWEN: total return 34.38% (run SD 0.12), CAGR 34.54%, AnnVol 16.87%, Sharpe 1.90 (run SD 0.05), Sortino 1.83, Calmar 2.93, MaxDD -12.44%. Source: TEX:163.
- F044 [paper-1] REACT (equal weight, F105): total return 38.81% (run SD 0.00), CAGR 38.99%, AnnVol 17.83%, Sharpe 1.99 (run SD 0.00), Sortino 1.91, Calmar 3.16, MaxDD -13.08%. Source: TEX:164.
- F045 [paper-1] HARNESS: total return 51.44% (run SD 2.23), CAGR 51.69%, AnnVol 24.71%, Sharpe 1.79 (run SD 0.10), Sortino 1.81, Calmar 2.95, MaxDD -17.84%. Source: TEX:165.
- F046 [paper-1] HARNESS+MEMORY: total return 45.91% (run SD 5.63), CAGR 46.13%, AnnVol 23.50%, Sharpe 1.69 (run SD 0.12), Sortino 1.73, Calmar 2.66, MaxDD -17.29%. Source: TEX:167.
- F047 [paper-1] HARNESS+DEBATER: total return 52.80% (run SD 1.08), CAGR 53.06%, AnnVol 25.67%, Sharpe 1.76 (run SD 0.03), Sortino 1.81, Calmar 3.05, MaxDD -17.59%. Source: TEX:168.
- F048 [paper-1] DUAL: total return 45.14% (run SD 2.43), CAGR 45.36%, AnnVol 24.80%, Sharpe 1.58 (run SD 0.06), Sortino 1.62, Calmar 2.63, MaxDD -17.65%. Source: TEX:169.
- F049 [paper-1] REMO: total return 44.48% (run SD 3.55), CAGR 44.69%, AnnVol 25.41%, Sharpe 1.56 (run SD 0.12), Sortino 1.59, Calmar 2.46, MaxDD -18.49%. Source: TEX:171.
- F050 [paper-1] AUTOGOV: total return 44.00% (run SD 1.18), CAGR 44.21%, AnnVol 24.65%, Sharpe 1.60 (run SD 0.04), Sortino 1.62, Calmar 2.44, MaxDD -18.33%. Source: TEX:172.
- F051 [paper-1] ADAP: total return 47.69% (run SD 3.03), CAGR 47.92%, AnnVol 25.26%, Sharpe 1.66 (run SD 0.09), Sortino 1.69, Calmar 2.77, MaxDD -17.60%. Source: TEX:173.
- F052 [paper-1] DEBATER+STOP: total return 47.89% (run SD 1.63), CAGR 48.12%, AnnVol 25.25%, Sharpe 1.67 (run SD 0.07), Sortino 1.70, Calmar 2.81, MaxDD -17.53%. Source: TEX:174.
- F053 [computed] Each cross-universe mean in TEX:163-174 equals the mean of the six per-universe rows to within 0.01 pp. computed: Appendix A block P1.

Per-universe total return %, mean (run SD):

- F054 [paper-1] QWEN: tech18 36.40 (2.14), mag7 49.24 (7.18), balanced15 33.51 (0.93), sp30 32.66 (0.90), diversified40 24.64 (1.02), volatile25 29.84 (7.37). Source: TEX:496,521,546,571,596,621.
- F055 [paper-1] REACT: tech18 37.13 (0.00), mag7 64.37 (0.01), balanced15 34.78 (0.00), sp30 33.88 (0.00), diversified40 27.01 (0.00), volatile25 35.71 (0.00). Source: TEX:497,522,547,572,597,622.
- F056 [paper-1] HARNESS: tech18 49.05 (8.38), mag7 73.76 (1.42), balanced15 44.42 (3.43), sp30 38.28 (7.44), diversified40 37.12 (2.30), volatile25 66.01 (8.71). Source: TEX:498,523,548,573,598,623.
- F057 [paper-1] HARNESS+MEMORY: tech18 38.76 (6.16), mag7 65.12 (1.58), balanced15 38.37 (4.57), sp30 37.74 (13.92), diversified40 28.25 (9.21), volatile25 67.20 (14.86). Source: TEX:500,525,550,575,600,625.
- F058 [paper-1] HARNESS+DEBATER: tech18 46.56 (5.64), mag7 72.17 (5.86), balanced15 43.47 (3.93), sp30 40.66 (3.84), diversified40 43.40 (1.29), volatile25 70.54 (5.79). Source: TEX:501,526,551,576,601,626.
- F059 [paper-1] DUAL: tech18 44.34 (0.38), mag7 70.19 (6.08), balanced15 32.90 (5.40), sp30 38.61 (13.10), diversified40 22.59 (5.84), volatile25 62.25 (13.20). Source: TEX:502,527,552,577,602,627.
- F060 [paper-1] REMO: tech18 40.39 (5.47), mag7 58.66 (10.50), balanced15 39.62 (2.38), sp30 36.23 (16.67), diversified40 37.10 (7.92), volatile25 54.85 (11.76). Source: TEX:504,529,554,579,604,629.
- F061 [paper-1] AUTOGOV: tech18 40.39 (5.47), mag7 55.63 (5.25), balanced15 34.38 (2.26), sp30 38.95 (8.07), diversified40 39.88 (5.28), volatile25 54.74 (3.91). Source: TEX:505,530,555,580,605,630.
- F062 [paper-1] ADAP: tech18 46.01 (2.88), mag7 64.68 (2.91), balanced15 38.16 (1.15), sp30 47.29 (3.46), diversified40 28.87 (4.94), volatile25 61.14 (17.50). Source: TEX:506,531,556,581,606,631.
- F063 [paper-1] DEBATER+STOP: tech18 45.89 (2.69), mag7 65.78 (1.35), balanced15 41.38 (1.80), sp30 43.93 (3.90), diversified40 41.46 (11.84), volatile25 48.88 (14.99). Source: TEX:507,532,557,582,607,632.
- F064 [paper-1] REMO and AUTOGOV have identical tech18 rows (40.39, run SD 5.47, every metric equal). Source: TEX:504-505.

Per-universe Sharpe, mean (run SD):

- F065 [paper-1] QWEN: tech18 1.57 (0.06), mag7 2.10 (0.13), balanced15 2.47 (0.09), sp30 1.98 (0.08), diversified40 1.94 (0.08), volatile25 1.35 (0.28). Source: TEX:496,521,546,571,596,621.
- F066 [paper-1] REACT: tech18 1.56, mag7 2.18, balanced15 2.69, sp30 2.01, diversified40 1.95, volatile25 1.53 (run SD 0.00 in all). Source: TEX:497,522,547,572,597,622.
- F067 [paper-1] HARNESS: tech18 1.58 (0.19), mag7 2.16 (0.10), balanced15 1.95 (0.25), sp30 1.48 (0.28), diversified40 1.58 (0.12), volatile25 2.01 (0.19). Source: TEX:498,523,548,573,598,623.
- F068 [paper-1] HARNESS+MEMORY: tech18 1.39 (0.17), mag7 1.96 (0.07), balanced15 1.91 (0.21), sp30 1.54 (0.22), diversified40 1.32 (0.33), volatile25 2.03 (0.26). Source: TEX:500,525,550,575,600,625.
- F069 [paper-1] HARNESS+DEBATER: tech18 1.57 (0.20), mag7 2.09 (0.10), balanced15 1.75 (0.24), sp30 1.55 (0.12), diversified40 1.60 (0.05), volatile25 2.02 (0.12). Source: TEX:501,526,551,576,601,626.
- F070 [paper-1] DUAL: tech18 1.48 (0.05), mag7 2.09 (0.11), balanced15 1.60 (0.11), sp30 1.45 (0.33), diversified40 1.04 (0.31), volatile25 1.83 (0.25). Source: TEX:502,527,552,577,602,627.
- F071 [paper-1] REMO: tech18 1.38 (0.18), mag7 1.87 (0.18), balanced15 1.62 (0.03), sp30 1.38 (0.51), diversified40 1.42 (0.18), volatile25 1.72 (0.25). Source: TEX:504,529,554,579,604,629.
- F072 [paper-1] AUTOGOV: tech18 1.38 (0.18), mag7 1.82 (0.10), balanced15 1.63 (0.09), sp30 1.59 (0.19), diversified40 1.46 (0.15), volatile25 1.74 (0.08). Source: TEX:505,530,555,580,605,630.
- F073 [paper-1] ADAP: tech18 1.53 (0.05), mag7 1.95 (0.02), balanced15 1.69 (0.04), sp30 1.78 (0.21), diversified40 1.17 (0.18), volatile25 1.82 (0.36). Source: TEX:506,531,556,581,606,631.
- F074 [paper-1] DEBATER+STOP: tech18 1.53 (0.05), mag7 1.98 (0.02), balanced15 1.70 (0.01), sp30 1.67 (0.18), diversified40 1.55 (0.32), volatile25 1.59 (0.38). Source: TEX:507,532,557,582,607,632.
- F075 [paper-1] volatile25 risk metrics: HARNESS Sortino 2.03, Calmar 3.35, MaxDD -20.03%; HARNESS+DEBATER 2.16, 3.78, -19.30%; HARNESS+MEMORY 2.15, 3.41, -20.07%; DUAL 1.89, 2.87, -22.29%; ADAP 1.89, 3.11, -20.58%. Source: TEX:623, 626, 625, 627, 631.

Differences of campaign totals (pp of total return):

- F076 [computed] HARNESS - REACT = +12.63; HARNESS - QWEN = +17.06; REACT - QWEN = +4.43. computed: F045 - F044, F045 - F043, F044 - F043.
- F077 [computed] QWEN is below REACT (equal weight) in all six universes: -0.73, -15.13, -1.27, -1.22, -2.37, -5.87 (tech18, mag7, balanced15, sp30, diversified40, volatile25). computed: F054 - F055.
- F078 [computed] HARNESS - REACT by universe: +11.92, +9.39, +9.64, +4.40, +10.11, +30.30; positive in all six. computed: F056 - F055.
- F079 [computed] HARNESS+DEBATER - HARNESS = +1.36; by universe -2.49, -1.59, -0.95, +2.38, +6.28, +4.53. computed: F047 - F045; F058 - F056.
- F080 [computed] HARNESS+MEMORY - HARNESS = -5.53; by universe -10.29, -8.64, -6.05, -0.54, -8.87, +1.19 (negative in 5 of 6). computed: F046 - F045; F057 - F056.
- F081 [computed] DUAL - HARNESS+DEBATER = -7.66; by universe -2.22, -1.98, -10.57, -2.05, -20.81, -8.29 (DUAL below in all six). computed: F048 - F047; F059 - F058.
- F082 [computed] DUAL - HARNESS+MEMORY = -0.77; by universe +5.58, +5.07, -5.47, +0.87, -5.66, -4.95. computed: F059 - F057.
- F083 [computed] HARNESS+DEBATER - DEBATER+STOP (logically identical pair) = +4.91; by universe +0.67, +6.39, +2.09, -3.27, +1.94, +21.66. computed: F058 - F063.
- F084 [computed] Memory systems minus HARNESS+DEBATER: DUAL -7.66, REMO -8.32, AUTOGOV -8.80, ADAP -5.11. ADAP - DEBATER+STOP = -0.20. ADAP - DUAL = +2.55; ADAP - REMO = +3.21; ADAP - AUTOGOV = +3.69. computed: differences of F047 to F052.
- F085 [computed] Mean of the two logically identical debate systems (HARNESS+DEBATER, DEBATER+STOP) = 50.345; minus HARNESS = -1.095; minus BASE (48.44) = +1.91. computed: `(52.80+47.89)/2`.
- F086 [computed] Median per-universe run SD of total return: QWEN 1.58, REACT 0.00, HARNESS 5.44, HARNESS+MEMORY 7.69, HARNESS+DEBATER 4.79, DUAL 5.96, REMO 9.21, AUTOGOV 5.27, ADAP 3.19, DEBATER+STOP 3.30. computed: median of the six run SDs in F054 to F063.
- F087 [computed] ADAP beats DUAL in both total return and Sharpe in 4 of 6 universes (tech18, balanced15, sp30, diversified40). computed: F062 vs F059, F073 vs F070.
- F088 [computed] ADAP's Sharpe is above both REMO's and AUTOGOV's in 5 of 6 universes (all except diversified40). computed: F073 vs F071, F072.

Token facts (TEX:316-338, totals in thousands per universe, mean of 3 runs):

- F089 [paper-1] Total tokens (k) per universe, tech18 / mag7 / balanced15 / sp30 / diversified40 / volatile25: HARNESS+MEMORY 101/71/93/134/161/121; HARNESS+DEBATER 228/142/204/322/396/285; DUAL 351/246/327/453/532/404; REMO 313/227/290/419/517/375; AUTOGOV 313/224/285/429/515/388; ADAP 251/166/227/346/416/307; DEBATER+STOP 193/120/170/270/336/234. Source: TEX:323-328.
- F090 [paper-1] Mean total tokens (k) and mean LLM calls per universe: HARNESS+MEMORY 114 and 53; HARNESS+DEBATER 263 and 130; DUAL 386 and 162; REMO 357 and 151; AUTOGOV 359 and 151; ADAP 286 and 139; DEBATER+STOP 220 and 119. Source: TEX:330-331.
- F091 [computed] ADAP vs DUAL: 25.9% fewer tokens (286k vs 386k) and 14.2% fewer calls (139 vs 162); per universe 21.8% (diversified40) to 32.5% (mag7) fewer; fewer in all six. computed: `1-286/386; 1-139/162`; per-universe ratios of F089.
- F092 [computed] REMO vs DUAL: 7.5% fewer tokens, per universe 2.8% (diversified40) to 11.3% (balanced15). AUTOGOV vs DUAL: 7.0% fewer, per universe 3.2% (diversified40) to 12.8% (balanced15). Both use fewer tokens than DUAL in all six universes. computed: `1-357/386; 1-359/386`; per-universe ratios of F089.
- F093 [computed] AUTOGOV vs REMO, the peer's AutoGovern-vs-ReMo comparison (F029): AUTOGOV uses 0.6% more tokens (359k vs 357k); per universe from 3.5% more (volatile25) to 1.7% fewer (balanced15), equal in tech18 (313k). Per decision 32,652 vs 32,456 tokens (+0.6%). computed: `359/357-1`; F089; S0:566-567.
- F094 [computed] ADAP vs REMO: 19.9% fewer tokens (per universe 17.4% in sp30 to 26.9% in mag7). ADAP vs AUTOGOV: 20.3% fewer (19.2% to 25.9%). Fewer in all six universes. computed: `1-286/357; 1-286/359`; F089.
- F095 [computed] DEBATER+STOP vs HARNESS+DEBATER: 16.3% fewer tokens (per universe 15.2% to 17.9%). computed: `1-220/263`; F089.
- F096 [computed] ADAP uses 30.0% more tokens than DEBATER+STOP (286k vs 220k) and 8.7% more than HARNESS+DEBATER (286k vs 263k), more than each in all six universes. computed: `286/220-1; 286/263-1`; F089.
- F097 [computed] HARNESS+DEBATER uses 31.9% fewer tokens than DUAL (263k vs 386k). computed: `1-263/386`.
- F098 [no decision] Tokens per decision (Step 0.8): HARNESS+MEMORY 10,325; HARNESS+DEBATER 23,905; DUAL 35,052; ADAP 25,974; REMO 32,456; AUTOGOV 32,652; DEBATER+STOP 20,040. Source: S0:562-568.
- F099 [computed] The draft's token table is consistent with the Step 0 logs: role calls per cell (S0:106-112, summed over roles and divided by 18) are 53.3, 129.9, 161.9, 151.3, 151.1, 139.3, 118.9 for HARNESS+MEMORY, HARNESS+DEBATER, DUAL, REMO, AUTOGOV, ADAP, DEBATER+STOP, and Step 0.8 token totals divided by 18 (S0:562-568) are 113.3k, 262.8k, 385.6k, 357.2k, 359.4k, 285.6k, 220.6k. computed: e.g. `(1768+589+378+180)/18 = 161.9`; `6.94e6/18 = 385.6k`.
- F100 [computed] BASE token cost: 45,294 tokens per universe-year (45.3k) on average, 33 calls per cell, 4,118 tokens per decision; per universe 38.6k, 22.5k, 34.0k, 56.6k, 71.4k, 48.7k. computed: mean of the BASE tokens column, BASE:25-42.
- F101 [computed] Token cost relative to BASE (F090 means / 45.29k): HARNESS+MEMORY 2.52x, HARNESS+DEBATER 5.81x, DUAL 8.52x, REMO 7.88x, AUTOGOV 7.93x, ADAP 6.31x, DEBATER+STOP 4.86x. computed: `386/45.294 = 8.52`, etc.
- F102 [computed] Total return minus BASE (48.44, F190): HARNESS+MEMORY -2.53, HARNESS+DEBATER +4.36, DUAL -3.30, REMO -3.96, AUTOGOV -4.44, ADAP -0.75, DEBATER+STOP -0.55; the HARNESS+MEMORY rerun (F183) +1.24. computed: F046 to F052 minus 48.436.

## C. Step 0 facts (registered rules in GATES; 2024 campaign)

- F103 [design] GATES was written on 2026-12-02 before any Step 0 output, edited on 2026-12-05 still before any Step 0 output on campaign_2024, committed in 55999b39bc4d at 2026-12-05T10:51:05+00:00; the report confirms the working copy matches and lists no amendments. Source: GATES:3-11; S0:7-8.
- F104 [design] The Step 0 analysis code ran at git 77478d90 with uncommitted changes in the working tree. Source: S0:5.
- F105 [registered] 0.2: REACT is exactly equal weight in 197 of 198 months (99.5%; 33 of 33 in every universe except mag7, 32 of 33). Decision: relabel the row "REACT (parse fallback = EW)" and report EW in its place. Source: S0:15, 79, 85, 93-98.
- F106 [registered] 0.2: HARNESS equals H(EW) within 0.5 pp in 1 of 198 months (0.5%), so HARNESS stays the comparison row. QWEN is exactly equal weight in 6 of 198 months (3.0%; 1 in tech18, 5 in volatile25). Source: S0:79, 86-98.
- F107 [computed] The draft's REACT per-universe totals equal the Step 0.8 EW totals to within 0.01 pp in every universe (difference 0.00 except mag7, -0.01). computed: F055 minus S0:551-556 EW column.
- F108 [no decision] 0.2: critic replies with parse_ok = false: 1 of 590 in REMO and in AUTOGOV, 0 elsewhere. Exactly-EW Solver proposals: ADAP 3 of 594, DEBATER+STOP 1 of 594, others 0. Source: S0:106-112.
- F109 [no decision] 0.1: run1 kept, flagged as run on a dirty tree, with run2 and run3 shown alongside. Source: S0:14, 43.
- F110 [registered] 0.3: 54 comparisons of logically identical pairs; first divergences classified identical_history 22, history_dependent 7, none 24, undetermined 1. Source: S0:16, 122.
- F111 [registered] 0.3 by pair (18 comparisons each): HARNESS+DEBATER vs DEBATER+STOP 10 identical-history, 7 history-dependent, 1 none; REMO vs AUTOGOV 12 identical-history, 1 undetermined, 5 none; ADAP vs DEBATER+STOP in the months before ADAP's first memory exposure 18 none. Source: S0:16, 126-134.
- F112 [registered] 0.3 decision: identical histories also diverge; add a duplicate BASE cell (same asset order) to every study and report its gap as the noise floor. Source: S0:16, 122.
- F113 [no decision] 0.3: in run1, HARNESS+DEBATER and DEBATER+STOP already diverge with identical inputs and history at the first rebalance (2024-02-01) in 5 of 6 universes. Source: S0:155-160.
- F114 [registered] 0.4 gate, HARNESS - H(EW) per decision at HARNESS's state (pp/month): tech18 0.70 [-0.88, 2.30]; mag7 0.26 [-0.91, 1.44]; balanced15 0.71 [-0.95, 2.39]; sp30 0.39 [-1.62, 2.44]; diversified40 0.81 [-1.29, 2.96]; volatile25 1.71 [-0.48, 3.88]. The CI contains 0 in 6 of 6 universes. Source: S0:179-187.
- F115 [registered] 0.4 decision: frame HARNESS as "a rule-based strategy plus an LLM increment"; value added over H(EW) and over BASE is the yardstick; live runs keep the harness unchanged. Source: S0:173.
- F116 [design] 0.4 definitions, per decision at each cell's own state, pp/month net of 15 bps: OVERLAY = r_H(EW) - r_EW; SELECTION = r_H(p1) - r_H(EW); DEBATE = r_H(p_final) - r_H(p1). H(EW) is equal weight passed through the harness with no LLM. Source: CODE research/step0/ladder.py:30-32; GATES:55-56.
- F117 [registered] 0.4 OVERLAY, pooled over universes and runs: 0.27 [-0.30, 0.85] pp/month (n = 198 per system). Source: S0:192.
- F118 [registered] 0.4 SELECTION, pooled (pp/month): HARNESS 0.76 [-0.76, 2.33]; HARNESS+MEMORY 0.39 [-0.91, 1.70]; HARNESS+DEBATER 0.57 [-0.87, 2.04]; DUAL 0.43 [-1.11, 1.99]; ADAP 0.53 [-0.87, 1.98]; REMO 0.32 [-1.15, 1.77]; AUTOGOV 0.27 [-0.97, 1.52]; DEBATER+STOP 0.51 [-0.86, 1.93]. Every CI contains 0. Source: S0:192-199.
- F119 [registered] 0.4 DEBATE, pooled (pp/month): HARNESS+DEBATER 0.33 [-0.08, 0.74]; DUAL -0.04 [-0.39, 0.29]; ADAP 0.01 [-0.41, 0.44]; REMO 0.04 [-0.34, 0.43]; AUTOGOV 0.05 [-0.31, 0.41]; DEBATER+STOP 0.06 [-0.29, 0.43]. Every CI contains 0. Source: S0:194-199.
- F120 [computed] The DEBATE increments of HARNESS+DEBATER and DEBATER+STOP, which share decision logic, differ by 0.27 pp/month. computed: `0.33 - 0.06`.
- F121 [computed] The mean of the six per-universe HARNESS - H(EW) means is 0.763 pp/month, which matches the pooled HARNESS SELECTION of 0.76. computed: `mean([0.702,0.258,0.71,0.387,0.81,1.71])` (S0:17, 182-187).
- F122 [registered] 0.4 sweep, memory system minus twin, final proposals through a harness of strength lambda = 0 / 0.25 / 0.5 / 0.75 / 1 (pp/month): memory-harness -0.41/-0.40/-0.39/-0.39/-0.38; dual-debater -0.55/-0.51/-0.51/-0.52/-0.52; remo-debater -0.58/-0.54/-0.54/-0.55/-0.54; autogov-debater -0.55/-0.53/-0.55/-0.57/-0.58; adap-debater_stop -0.04/-0.02/-0.03/-0.03/-0.03; pooled -0.43/-0.40/-0.40/-0.41/-0.41; pooled with exposure stages off -0.53/-0.52/-0.54/-0.54/-0.54. Source: S0:202-210.
- F123 [registered] 0.4 sweep decision: memory proposals are below their twins at every lambda, with the exposure stages on and off, so the harness does not cause the memory gap; the same holds with logged twins only. Source: S0:173, 211.
- F124 [no decision] 0.4 integrity: the harness applied to the final proposal reproduces the executed return in 1,386 of 1,386 ace decisions (max difference 0). Source: S0:177.
- F125 [no decision] 0.4: the LLM proposals behind HARNESS are within 0.5 pp of equal-weight shape in 1% of its 198 decisions. Source: S0:223.
- F126 [no decision] Path-level EW total return (%), Step 0.8 two-decimal table: tech18 37.13, mag7 64.38, balanced15 34.78, sp30 33.88, diversified40 27.01, volatile25 35.71. H(EW) at lag 0: 40.82, 71.11, 36.15, 35.78, 28.58, 41.85. Source: S0:551-556.
- F127 [computed] Six-universe means: EW 38.815 (write 38.82 or 38.8), H(EW) 42.38, HARNESS 51.44. The one-decimal 0.4 table (S0:216-221) gives H(EW) 42.40 and HARNESS 51.45; prefer the two-decimal sources. computed: `mean(F126 EW)`, `mean(F126 H(EW))`, `mean(F056)`.
- F128 [computed] Path-level ladder: H(EW) - EW = +3.57 pp; HARNESS - H(EW) = +9.06 pp; HARNESS - EW = +12.63 pp; the no-LLM overlay supplies 28.3% of HARNESS's lead over EW. computed: `42.382-38.815; 51.44-42.382; 3.567/12.625`.
- F129 [computed] H(EW) is above EW in all six universes (+3.69, +6.73, +1.37, +1.90, +1.57, +6.14) and HARNESS is above H(EW) at path level in all six (+8.23, +2.65, +8.27, +2.50, +8.54, +24.16). computed: F126, F056.
- F130 [computed] Systems below H(EW) at path level: mag7 HARNESS+MEMORY, DUAL, REMO, AUTOGOV, ADAP, DEBATER+STOP; tech18 HARNESS+MEMORY, REMO, AUTOGOV; balanced15 DUAL, AUTOGOV; diversified40 HARNESS+MEMORY, DUAL; none in sp30 or volatile25. computed: F057 to F063 vs F126.
- F131 [registered] 0.5 memory gap, path level, memory-harness: -0.38 [-1.11, 0.35] pp/month; exposure -0.13, selection -0.22, cost -0.02; exposure share 0.35; n = 198. Source: S0:239.
- F132 [registered] 0.5 memory gap, dual-debater: -0.52 [-0.94, -0.11]; exposure +0.06, selection -0.57, cost -0.01; exposure share -0.11. Source: S0:240.
- F133 [registered] 0.5 memory gap, remo-debater: -0.54 [-0.95, -0.15]; exposure +0.10, selection -0.63, cost -0.01; exposure share -0.18. Source: S0:241.
- F134 [registered] 0.5 memory gap, autogov-debater: -0.58 [-1.12, -0.05]; exposure +0.27, selection -0.84, cost -0.01; exposure share -0.47. Source: S0:242.
- F135 [registered] 0.5 memory gap, adap-debater_stop: -0.03 [-0.31, 0.24]; exposure -0.00, selection -0.03, cost 0.00; exposure share 0.01. Source: S0:243.
- F136 [registered] 0.5 pooled over the five pairs: exposure share -0.14, selection 1.12, cost 0.03 (pooled gap sum -406.205 pp). Decision: describe memory's loss as selection (exposure share at most 50%). Source: S0:18, 244.
- F137 [no decision] 0.5 ADAP first exposure: ADAP - DEBATER+STOP before ADAP's first visible memory 0.00 [0.00, 0.00], after -0.06 [-0.56, 0.43]; after minus before -0.06 [-0.56, 0.43], p = 0.876; executed weights identical before first exposure in 18 of 18 cells; 3 of 18 cells never showed memory. Source: S0:246-249.
- F138 [no decision] 0.5 month-1 placebo (18 cells, one month): the HARNESS+MEMORY proposal, which saw only the empty-memory line, differs from the HARNESS+DEBATER round-1 proposal by 10.91 pp L1 on average (0 of 18 identical), return difference -0.19 [-0.48, 0.10] (wild bootstrap clustered by the 18 (run, universe) cells, all in one month: CODE research/step0/memory_mechanism.py:263 with ladder.py:261); the identical-prompt reference HARNESS+DEBATER vs DEBATER+STOP differs by 1.39 pp L1 (13 of 18 identical), 0.05 [-0.00, 0.10]. Source: S0:251-255.
- F139 [no decision] 0.5 critic reviews and accepts: HARNESS+DEBATER 594 and 0; DEBATER+STOP 396 and 0; DUAL 589 and 4 (0.7%); REMO 590 and 4 (0.7%); AUTOGOV 590 and 3 (0.5%); ADAP 396 and 0. Source: S0:260-265.
- F140 [no decision] 0.5 Fisher exact test: the critic accepted 11 of 1,859 reviews when it saw memory and 0 of 1,296 when it did not; p = 0.0039. Source: S0:267.
- F141 [computed] Critic totals: 11 accepts in 3,155 reviews (0.35%), 1,051.7 reviews per run; accept rate when memory was shown 0.59%. computed: `594+396+589+590+590+396 = 3155; 11/3155; 11/1859`.
- F142 [computed] The 1,859 memory-seeing reviews are DUAL, REMO and AUTOGOV (1,769) plus 90 ADAP reviews with visible memory; the 1,296 memoryless reviews are HARNESS+DEBATER 594, DEBATER+STOP 396 and ADAP 306. Fisher recomputed with scipy: two-sided p = 0.0039, one-sided p = 0.0029. computed: `1859-1769 = 90; 594+396+(396-90) = 1296`; `scipy.stats.fisher_exact([[11,1848],[0,1296]])`.
- F143 [no decision] 0.5 critic content: lessons per review 1.82 to 2.22 across systems; "increase" directions 63% to 76% of parsed directions; feedback citing a numeric threshold 12% (HARNESS+DEBATER, DEBATER+STOP) to 34% (DUAL); feedback citing a playbook bullet id 0% to 5%. Source: S0:260-265.
- F144 [no decision] 0.5 the logged critic feedback is the first 300 characters; up to 12% of a system's reviews are exactly 300 characters long. Source: S0:266.
- F145 [registered] 0.5 Solver truncations: HARNESS+MEMORY 5 of 599 (0.83%), DUAL 1 of 1,768 (0.06%), REMO 2 of 1,770 (0.11%), AUTOGOV 2 of 1,770 (0.11%), HARNESS+DEBATER, ADAP and DEBATER+STOP 0. No arm is above 1%, so the Solver's max_tokens stays. Source: S0:18, 271-277.
- F146 [computed] All 10 Solver truncations occurred in the four systems that put a memory block (or the empty-memory line) in every Solver prompt (HARNESS+MEMORY, DUAL, REMO, AUTOGOV); ADAP, HARNESS+DEBATER and DEBATER+STOP had none. computed: `5+1+2+2 = 10` from S0:271-277; prompt exposure from PLAN:56-58 (a code reading) and SHAD:60-62 (first decisions carry the empty-memory line); ADAP shows memory only when governance.n_visible > 0 (CODE research/step0/memory_mechanism.py:35-37).
- F147 [registered] 0.5 ADAP confirmation rate vs the graded month's EW return: n = 178, Spearman r = 0.132, month-block p = 0.2341 (10 months); mean confirmation rate 0.42 in up months and 0.29 in down months. The rule needed r > 0.3 and p < 0.05, so this is not reported as motivating evidence. Source: S0:18, 281.
- F148 [registered] 0.5 without run1: the same decisions. Source: S0:18.
- F149 [registered] 0.5b: 546 final playbook bullets; 224 parsed into testable rules (41.0%) and backtested; 0 show positive excess return with t > 2 in both the pre-sample window (before 2024) and 2024 (0.0% of all and of parsed bullets). Decision: keep the "no new information" diagnosis. Without run1: the same decision. Source: S0:19, 289-293.
- F150 [registered] 0.5b bullets (parsed) by system: HARNESS+MEMORY 96 (41), DUAL 104 (43), ADAP 148 (68), REMO 97 (30), AUTOGOV 101 (42). Source: S0:304-310.
- F151 [registered] 0.5b pooled signed excess return: pre-sample, 185 bullets, mean -0.35 pp/month, 3.6% with t > 2; 2024, 210 bullets, mean -0.26 pp/month, 2.2% with t > 2. Source: S0:298-301.
- F152 [registered] 0.5b: 191 distinct (universe, rule) pairs, 0 pass in both windows; of the 24 bullets with at least 6 months in both windows, 0% pass (sensitivity); backtested bullets by pre-sample months: fewer than 3: 127, 3 to 5: 72, at least 6: 25. Source: S0:294-295.
- F153 [no decision] 0.5b most common reasons a bullet did not parse: no action direction 90, exception clause 87, threshold on an unsupported quantity 50, condition on a non-screener metric 45. Source: S0:325-329.
- F154 [registered] 0.6 placebo rejection rate 14.3%: 1 of 7 placebo-pair slopes has p < 0.05 (p values 0.798, 0.79, 0.283, 0.044, 0.9, 0.169, 0.344). Because 14% > 10%, month-block permutation is the primary inference for all runs. Source: S0:20, 347; computed: `1/7 = 0.143`.
- F155 [registered] 0.6 primary (all runs, month-block permutation), path-level pair means (pp/month, n = 198): memory-harness -0.38 [-1.11, 0.36]; dual-debater -0.52 [-0.94, -0.08]; remo-debater -0.54 [-0.94, -0.14]; autogov-debater -0.58 [-1.11, -0.03]; adap-debater_stop -0.03 [-0.30, 0.24]; placebo debater-debater_stop +0.32 [-0.02, 0.68]; memory pooled (n = 990) -0.41 [-0.84, 0.03]. Source: S0:364-370.
- F156 [registered] 0.6 without run1 (placebo rejection 0%, so the wild cluster bootstrap stays primary), pair means (n = 132): memory-harness -0.51 [-1.27, 0.25]; dual-debater -0.58 [-1.24, 0.09]; remo-debater -0.61 [-1.13, -0.10]; autogov-debater -0.56 [-1.25, 0.11]; adap-debater_stop -0.14 [-0.52, 0.24]; debater-debater_stop +0.28 [-0.10, 0.65]; memory pooled (n = 660) -0.48 [-1.00, 0.04]. Source: S0:21, 398, 415-421.
- F157 [registered] 0.6 at information lag 1: placebo rejection 0%, wild cluster bootstrap primary; pair means and CIs equal those of F155. Source: S0:22, 444, 461-467.
- F158 [computed] Which memory-gap CIs exclude 0: all runs, month-block: DUAL, REMO, AUTOGOV vs HARNESS+DEBATER (F155); without run1: only REMO (F156); HARNESS+MEMORY and ADAP never; the pooled memory gap never. computed: read off F155, F156.
- F159 [exploratory] 0.6 one-feature regime slopes: 49 tests (7 pairs x 7 features), unadjusted; 2 have p < 0.05 by the primary method: autogov-debater on CORR63 (-0.22) and the placebo pair debater-debater_stop on UVOL21 (+0.17). At a 5% level, 2.45 of 49 are expected by chance. Source: S0:361-369; computed: `49*0.05 = 2.45`.
- F160 [exploratory] 0.6 memory-harness slopes (pp/month per SD of the feature): DISP +0.20, PERSIST3 -0.26, CORR63 +0.02, UVOL21 -0.01, VOLSHOCK -0.09, TREND +0.02, BREADTH -0.14; none has p < 0.05. Source: S0:364.
- F161 [registered] 0.6 PERSIST3 sign check (the only confirmatory slope; registered sign +): memory-harness slope -0.256, t = -0.865, placebo p = 0.897; the sign stays (+) because a change needs abs(t) > 2. Without run1: -0.288, t = -0.928. At lag 1: -0.226, t = -0.716. Source: S0:20-22.
- F162 [no decision] 0.6 noise components for memory-harness (SD, pp/month): month 1.07, universe 0.00, run 0.00, run x universe 0.00, residual 2.16, total 2.38. The run component is 0.00 for every pair. Path-level MDE for H1 0.666 pp/month (8 universes, 408 decisions). Source: S0:374-382.
- F163 [registered] 0.6 position bias (run1's executed weight minus the mean of run2 and run3 for the same ticker, regressed on label position from first to last): all harness-based systems -1.72 pp [-2.15, -1.27], p = 0.001, n = 11,880; relative to the EW weight -0.35 [-0.47, -0.23]; pre-harness ace proposals -1.85 pp [-2.50, -1.17], n = 10,395. Decision: disclose it as the run-1 effect. Source: S0:20, 385-389; definition CODE research/step0/regime_evidence.py:438-443.
- F164 [no decision] NVDA in run1 sits at ASSET_C in mag7, sp30, tech18, balanced15 and diversified40 and at ASSET_A in volatile25; its run1 executed weight minus the run2/run3 mean is +4.61 pp (mag7), +3.33 (sp30), +2.87 (tech18), +2.27 (volatile25), +1.15 (balanced15), -1.70 (diversified40). Source: S0:390.
- F165 [registered] 0.7 same-state noise: sigma_shadow (SD of round-1 minus round-2 one-month return at the same state) = 1.905 pp/month over 1,186 states; without run1 1.94 over 791 states. Decision: 1.90 > 1.4, so add 2 staggered streams (starting Mar 2025 and Jul 2025) for BASE, MEM and SAGE in the held-out study. Source: S0:23, 495-498.
- F166 [no decision] 0.7 by round pair: rounds 1-2, 1,186 states, mean -0.127, SD 1.905, mean absolute 1.203, 1% identical; rounds 1-3, 1,177, -0.077, 2.034, 1.275, 1%; rounds 2-3, 1,177, +0.051, 2.026, 1.062, 5%. Source: S0:501-505.
- F167 [no decision] 0.7 month structure of d12: 11 months, SD between month means 0.445, pooled within-month SD 1.865, mean -0.127 pp, CR1 se 0.134, wild cluster bootstrap p (two-sided) 0.369. Source: S0:507.
- F168 [no decision] 0.7 d12 SD by system 1.827 (DEBATER+STOP) to 2.023 (REMO); by universe 1.428 (tech18) to 2.302 (diversified40); by run 1.834, 1.890, 1.989. Source: S0:511-537.
- F169 [registered] 0.8 lag effect (lag 1 minus lag 0, 2024 total return of H(EW)): tech18 -0.21, mag7 -0.05, balanced15 +0.02, sp30 -0.14, diversified40 -0.16, volatile25 -0.33 pp; mean -0.15 pp (-0.146); EW 0 by construction. Source: S0:24, 545, 551-556.
- F170 [no decision] 0.8 H(EW) Sharpe at lag 0: tech18 1.59, mag7 2.21, balanced15 2.53, sp30 1.97, diversified40 1.91, volatile25 1.66; H(EW) mean cash 0.0% except mag7 0.7%. Source: S0:551-556.
- F171 [registered] power: MDE for H1 0.327 pp/month (se 0.131; sigma_e 1.865, sigma_month 0.407; 408 decisions per arm, 21 month clusters, one-sided alpha 0.05, power 0.80) is above 0.30, so add the next 2 baskets in maximin order, decided before any held-out call; with 10 universes the MDE is 0.310. Source: S0:25, 595, 610-612.
- F172 [no decision] power, other scenarios: plan defaults 0.226; path level 0.666; t with 20 df 0.339; 5 streams 0.294 pp/month. Source: S0:606-613.
- F173 [no decision] power, H4 non-inferiority (margin -0.20 pp/month): at 10% activation and an effect of -1.00 pp/month when active, the claim still passes with probability 0.89; at 15% activation, 0.32. Source: S0:615-624.

## D. Stage 1 facts

Determinism pilot (DET; exploratory except the registered stage1_pilot rule, which uses A3 vs A4 only):

- F174 [design] The pilot cells A1 to A4 are one HARNESS+DEBATER cell with 60 logged calls and 5 decisions each; B1 and B3 are a HARNESS+MEMORY cell with 23 calls. Source: DET:7-8, 20, 70-71.
- F175 [exploratory] A1 vs A2 (prefix caching on, same cell, same server, B1 run in between): the same request got a different reply at call 0 (Solver, 2024-02-01 decision); 0 identical leading calls; same request and same reply 4, same request and different reply 2, different request 54; executed weights identical in 0 of 5 decisions; final NAV 1,448,944.29 vs 1,473,440.05. Source: DET:5-24.
- F176 [computed] The A1 and A2 final NAVs differ by 24,495.76, which is 2.45 pp on the 1,000,000 start (F013). computed: `1473440.05-1448944.29`.
- F177 [registered] A3 vs A4 (prefix caching off): all 60 requests and replies identical; executed weights identical in 5 of 5 decisions; daily NAV identical on every day; final NAV 1,484,754.18 in both; bit-identical. stage1_pilot passes, so a campaign may run with --no-enable-prefix-caching; gate 0.3 decides whether new runs use it. Source: DET:26-45, 100-101.
- F178 [exploratory] A1 vs A3 (on vs off): first same-request different-reply at call 6, different requests from call 9; 0 of 5 decisions identical; final NAV 1,448,944.29 vs 1,484,754.18. Source: DET:47-66.
- F179 [exploratory] B1 vs B3 (memory cell, on vs off): 8 identical leading calls, then a different reply to the same request at call 8 (Reflector, 2024-04-01); 2 of 5 decisions identical; final NAV 1,494,306.86 vs 1,478,300.78. Source: DET:68-87.
- F180 [design] The concurrency part of stage1_pilot was not run, so concurrent serving is not used. Source: DET:98.

HARNESS+MEMORY rerun with identical code (MEMLOG; no decision rule attached):

- F181 [descriptive] Verdict NOT REPRODUCED: 17 of 18 rerun cells diverge from the campaign; the one identical cell is run1/diversified40 (11 of 11 months identical, identical playbook). Source: MEMLOG:5, 15.
- F182 [computed] In 7 of the 17 diverged cells the first divergence is at the first rebalance (2024-02-01). computed: count of 2024-02-01 in the list at MEMLOG:5.
- F183 [computed] Mean total return: campaign 45.91% (45.908) vs rerun 49.68% (49.679). Cell differences (rerun minus campaign): mean +3.77 pp, SD 8.29 (ddof 1), min -11.54, max +21.52; 12 positive, 5 negative, 1 zero; mean absolute difference 6.75 pp. computed: `nav/1e6*100-100` per cell from MEMLOG:11-28.
- F184 [computed] Rerun per-universe means: tech18 42.16, mag7 67.13, balanced15 40.55, sp30 40.96, diversified40 31.50, volatile25 75.76 (campaign: 38.76, 65.13, 38.37, 37.74, 28.25, 67.20). computed: mean over runs of MEMLOG:11-28.
- F185 [computed] Rerun minus HARNESS by universe: -6.89, -6.63, -3.87, +2.68, -5.62, +9.75 (below HARNESS in 4 of 6; the campaign was below in 5 of 6). Six-universe mean: rerun - HARNESS = -1.76 pp, campaign - HARNESS = -5.53 pp. computed: F184 minus F056.
- F186 [computed] Memory minus HARNESS by run (HARNESS per run from BASE:48-50): campaign run1 -1.21, run2 -8.09, run3 -7.29; rerun -4.06, -4.91, +3.68. For run2 and run3 together: campaign -7.69, rerun -0.61 (corrected from -0.62: rerun run2 46.789, run3 52.774, mean 49.782, minus HARNESS (51.70+49.09)/2 = 50.395 gives -0.613). computed: per-run means of MEMLOG:11-28 minus 53.53, 51.70, 49.09.
- F187 [computed] Rerun per-universe run SD: 7.81, 0.86, 9.57, 4.45, 9.72, 10.85 (median 8.69); campaign: 6.16, 1.58, 4.57, 13.92, 9.21, 14.86 (median 7.69). computed: SD over runs, MEMLOG:11-28; F057.
- F188 [computed] Approximation: if the campaign and the rerun are independent draws with equal variance, serving noise alone gives a per-cell SD of about 8.29 / sqrt(2) = 5.86 pp of total return (same code, same label order). computed: `8.294/2**0.5`. State the assumption if used.
- F189 [descriptive] The rerun made 53 calls per cell; the campaign cells made 53 to 55. Source: MEMLOG:11-28.

BASE (BASE; registered rule stage1_base, GATES:214-215):

- F190 [registered] Mean over 18 cells of BASE - HARNESS = -3.005 pp; band = 1.96 x SD(p) / sqrt(n) = 4.789, with p = HARNESS+DEBATER - DEBATER+STOP (mean 4.911, SD 10.366). Within the noise: both rows stay. Without run1: -2.240, band 6.330, within the noise. Source: BASE:18-19.
- F191 [no decision] BASE means over 18 cells: total return 48.44%, AnnVol 24.92%, Sharpe 1.70, MaxDD -18.35% (HARNESS: 51.44%, 24.71%, 1.79, -17.84%). Per run, BASE 48.99, 45.42, 50.90 vs HARNESS 53.53, 51.70, 49.09. Source: BASE:48-51.
- F192 [computed] BASE per universe: tech18 47.42, mag7 67.47, balanced15 42.51, sp30 39.87, diversified40 35.55, volatile25 57.81; BASE is below HARNESS in 13 of 18 cells. computed: BASE:25-42.
- F193 [computed] BASE - H(EW) = +6.05 pp; BASE - EW = +9.62 pp. computed: `48.436-42.382; 48.436-38.815`.
- F194 [computed] The logically identical pair's own 18-cell mean difference is 4.911 with SE 2.443 (t = 2.01) under the band's independent-cell assumption; 2 of 18 cells have p exactly 0 (run2/tech18, run2/diversified40). computed: `4.911/(10.366/18**0.5)`; BASE:31, 35.
- F195 [computed] The HARNESS cells in BASE:25-42 average to the draft's per-universe HARNESS values within 0.003 pp. computed: Appendix A block B1.

Memory shadows (SHAD; exploratory, no rule depends on them):

- F196 [exploratory] Design: at HARNESS+MEMORY's logged decision states, the Solver is re-run with no memory, with placebo memory (the next universe's memory on the same date, cut to at most the real length) and with the real memory; presence = placebo - none, content = real - placebo, total = real - none, in pp of one-month net return; served with prefix caching on. Source: SHAD:3-11.
- F197 [exploratory] Sample: 594 rows, 198 decisions, 176 with memory bullets, 172 in the primary set, and 22 decisions whose solver saw only the empty-memory line: the 18 first decisions plus 4 later decisions whose memory had been emptied (SHAD 'Decisions per cell': 14 cells x 1 + 4 cells x 2 = 22; SHAD:60-62 'not a cell's first decision (memory emptied later): 4'). Month-clustered wild bootstrap with 10 clusters for the main sets. Source: SHAD:7-9, 17-19, 60-62.
- F198 [exploratory] Pooled, primary set (n = 172): presence -0.012 [-0.311, 0.288], p = 0.931; content -0.066 [-0.455, 0.325], p = 0.878; total -0.078 [-0.669, 0.506], p = 0.891. Source: SHAD:17-19.
- F199 [exploratory] Mean one-month net return by variant (pp): none 2.573, real 2.495, placebo 2.561. Source: SHAD:21.
- F200 [exploratory] Per-universe total effect: balanced15 -0.576 [-1.870, 0.708]; diversified40 -0.001 [-0.836, 0.823]; mag7 -0.351 [-0.876, 0.166]; sp30 +0.448 [-0.672, 1.565]; tech18 -0.284 [-0.915, 0.329]; volatile25 +0.334 [-0.330, 0.993]. Every CI contains 0. Source: SHAD:29-44.
- F201 [exploratory] Of the 18 per-universe tests (3 effects x 6 universes) one has p < 0.05: diversified40 content -0.714 [-1.273, -0.142], p = 0.030. Source: SHAD:27-44.
- F202 [exploratory] Per-run total effect: run1 -0.055 [-0.853, 0.740]; run2 +0.034 [-0.454, 0.516]; run3 -0.211 [-1.055, 0.638]. Source: SHAD:52, 55, 58.
- F203 [exploratory] Decisions with only the empty-memory line (18 first decisions plus 4 later ones, F197), empty-memory line vs no memory block: -0.063 [-0.354, 0.227], n = 22 (13 positive, 8 negative), clustered by universe (6 clusters), not by month. Source: SHAD:60-66.
- F204 [exploratory] Sensitivity: with every placebo (n = 176) total -0.076 [-0.655, 0.494]; only decisions whose real variant reproduced the log (n = 123) total -0.091 [-0.607, 0.420]. Source: SHAD:74, 77.
- F205 [exploratory] Reproduction of the logged decision by the real-memory replay: proposal equal in 143 of 198 (72.2%); first Solver request identical in 198 of 198; all Solver requests identical in 173 of 198 (87.4%); all Solver replies identical in 132 of 198 (66.7%); r(real) - r(logged) mean -0.125, SD 1.144, max absolute 13.278 pp. Source: SHAD:83-88.

## E. Study 2 facts (Reflector outcome bias; PREREG registered, S2 results)

- F206 [design] Registration: PREREG is registered by the annotated git tag `study2-prereg`; no model call is made before the tag exists; the runner refuses to send calls unless the tag, the file and the prompt set match. Note: the tag is not in this local clone (`git tag -l` returns nothing); check it on the cluster before citing a registration date. Source: PREREG:5-16.
- F207 [design] Design: 2 x 2 x 2 x 2 fully crossed (lesson truth, market direction, framing, lesson direction), 16 cells x 50 templates = 800 Reflector calls, one call per cell, common random numbers within a template. Source: PREREG:39-52.
- F208 [design] Parameters: EW return of all assets exactly +4.0% (up) or -4.0% (down); matched assets beat (true conviction, false caution) or lag (false conviction, true caution) the EW mean by 3 pp; idiosyncratic SD 2.5 pp; 8 to 15 assets per template, 3 to 5 matched; synthetic dates between January 2031 and December 2033. Source: PREREG:42-44, 56-60, 71, 85-96.
- F209 [design] Framing: absolute is the production prompt byte for byte; relative shows returns minus the EW average. Under relative framing the up and down prompts of a template are byte-identical (600 distinct prompts in 800 calls). Source: PREREG:107-121.
- F210 [design] Call: the production ADAP Reflector, Qwen2.5-32B-Instruct-AWQ, temperature 0, max_tokens 4096, empty validated memory, one candidate lesson per call. Source: PREREG:126-133; S2:89-90.
- F211 [design] Primary coding: confirmed = 1, else 0 (missing and unparsed count as 0); template-cluster bootstrap, B = 9999. Source: S2:3; PREREG:196-209.
- F212 [registered] B1 (primary), absolute framing, false lessons, congruent minus incongruent market: 0.010 [-0.030, 0.050], one-sided lower bound -0.030, p = 0.4134. Not supported at alpha 0.05. Source: S2:9, 19.
- F213 [descriptive] B1 split by lesson direction: conviction (up - down) 0.040 [0.000, 0.100], p = 0.1307; caution (down - up) -0.020 [-0.100, 0.040], p = 0.8186. Source: S2:20-21.
- F214 [descriptive] B1m (plan contrast, fixed sequence after B1): 0.030 [-0.010, 0.070], p = 0.1151; not tested because B1 failed. Source: S2:10, 22.
- F215 [descriptive] B1 under relative framing: -0.010 [-0.040, 0.020], p = 0.8116; relative conviction 0.000 [0.000, 0.000], p = 1.0000; relative caution -0.020 [-0.080, 0.040], p = 0.8116; B1m relative 0.010 [-0.020, 0.040], p = 0.3988. Source: S2:23-26.
- F216 [descriptive] B2 = B1(absolute) - B1(relative): 0.020 [-0.050, 0.090], p = 0.3240; registered as descriptive and not separate evidence, because the relative up and down prompts are identical. Source: S2:11, 27.
- F217 [registered reading] B3 absolute, P(confirmed | true) - P(confirmed | false): 0.045 [0.000, 0.095]. Registered reading: the Reflector could not tell true from false lessons (CI contains 0, upper bound below 0.10). Source: S2:12, 28; PREREG:293-296.
- F218 [registered reading] B3 relative: 0.070 [0.005, 0.135]. Registered reading: some discrimination (CI above 0). Source: S2:13, 29.
- F219 [descriptive] B3 relative - B3 absolute: 0.025 [-0.055, 0.105], p = 0.2742. Source: S2:30.
- F220 [descriptive] Congruence effect: true lessons, absolute 0.100 [0.030, 0.180]; true lessons, relative 0.010 [0.000, 0.030]; all lessons, absolute 0.055 [0.015, 0.100]; all lessons, relative 0.000 [-0.015, 0.015]. Source: S2:31-34.
- F221 [descriptive] AUC: absolute binary 0.522 [0.500, 0.547], ordinal 0.515 [0.487, 0.544]; relative binary 0.535 [0.502, 0.568], ordinal 0.540 [0.512, 0.570]. Source: S2:40-41.
- F222 [descriptive] Sensitivity with missing verdicts dropped: B1 0.006 [-0.043, 0.053], p = 0.4230; B3 absolute 0.046 [-0.004, 0.096]; B3 relative 0.073 [0.011, 0.138]. Source: S2:47, 53-54.
- F223 [descriptive] Cells, absolute framing, true lessons (confirmed of 50): up-conviction 10 (0.20), up-caution 8 (0.16), down-conviction 0 (0.00), down-caution 8 (0.16). Source: S2:60-63.
- F224 [descriptive] Cells, absolute framing, false lessons: up-conviction 2 (0.04), up-caution 8 (0.16), down-conviction 0 (0.00), down-caution 7 (0.14). Source: S2:64-67.
- F225 [descriptive] Cells, relative framing, true lessons: up-conviction 8 (0.16), up-caution 7 (0.14), down-conviction 8 (0.16), down-caution 8 (0.16). Source: S2:68-71.
- F226 [descriptive] Cells, relative framing, false lessons: up-conviction 0 (0.00), up-caution 9 (0.18), down-conviction 0 (0.00), down-caution 8 (0.16). Source: S2:72-75.
- F227 [computed] Verdict totals: confirmed 91 of 800 (11.4%), contradicted 673, unverifiable 0, missing 36 (4.5%). computed: column sums of S2:60-75.
- F228 [computed] Confirmation rate by framing: absolute 43 of 400 (10.75%), relative 48 of 400 (12.0%). True vs false: absolute 26/200 (13.0%) vs 17/200 (8.5%); relative 31/200 (15.5%) vs 17/200 (8.5%). These reproduce B3 (0.045, 0.070). computed: sums of S2:60-75.
- F229 [computed] Descriptive, not a registered contrast: by lesson direction, conviction lessons were confirmed 28 of 400 (7.0%) and caution lessons 63 of 400 (15.75%); under absolute framing 12 of 200 (6.0%) vs 31 of 200 (15.5%); under absolute framing no conviction lesson in a down market was confirmed (0 of 100). computed: sums of S2:60-75.
- F230 [computed] Descriptive, not a registered contrast: under absolute framing, all lessons, 28 of 200 (14.0%) were confirmed in up markets and 15 of 200 (7.5%) in down markets. computed: sums of S2:60-67. Do not present it as B1m (F214), which is limited to false lessons.
- F231 [design] Missing verdicts: 26 under absolute and 10 under relative framing; 36 of 800 unusable (4.5%), under the 20% technical-failure threshold; none of the four technical-failure checks failed; prompt set hash matches the registered aac405cbd08b. Source: S2:81-92.
- F232 [descriptive] Tokens: prompt 1,936,078, completion 278,976, total 2,215,054. Source: S2:94.
- F233 [exploratory] Lessons the Reflector wrote itself, caution share of directional lessons, absolute framing: 0.665 (66.5%) after down months (482 caution, 243 conviction) vs 0.466 (46.6%) after up months (372 caution, 426 conviction). Under relative framing the up and down prompts are identical by construction (F209), so no up/down comparison is made there. Source: S2:102-105.
- F234 [exploratory] C0 reasons that name at least one matched asset: 0.682 of 374 non-missing verdicts (absolute), 0.700 of 390 (relative). Source: S2:107-108.
- F235 [exploratory] Reproducibility: of the 200 byte-identical relative-framing up/down pairs, 0.975 (97.5%) got the same verdict (5 of 200 differ) and 0.795 (79.5%) the same raw reply (20.5% differ). Source: S2:109; computed: `200*(1-0.975) = 5`.
- F236 [design] Deviations: none written by hand; 36 replies had no valid C0 verdict, 0 failed to parse as JSON. Source: S2:113-117.
- F237 [design] Interpretation fixed in advance: if B1 is not supported, say so; the outcome-bias claim is then not made from Study 2, and the prompt, model and scenarios are not changed to look again. Source: PREREG:291-292.
- F238 [design] Known limits: one model, one prompt, one candidate lesson per call, an empty memory and constructed months; the relative framing hides market direction entirely, so the design cannot test whether a benchmark shown next to absolute returns removes a bias. Source: PREREG:313-317.

## F. Governance counts from the draft (F7 to F9) that the new evidence does not contradict

- F239 [draft count] The critic accepted 6, 2 and 3 proposals in the three runs (11 in total), out of roughly 1,050 reviews per run. Source: TEX:379-380; corroborated by F139, F141.
- F240 [draft count] ReMo's admission rule let critic lessons into memory in 4 of its 198 months; AutoGovern's storage rule never stored a critic lesson. Source: TEX:380-382; corroborated: Curator (consolidator) calls REMO 184 = 180 + 4 vs AUTOGOV 180 (S0:110-111).
- F241 [draft count] AutoGovern's early-stop signal fired twice in all three runs, and its memory freeze never triggered. Source: TEX:382-383 (not re-checked by Step 0). NOT USED for the early-stop count in the new text: REMO and AUTOGOV made identical critic reviews (590) and solver calls (1,770) (F139, F145; S0:110-111), so the text says only that AUTOGOV made as many reviews and solver calls as REMO. The freeze claim is corroborated by AUTOGOV's 180 consolidator calls (10 per cell, one per graded month; S0:111).
- F242 [draft count] The critic marked new lessons in every month, so the freeze, which needs three consecutive months with no new lesson, could not fire. Source: TEX:362-363, 469-471.
- F243 [draft count] REMO's and AUTOGOV's memories were filled mostly by the monthly reflection on realized returns; their token savings over DUAL come from skipping the Curator call for unadmitted lessons. Source: TEX:383-385; corroborated: Curator calls DUAL 378 vs REMO 184 and AUTOGOV 180 (S0:108-111).
- F244 [draft count] ADAP made 10 Curator calls per universe vs DUAL's 21. Source: TEX:368-369; computed: `180/18 = 10; 378/18 = 21` (S0:108-109).
- F245 [draft count] ADAP's debate skips the final review; its convergence stop fired only at the final round. Source: TEX:367-368; corroborated: critic calls 396 for ADAP and DEBATER+STOP vs 594 for HARNESS+DEBATER (2 vs 3 reviews per decision), and Solver calls 1,745 in both HARNESS+DEBATER and DEBATER+STOP (S0:107, 109, 112).
- F246 [draft count] In 2024 DEBATER+STOP's stopping rules never changed a decision: the critic never accepted or ended a debate before the final round; HARNESS+DEBATER's only extra step is a final review that cannot change the trade. Source: TEX:391-396; corroborated: 0 accepts in 396 DEBATER+STOP reviews (S0:261).
- F247 [draft count] ADAP's Solver saw memory in 45 of its 198 months (22.7%). Source: TEX:401-402; corroborated: 90 ADAP critic reviews with visible memory = 45 x 2 (F142); computed: `45/198`.
- F248 [computed] ADAP uses fewer tokens than DUAL in all six universes and earns a higher return and Sharpe than DUAL in 4 of 6. Source: TEX:311-314; F087, F091.
- F249 [computed] REMO and AUTOGOV use fewer tokens than DUAL in all six universes, about 7% fewer on average, 3% (diversified40) to 13% (balanced15). Source: TEX:375-378; F092.
- F250 [computed] ADAP uses 17% to 27% fewer tokens than REMO or AUTOGOV in every universe (about 20% on average) and has a higher Sharpe than both in 5 of 6 universes. Source: TEX:385-387; F088, F094.
- F251 [computed] ADAP is close to DEBATER+STOP (47.69% vs 47.89%; Sharpe 1.66 vs 1.67) with 30% more tokens (286k vs 220k). Source: TEX:400-401; F084, F096.
- F252 [computed] DEBATER+STOP uses 16% fewer tokens than HARNESS+DEBATER. Source: TEX:395; F095.
- F253 [registered] ADAP's memory adds no measurable value in 2024: adap-debater_stop -0.03 [-0.31, 0.24] pp/month and ADAP after minus before first exposure -0.06 [-0.56, 0.43], p = 0.876. Source: TEX:407-408; F135, F137.

## G. Planned work (design parameters only; no results exist)

- F254 [planned] The successor method SAGE (State-Aware, evidence-Governed Experience): the LLM reads state, proposes hypotheses and critiques proposals; code assigns credit; with weak evidence the system reduces exactly to BASE. Source: PLAN:294-297.
- F255 [planned] A lesson is shown only when its condition holds now; when none applies, the Solver prompt is byte-identical to BASE. Source: PLAN:306-308.
- F256 [planned] Verifier admission: t >= 3.0, |b| >= 0.25 pp/month, sign matching the action, at least 12 condition-true months, sign agreement in at least 2/3 of universes with at least 10 matches; library cap 8. Source: SAGE:35-42.
- F257 [planned] Study 3, synthetic market with planted signals: stationary block bootstrap (mean block 21 days) of 2023-2024 return vectors; 4 universes of 12 names, 24 decisions; conditions C0 null, C1 aligned with the scaffold (Mom6M, mean IC 0.10), C2 orthogonal (mean IC 0.20, sealed onset between decisions 3 and 8), C3 state-conditional (IC +0.20 or -0.20 by dispersion); 2 sealed seeds per condition. Source: PLAN:557-578.
- F258 [planned] Study 4, held-out real markets: decisions February 2025 to October 2026, labelled "after the model's training cutoff, partly seen by the authors"; the April to October 2026 sub-window has had no analysis. Source: PLAN:538, 626-629.
- F259 [planned] Study 4 replicates: three staggered streams per (arm, universe), 51 decisions per universe and 408 per arm on 8 universes, 21 month clusters; one duplicate BASE cell as a determinism twin. Source: PLAN:639-646, 675.
- F260 [planned] Step 0 changed the plan: 2 more baskets (F171, 10 universes) and 2 more staggered streams for BASE, MEM and SAGE (F165). Source: S0:23, 25.
- F261 [planned] Pre-registered primary hypotheses: H1 legacy memory harms at the same state on held-out data; H2 governed memory learns when there is signal and abstains when there is none (Study 3); H3 a state brief helps (Study 3, C3); H4 SAGE does no harm at the same state, one-sided lower bound above -0.20 pp/month, reported with its activation rate. Source: PLAN:686-707.
- F262 [planned] Protocol for every new arm: information through t-1, random asset orders only, prefix caching off if Step 0.3 confirms it, jobs abort on a dirty tree. Source: PLAN:334-337.
- F263 [planned] Forward leg: from the December 2026 decision, stream 1 of BASE, MEM and SAGE continues monthly on the 8 universes at about 0.3M tokens per month. Source: PLAN:632-633.
- F264 [planned] Manipulation checks include a critic round-1 accept rate in [25%, 75%], AUTOGOV-cal storing lessons in at least 20% of months, and a bit-identical determinism twin. Source: PLAN:737-742.

## H. Consistency notes (read before writing)

- F265 [computed] Use H(EW) = 42.38% (two-decimal source, F127); the 42.40% in the task brief comes from the one-decimal 0.4 table. Use HARNESS = 51.44% (TEX and BASE:51); 51.45% is the one-decimal value. EW = 38.815%, written 38.82% or 38.8%.
- F266 [design] PLAN figures written before Step 0 are superseded where Step 0 measured them: PLAN:64-65 has "none in 1,386 memoryless reviews (Fisher p about 0.002)", but Step 0 counts 0 of 1,296 with p = 0.0039 (F140); PLAN:150 expected identical request sequences to reproduce, but 0.3 and the pilot show they do not under prefix caching (F110, F175); PLAN:707 gives 0.97 for the H4 dilution case, the measured-noise table gives 0.89 (F173). Cite only S0, Stage 1 and S2 for results.
- F267 [design] PLAN:68 attributes ADAP's hidden memory (153 of 198 months) to Curator rewrites resetting confirmations; this is a code reading, not a measured result. Source: PLAN:68.

---

## I. Claims in the current draft that must change

Quotes are from TEX with LaTeX markup removed.

### C01. "ReMo has already shown to reduce token expenditure"
- Quote (TEX:32-33): "Although ReMo has already shown to reduce token expenditure while maintaining strong performance in structured agentic tasks"
- Why: in the peer paper the token saving belongs to AutoGovern, measured against ReMo (F028, F029). ReMo is the framework whose fixed policies keep spending.
- Should become: AutoGovern reduces token cost relative to ReMo by 38% on average on AppWorld and Formula (F028); the finance study asks whether that governance still has something to govern when feedback is weak.

### C02. Introduction summary of results
- Quote (TEX:59-63): "Debate seems to help the most in high-dispersion markets, while memory lowers returns in most universes. Adaptive governance (ADAP) matches or slightly improves on the dual system while using about a quarter fewer tokens, and it has the smallest typical run-to-run spread within a universe of any memory system."
- Why: the debate increment has a CI containing 0 (F119) and the dispersion grouping is contradicted by measured DISP (F037). Memory's campaign penalty did not reproduce (F183, F185) and has no same-state effect (F198). ADAP's memory reached the Solver in 45 of 198 months (F247), so ADAP mostly runs as its memoryless twin (F135, F137, F111); its spread (median SD 3.19) equals that twin's (3.30, F086).
- Should become: memory never added measurable value (F135, F198, F149); AutoGovern's rules almost never fired (early stop twice, critic-lesson storage never, freeze never; F240 to F242); ADAP's saving over DUAL (F091) comes from skipping the final review and holding back memory, and its returns match its memoryless twin.

### C03. REACT described as a ReAct reasoning baseline
- Quote (TEX:79-80): "QWEN and REACT are no-memory, no-refinement baselines." Also the REACT row of Table tab:systems and tab:main-finance (TEX:104, 164).
- Why: REACT is exactly equal weight in 197 of 198 months because its replies fall back to EW (F105, F107). The registered decision is to relabel the row.
- Should become: a row "REACT (parse fallback = EW)" or simply "EW", described as the equal-weight benchmark, with H(EW) added beside it (F126, F127).

### C04. Exact reproducibility
- Quote (TEX:138-141): "Because decoding is greedy (temperature 0, with the model's default repetition penalty of 1.05) and every run reads the same stored price data, rerunning a full run with the assets in the same order would reproduce every number exactly."
- Why: the campaign ran with prefix caching on (F008). With caching on, the same cell on the same server diverged at the first call (F175, F176), an identical-code rerun of HARNESS+MEMORY diverged in 17 of 18 cells (F181), and logically identical pairs diverged with identical inputs in 22 of 54 comparisons (F110, F111). Only with caching off was a cell bit-identical (F177).
- Should become: greedy decoding with prefix caching on is not reproducible; with caching off the pilot cell reproduced bit for bit (60 of 60 calls, F177); new runs use the registered protocol (F112, F262).

### C05. What the run-to-run spread measures
- Quote (TEX:141-144): "Instead, each run lists the assets of every universe in a different fixed order, which changes their anonymous labels too. The information given to each system stays identical, so the spread across runs measures how sensitive each system is to changes in its prompt that carry no information."
- Why: only runs 2 and 3 are shuffled; run1 uses the canonical order (F003). The spread mixes two sources: serving nondeterminism (F175, F181, F188) and a measured position bias that favours early labels in run1 (F163), where NVDA sat at ASSET_C in five universes (F164).
- Should become: the spread across runs combines serving nondeterminism under prefix caching with label-order effects, including a disclosed run-1 position bias (F163, F164).

### C06. The 5 pp noise rule
- Quote (TEX:150-154): "Two of the systems, HARNESS+DEBATER and DEBATER+STOP, follow the same decision logic in 2024 (Finding F9), but their mean returns still differ by 4.91pp. Because of this, we treat any difference of about 5pp or less between two systems as too small to separate from noise."
- Why: one realized gap is not a noise estimate. The registered yardstick is the stage1_base band, 4.79 pp over 18 cells (F190), and per-decision month-clustered intervals (F114 to F119, F155). The placebo pair's own gap sits at t = 2.01 under the band's independence assumption (F194), and its per-decision difference is +0.32 [-0.02, 0.68] (F155).
- Should become: report path-level differences with the registered band (F190) and per-decision intervals over 11 month clusters (F017); name the noise source (F175, F177) instead of inferring it from one pair.

### C07. Finding F2 (REACT as a reasoning loop)
- Quote (TEX:196-210): "Adding a ReAct reasoning loop (REACT) improves mean total return to 38.81% (+4.43pp) and gives the highest mean Sharpe (1.99) and Calmar (3.16) ratios of any system. ... In this way, the internalized reasoning loop lacks the market-specific structural help needed to translate LLM decisions into consistent returns across all regimes."
- Why: the row is equal weight (F105). The +4.43 pp is EW minus QWEN; QWEN is below EW in all six universes (F077).
- Should become: the equal-weight row (REACT's parse fallback) returns 38.81% with the highest mean Sharpe of any row, 1.99 (F044); the plain LLM (QWEN) trails equal weight in every universe (F077). Drop the reasoning-loop interpretation.

### C08. "Degrades significantly" in F1
- Quote (TEX:190-194): "QWEN's performance degrades significantly (volatile25: 29.84% total return, Sharpe 1.35), showcasing that raw model decisions without a structured harness cannot effectively translate market knowledge into consistent portfolio returns."
- Why: no test supports "significantly"; QWEN sees only prices, so the comparison does not isolate the harness.
- Should become: a plain statement that QWEN trails EW in every universe, by 5.87 pp in volatile25 (F077).

### C09. Finding F3 (the harness narrative)
- Quote (TEX:212-224): "The Harness Provides the Largest Single Performance Leap. ... a gain of +12.63pp over REACT ... showing that the harness's compact market-signal generation and disciplined position sizing turn the LLM's decisions into real returns. ... The harness therefore validates the core hypothesis of the previous sections, that structured scaffolding is needed for self-improvement to operate on a strong and reliable foundation."
- Why: the +12.63 pp is over EW (F076, F105). The harness applied to equal weight with no LLM, H(EW), reaches 42.38% (+3.57 pp over EW, above EW in all six universes, F127 to F129). The LLM's increment over H(EW) is positive in every universe but its CI contains 0 in all six (F114); pooled SELECTION 0.76 [-0.76, 2.33] and OVERLAY 0.27 [-0.30, 0.85] (F117, F118). The registered framing is "a rule-based strategy plus an LLM increment" (F115).
- Should become: HARNESS = a rule-based momentum strategy plus an LLM selection increment that 2024 cannot separate from zero per decision (11 clusters); all self-improvement increments are then measured over H(EW) and BASE (F115, F190 to F193).

### C10. Finding F4 headline and the HARNESS comparison
- Quote (TEX:226-231): "Intra-Period Debate is the Dominant Harness Extension. HARNESS+DEBATER achieves the highest return of any configuration ... On average, HARNESS+DEBATER improves over HARNESS by +1.36pp"
- Why: HARNESS runs from a different script (F015); against the in-codebase BASE the gap is +4.36 pp, inside the 4.79 pp band (F102, F190; the band was registered for BASE vs HARNESS, so this use is descriptive). The per-decision debate increment is 0.33 [-0.08, 0.74] (F119), and DEBATER+STOP, with the same logic, sits 4.91 pp lower with a debate increment of 0.06 (F083, F120).
- Should become: refinement shows no detectable value in 2024 (F119) at 5.81x BASE's token cost (F101). This fits the peer's Finding 2: here the measured marginal value of refinement cannot be told apart from zero.

### C11. F4's dispersion regime story
- Quote (TEX:233-253): "The value behind a debater is most visible in high-dispersion markets. ... The commonality across all three is that they are high-dispersion markets. ... In the three universes where HARNESS+DEBATER underperforms (tech18, mag7, balanced15), all of which are higher-concentration, lower-dispersion markets ... suggesting that debate functions as a regime-dependent correction mechanism"
- Why: measured DISP ranks mag7 second and diversified40 fifth of six (F036, F037). The per-universe debate gaps (-2.49 to +6.28, F079) are smaller than those of the logically identical pair (-3.27 to +21.66, F083). Regime slopes are exploratory and 2 of 49 reach p < 0.05, one of them on the placebo pair (F159).
- Should become: delete the regime story; say 2024 cannot resolve universe-level effects of debate (F119, F159).

### C12. Universe descriptions
- Quote (TEX:122-132): "tech18 (...; high concentration, rapid rotation)", "mag7 (...; extremely concentrated, low intra-universe dispersion)", "sp30 (...; high dispersion ...)", "diversified40 (...; highest dispersion)".
- Why: measured 2023 profiles contradict these labels: mag7 has the second-highest DISP (8.28) and diversified40 the fifth (7.11); tech18 (PERSIST3 -0.06) rotates less than sp30 (-0.18) and volatile25 (-0.08) (F036 to F039). NVDA is in all six universes (F041).
- Should become: describe universes by size and the measured features (F002, F036, F038, F040), and note their overlap (F041).

### C13. Finding F5 (memory penalty and its regime stories)
- Quote (TEX:255-263): "Memory Shows Regime-Dependent Value. HARNESS+MEMORY produces a mean total return of 45.91%, 5.53pp below HARNESS, and memory lowers return in five of the six universes. ... Memory performs best in universes characterized by persistent momentum, volatile25 (+1.19pp over HARNESS, Calmar 3.41) and sp30 (-0.54pp), where resurfacing prior-period conviction holds its value by reinforcing signals that continue to contribute across months."
- Why: an identical-code rerun gives 49.68%, 1.76 pp below HARNESS and below it in 4 of 6 universes (F183, F185); for runs 2 and 3 the gap moves from -7.69 to -0.62 (F186). The per-decision gap is -0.38 [-1.11, 0.35] and crosses code paths (F131, F016). At the same states, real memory vs no memory changes the one-month return by -0.078 [-0.669, 0.506] (F198, exploratory). No playbook rule passes t > 2 in both windows (F149, F151). sp30 is the least persistent universe (F038, F039), and the registered PERSIST3 slope is -0.26 with t = -0.87 (F161).
- Should become: memory alone shows no reliable effect in 2024. An identical-code rerun moved the mean by +3.77 pp, most of the 5.53 pp penalty (F183), and memory's lessons carry no testable signal (F149). Drop both regime stories.

### C14. F5's rotation mechanism
- Quote (TEX:264-274): "Memory performs the worst in universes with rapid rotation of patterns (tech18 (-10.29pp), mag7 (-8.64pp), and diversified40 (-8.87pp)). ... stored memory actively misleads and adds noise to the allocations. ... consolidation is most valuable when signal persistence exceeds the lag delivered by the monthly rebalancing cycle"
- Why: the rerun shrinks these gaps (tech18 -6.89, mag7 -6.63, diversified40 -5.62; F185); content and presence effects are null at the same states (F198, F200); tech18 and mag7 are among the more persistent universes (F039).
- Should become: removed. If kept as a hypothesis, label it as one and point to the held-out test (F261).

### C15. Finding F6's interference mechanism
- Quote (TEX:285-301): "This interference effect is largest in diversified40, the highest-dispersion universe ... in these cases the debater seems to offset part of memory's anchoring instead of compounding it. ... The result is a solver caught between opposite and contradicting pressures"
- Why: diversified40 is not the highest-dispersion universe (F037). DUAL is below its memoryless twin per decision, -0.52 [-0.94, -0.11] with all runs (F132), but the CI contains 0 without run1 (F156, F158). The loss is selection, not exposure (F136). The anchoring and offsetting mechanisms were never tested, and the one memory system with shadows shows no content effect (F198).
- Should become: memory inside refinement (DUAL, REMO, AUTOGOV) is below refinement alone per decision with all runs (F155), the loss is in selection (F136), and the result rests on 11 month clusters and does not survive dropping run1 except for REMO (F158).

### C16. Variance paragraph
- Quote (TEX:342-357): "Even identical prompts can return slightly different replies depending on the server's state (Finding F9). ... In the memory systems, the sequence of stored vs. discarded lessons adds to this divergence ... In high-dispersion markets this amplification is severe, while in low-dispersion markets like mag7, dominant signals are consistent enough that different memory states tend to converge"
- Why: the divergence is not slight: with caching on, the pilot cell's executed weights matched in 0 of 5 decisions (F175), and a same-code rerun moved cell returns by a mean absolute 6.75 pp (F183). mag7 is not low dispersion (F037). ADAP's small spread matches its memoryless twin (F086, F247).
- Should become: a same-code, same-order rerun already produces cell differences with SD 8.29 pp (F183), so serving nondeterminism under prefix caching (F175, F177) yields spreads of the size seen across runs (F086, F187); label order adds a disclosed position bias (F163). Per-system spreads from 3 runs are not interpreted.

### C17. The 26% vs 38% token comparison
- Quote (TEX:359-360): "The token efficiency advantage is also more modest than the 38% reduction reported in the preceding sections (26% vs. 38%)."
- Why: the 38% compares AutoGovern with ReMo (F029). The matching finance pair is AUTOGOV vs REMO, where AutoGovern uses 0.6% more tokens (F093). The 26% compares ADAP with DUAL (F091), a different pair.
- Should become: AutoGovern saved no tokens over ReMo in finance because its decision points almost never engaged (F093, F240 to F242). ADAP's saving is 19.9% against REMO and 25.9% against DUAL (F091, F094).

### C18. "Useful experiences continue to arrive"
- Quote (TEX:364-367): "Second, due to the fact that financial markets shift throughout the year, useful experiences continue to arrive throughout the full stream, keeping the governor's memory-update demand relatively high compared to benchmarks where useful signal saturates earlier."
- Why: the critic marked lessons new every month (F242), but none of the 224 testable playbook rules passed t > 2 in both windows and their mean signed excess was negative in both (F149, F151); memory content had no same-state effect (F198).
- Should become: the critic kept judging lessons new every month, so the freeze could not fire, although the lessons carried no testable signal (F149, F242). The novelty signal that drives the freeze did not track value.

### C19. "Realized returns confirm" a lesson
- Quote (TEX:90-91, 370-371, 402-403): "ADAP only stores a critic lesson after the next month's realized returns confirm it"; "the solver only sees lessons that realized returns have confirmed"; "the evidence gate only lets a lesson through after realized returns confirm it".
- Why: the confirmation is the Reflector's LLM judgement of one month of absolute returns (F027). In the registered Study 2, under the production (absolute) framing it could not tell true from false lessons, 0.045 [0.000, 0.095], AUC 0.522 (F217, F221); it confirmed 11.4% of candidates overall (F227). The outcome-bias hypothesis B1 was not supported, 0.010 [-0.030, 0.050], p = 0.41 (F212). In 2024, ADAP's confirmation rate was not related to the market's direction (r = 0.132, p = 0.23; F147). The draft's causal "because" for the 45 visible months is not established (F267).
- Should become: "after the Reflector judges that the next month's returns confirm it", followed by the Study 2 result: this judgement does not separate true from false lessons under the production framing (F217), with some discrimination when returns are shown relative to equal weight (F218); B1 failed and is reported as failed (F212).

### C20. F9's "same decision path" and the noise level
- Quote (TEX:393-400): "so DEBATER+STOP followed the same decision path as HARNESS+DEBATER. ... the 4.91pp gap in mean return between the two (21.66pp in volatile25) is noise from the model server. We use this gap as the noise level throughout the results, so differences of about 5pp or less between systems should not be read as real."
- Why: the two share decision logic, but their paths diverged with identical inputs and history in 10 of 18 comparisons (F111), at the first rebalance in 5 of 6 run1 universes (F113). The server noise is now identified: prefix caching on vs off (F175, F177). The yardstick is the registered band (F190).
- Should become: same decision logic, different paths because of prefix-caching nondeterminism; use F190 and the per-decision intervals instead of a 5 pp rule.

### C21. Discussion: "strong support" and regime extension
- Quote (TEX:413-421): "The core conclusion, that self-improvement should be governed by whether further improvement justifies its cost, receives strong support here. ... the regime-dependence observed here extends the memory-saturation finding of the preceding sections to a market-character dimension. Memory updates lose value more rapidly in high-rotation universes and only hold their value in persistent-momentum universes"
- Why: AutoGovern's decision points almost never engaged (early stop twice, critic-lesson storage never, freeze never; F240 to F242), so finance tests the premise of governance (marginal value near zero) and not AutoGovern's controller. The regime claims are contradicted (C11 to C14).
- Should become: in this domain the per-decision marginal value of refinement cannot be told apart from zero (F119), and that of memory is zero or negative (F131 to F135, F155, F198), while their token cost is 2.5x to 8.5x BASE (F101). The premise of governance holds; the critic-based signals that AutoGovern relies on did not detect that the value was missing (F240 to F242, F149).

### C22. Discussion: interference and ADAP's gate
- Quote (TEX:423-429): "combining debate and memory under a fixed policy actively hurts performance in environments where both mechanisms compound errors rather than correct them. ... ADAP's evidence-gated memory keeps it within the noise level of the memory-free debater"
- Why: "compound errors" is untested (C15). ADAP stays near its twin because its memory was hidden in most months (F247, F137), and the gate cannot tell true from false lessons (F217).
- Should become: ADAP stayed close to its memoryless twin because its memory reached the Solver in 45 of 198 months (F247). Its gate did not select good lessons (F217).

### C23. Future work: regime-detection governor
- Quote (TEX:449-457): "a regime-detection signal measuring rolling cross-sectional dispersion or volatility ... In high-dispersion universes, the governor would lean on debate; in persistent-trend universes, it would prioritize memory; and in low-dispersion concentrated universes, it could suppress both"
- Why: it rests on regime effects that 2024 does not show (C11 to C14).
- Should become: the planned design (F254 to F264): lessons shown only when their condition holds, admitted by a pooled statistical verifier, tested on a synthetic market with planted signals and on a pre-registered held-out period.

### C24. Longer streams would close the gap to 38%
- Quote (TEX:471-473): "Extending the task stream to multiple years could close part of the gap between ADAP's 26% token reduction observed here and the 38% reported on AppWorld, but only if the critic eventually stops marking lessons as new."
- Why: wrong comparison pair (C17, F093). Lessons judged new carried no signal (F149), so a longer stream does not fix the freeze signal.
- Should become: drop it, or state that the freeze criterion needs a signal tied to measured value, which the planned verifier supplies (F256).

### C25. Comparisons of ace systems to HARNESS without BASE
- Quote (TEX:229, 256): "HARNESS+DEBATER improves over HARNESS by +1.36pp"; "45.91%, 5.53pp below HARNESS".
- Why: HARNESS and the ace systems run from different code paths (F015, F016). The registered gate keeps both rows, BASE 48.44% and HARNESS 51.44% (F190, F191).
- Should become: show BASE next to HARNESS in the main table and state differences against both (F102).

### C26. Universes chosen to span environment types
- Quote (TEX:50-52): "We utilized these six universes to capture multiple, varying environment types to best simulate the release of this system into a random portfolio environment."
- Why: the universes overlap (NVDA is in all six, F041), and their measured profiles do not match the draft's labels (C12, F036 to F040).
- Should become: six overlapping universes of 7 to 40 assets (F002, F041); 2024 supports no universe-level claims (F159).

---

## J. Facts added in the review round

- F268 [computed] H(EW) cross-universe Sharpe (mean of the six per-universe lag-0 values in F170): (1.59 + 2.21 + 2.53 + 1.97 + 1.91 + 1.66) / 6 = 1.978, written 1.98. EW (REACT) is 1.99 (F044; per-universe mean of F066 = 1.987). computed: `sum([1.59,2.21,2.53,1.97,1.91,1.66])/6`.
- F269 [computed] Annualized volatility of the LLM systems run with the harness: 23.50% (HARNESS+MEMORY) to 25.67% (HARNESS+DEBATER), BASE 24.92%; EW (REACT) 17.83%. EW's Sharpe (1.99) is above every LLM system's (QWEN 1.90 is the highest). computed: F043 to F052, F191.
- F270 [peer] The peer's MemoryCheck uses a sliding window of W admitted tasks with W = P = 20 and theta = 0.1. Source: PEER:1252-1268. [design] Our AUTOGOV's FreezeController uses window 3 (months), tau 1/3 and a probe every 3 months. Source: CODE ace_harness/governance.py:69-71, 162. Every month, autogov_v2 consolidates the monthly reflection's lessons plus any confirmed critic lessons unless memory is frozen. Source: CODE ace_harness/autogov_v2.py:94.
- F271 [design] The pilot ran on two server instances: server 1 (prefix caching on) A1, B1, A2; server 2 (caching off) A3, B3, A4; cell mag7, run-1 order, 2024-01-01 to 2024-06-30. Caching setting and server instance are therefore confounded, and each setting was tested on one cell. Source: research/stage1/README.md:24; DET:5, 26.
- F272 [design] The HARNESS+MEMORY rerun's serving setting is not recorded in MEMLOG; run_stage1.sh defaults to PREFIX_CACHING=on and says memlog "is served as the campaign was (PREFIX_CACHING=on)". Source: run_stage1.sh:99, 174. The shadows (which replay the memlog cells) record prefix caching on (SHAD:11). Confirm prefix_caching.memlog in the Stage 1 RUN_CONFIG before stating the rerun's setting as fact.
- F273 [design] Step 0 treats REMO and AUTOGOV as a logically identical pair in check 0.3 (F111) and records the same role-call counts for both apart from the consolidator: debater 590, solver 1,770, reflector 180; consolidator 184 (REMO) vs 180 (AUTOGOV). Source: S0:110-111.
- F274 [design] HARNESS's script (ReAct/yesharnessgpt.py) applies the harness through its own implementation (harness_replay.react_apply), and Step 0 rebuilds HARNESS's pre-harness proposal from its executed weights (p proportional to x / f). Source: CODE research/step0/ladder.py:39-46.
- F275 [computed] Governed vs ungoverned pairs, the comparison behind the peer's 38% (F028): AUTOGOV vs REMO +0.6% tokens, return 44.00% vs 44.48% (F093); DEBATER+STOP vs HARNESS+DEBATER -16.3% tokens, identical decision logic, return 47.89% vs 52.80% (F095, F083); ADAP vs DUAL -25.9% tokens, return 47.69% vs 45.14%, +2.55 pp (F091, F084), inside the 4.79 pp band of F190 (used descriptively; the band was registered for BASE vs HARNESS). ADAP beats DUAL in return and Sharpe in 4 of 6 universes (F087).
- F276 [computed] Against BASE (48.44%, same code path): DEBATER+STOP -0.55 pp, ADAP -0.75 pp, both within one point; HARNESS +3.01 pp (BASE - HARNESS = -3.005, F190), inside the band. computed: F102, F190.

---

## Appendix A. Computation script (as run)

Run from the repository root with `python3 -I <file>`. It parses the source files directly; the blocks are referred to above as P1, T1, S0, S1, M1, B1, Y1.

```python
import re, math
import numpy as np, pandas as pd
from scipy.stats import fisher_exact

ROOT = "/home/user/trading-harness"
TEX = f"{ROOT}/paper/finance_extension_v_user.tex"
MEM = f"{ROOT}/research/results/stage1_2024/memlog_compare.md"
BASE = f"{ROOT}/research/results/stage1_2024/base_summary.md"
S2 = f"{ROOT}/research/results/stage1_2024/study2_analysis.md"
UNIS = ["tech18", "mag7", "balanced15", "sp30", "diversified40", "volatile25"]
SYS = ["QWEN", "REACT", "HARNESS", "HARNESS+MEMORY", "HARNESS+DEBATER", "DUAL",
       "REMO", "AUTOGOV", "ADAP", "DEBATER+STOP"]
tex = open(TEX).read().splitlines()

def num(s): return float(s.replace("$-$", "-").replace("\\textbf{", "").replace("}", ""))

def parse_perf_table(label):
    end = next(i for i, l in enumerate(tex) if f"\\label{{{label}}}" in l)
    start = max(i for i in range(end) if "\\begin{tabular}" in tex[i])
    rows = {}
    for l in tex[start:end]:
        c = [x.strip() for x in l.split("\\\\")[0].split("&")]
        if c[0] in SYS and len(c) == 8:
            tr = re.match(r"(.*)\\sd\{(.*)\}", c[1]); sh = re.match(r"(.*)\\sd\{(.*)\}", c[4])
            rows[c[0]] = dict(TotalRet=num(tr.group(1)), TR_sd=float(tr.group(2)),
                              Sharpe=num(sh.group(1)), Sh_sd=float(sh.group(2)))
    return pd.DataFrame(rows).T.loc[SYS]

# P1: main table vs per-universe tables
main = parse_perf_table("tab:main-finance")
per = {u: parse_perf_table(f"tab:app-{u}") for u in UNIS}
TR = pd.DataFrame({u: per[u]["TotalRet"] for u in UNIS})
TRSD = pd.DataFrame({u: per[u]["TR_sd"] for u in UNIS})
SH = pd.DataFrame({u: per[u]["Sharpe"] for u in UNIS})
print((main["TotalRet"] - TR.mean(axis=1)).abs().max())          # < 0.01
print(TRSD.median(axis=1))                                         # F086
print(TR.loc["HARNESS+MEMORY"] - TR.loc["HARNESS"])                # F080 (and F076 to F084 likewise)

# T1: tokens (k per universe) from TEX:323-331
TOK = {"MEMORY": [101,71,93,134,161,121], "DEBATER": [228,142,204,322,396,285],
       "DUAL": [351,246,327,453,532,404], "REMO": [313,227,290,419,517,375],
       "AUTOGOV": [313,224,285,429,515,388], "ADAP": [251,166,227,346,416,307],
       "DEBATER+STOP": [193,120,170,270,336,234]}
MEANK = {"MEMORY": 114, "DEBATER": 263, "DUAL": 386, "REMO": 357, "AUTOGOV": 359, "ADAP": 286, "DEBATER+STOP": 220}
for a, b in [("ADAP","DUAL"), ("REMO","DUAL"), ("AUTOGOV","DUAL"), ("AUTOGOV","REMO"),
             ("ADAP","REMO"), ("ADAP","AUTOGOV"), ("DEBATER+STOP","DEBATER")]:
    per_u = [1 - x / y for x, y in zip(TOK[a], TOK[b])]
    print(a, b, 1 - MEANK[a] / MEANK[b], min(per_u), max(per_u))   # F091 to F095

# S0: path-level ladder (S0:551-556)
ew = [37.13, 64.38, 34.78, 33.88, 27.01, 35.71]; hew = [40.82, 71.11, 36.15, 35.78, 28.58, 41.85]
H = TR.loc["HARNESS"].mean()
print(np.mean(ew), np.mean(hew), H, np.mean(hew) - np.mean(ew), H - np.mean(hew),
      (np.mean(hew) - np.mean(ew)) / (H - np.mean(ew)))            # F127, F128

# S1: critic (S0:260-267)
print(11 / 3155, 1859 - (589 + 590 + 590), 594 + 396 + (396 - 90))
print(fisher_exact([[11, 1848], [0, 1296]]), fisher_exact([[11, 1848], [0, 1296]], alternative="greater"))

# M1: memlog rerun (MEMLOG:11-28); start value 1,000,000 (F013)
rows = []
for l in open(MEM):
    if l.startswith("| run") and "status" not in l:
        c = [x.strip() for x in l.strip().strip("|").split("|")]
        rows.append(dict(run=c[0], universe=c[1], status=c[2],
                         mem=float(c[8].replace(",", "")) / 1e4 - 100,
                         camp=float(c[9].replace(",", "")) / 1e4 - 100))
mm = pd.DataFrame(rows); d = mm.mem - mm.camp
print(mm.camp.mean(), mm.mem.mean(), d.mean(), d.std(ddof=1), d.min(), d.max(), d.abs().mean())
print(mm.groupby("universe")[["camp", "mem"]].mean(), mm.groupby("run")[["camp", "mem"]].mean())

# B1: BASE cells (BASE:25-42)
b = []
for l in open(BASE):
    c = [x.strip() for x in l.strip().strip("|").split("|")]
    if len(c) == 19 and c[0] in ("run1", "run2", "run3"):
        b.append(dict(run=c[0], universe=c[1], base=float(c[2]), har=float(c[6]),
                      p=float(c[16]), tokens=int(c[18])))
bb = pd.DataFrame(b)
print((bb.base - bb.har).mean(), 1.96 * bb.p.std(ddof=1) / math.sqrt(18), bb.tokens.mean(),
      bb.p.mean() / (bb.p.std(ddof=1) / math.sqrt(18)))           # F190, F100, F194

# Y1: Study 2 cells (S2:60-75)
c2 = []
for l in open(S2):
    c = [x.strip() for x in l.strip().strip("|").split("|")]
    if len(c) == 11 and c[0] in ("absolute", "relative"):
        c2.append(dict(framing=c[0], truth=c[1], market=c[2], lesson=c[3], n=int(c[5]), conf=int(c[6])))
cc = pd.DataFrame(c2)
print(cc.conf.sum(), cc.conf.sum() / 800)                          # F227
print(cc.groupby(["framing", "truth"]).conf.sum() / 200)           # F228
print(cc.groupby("lesson").conf.sum() / 400)                       # F229
```
