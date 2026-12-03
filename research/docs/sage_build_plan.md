# SAGE build plan (next phase, after the Stage 1 code is committed)

This turns section 4 of `plan_full.md` into components with clear file ownership,
in build order. Scope is the minimum viable version of section 5.6 (Study 2, Study 3
with one sealed seed, Study 4 on 6 universes with BASE, MEM, AUTOGOV and SAGE plus
the shuffled-brief replay). Items marked (later) wait for Stage 1 results.

Rules that hold for every component:
- Temperature 0.0. Existing systems keep byte-identical requests (golden tests).
- Every SAGE constant comes from the plan, from 2024 data used without outcomes
  (the critic threshold tau), or from unsealed dev seeds. Nothing is tuned on returns.
- No look-ahead: the brief, the verifier panel and the grammar's matching use data
  through the decision's info date; the verifier uses only rows whose outcome was
  realized before t. Poisoned-future tests are mandatory.
- With no admitted lesson and debate forced off, SAGE sends byte-identical requests
  to BASE (equivalence test).

## Components

1. **State brief** (`ace_harness/state_brief.py`). Seven blocks from closes through
   the info date (plan 4.3): universe profile from the formation window; portfolio vs
   EW and H(EW); harness state (vol target binding, cash the harness will add); regime
   percentiles vs the universe's own trailing 24 months (DISP, PERSIST3, CORR63,
   UVOL21, VOLSHOCK, TREND, BREADTH); timing; track record from the cell's own ledger;
   active verified lessons (Analyst and Curator only). A shuffled-brief variant for the
   Study 3 C3 arm and for critic rescoring. Feature code shared with
   `research/step0/regime_evidence.py`.
2. **Lesson grammar** (`ace_harness/sage/grammar.py`). The JSON grammar of plan 4.4:
   asset condition (field terciles within the universe), optional state condition,
   optional self condition, overweight/underweight action; validation, canonical form,
   matching at t, and the mechanical transform T(p) (x1.5 / x0.5 on matched equity
   weights, renormalized to the proposal's equity share, cash unchanged). Not allowed:
   cash or exposure actions, asset names, harness-IC or momentum-crash conditions,
   templates that act against the overlay.
3. **Verifier** (`ace_harness/sage/verifier.py`, CPU). Pooled panel of every study
   universe from 2021-01 (duplicate ticker-months removed, the most recent month
   excluded); next-month excess return over the universe EW; regression on the
   condition plus rank(harness score) with universe x month fixed effects, month-
   clustered SE; admission (t >= 3.0, |b| >= 0.25 pp/month, sign matches the action,
   >= 12 condition-true months, sign agreement in >= 2/3 of universes with >= 10
   matches); retirement; library cap 8; LORD++ shadow decision logged only; sham-rule
   calibration (gate G5) and grammar expressiveness on the 2024 bullets (gate G4).
4. **New roles** (`ace_harness/sage/roles.py`). Rubric critic (four 0-4 items, code
   sums them, accept iff total >= tau; symmetric evidence rule; holdings, overlay
   preview, deviation table, truthful harness text, its previous objection; no
   lessons); Analyst (replaces the Reflector: at most 3 grammar hypotheses, grades
   nothing); test Curator (merges identical canonical forms, picks at most 2 per month
   for the verifier, cannot touch evidence). New role prefixes are added to
   `llm_client._ROLE_PREFIXES` for token attribution.
5. **Governor** (`ace_harness/sage/governor.py`). Retrieval (at most 3 active lessons,
   ranked by t, conflicting pairs dropped); execution bound theta = min(1, 20pp / L1);
   memory stop (posterior P(mean < 0) > 0.8 with prior N(0, 0.5^2) after >= 4 lesson
   months, reopen below 0.5); Analyst freeze (18 hypotheses without admission -> every
   3rd month); debate gate (monitoring decisions 1-3 and every 3rd, otherwise only if
   the measured debate value >= 0; stop on accept or a move < 2pp L1; no final review).
6. **SAGE decision function** (`ace_harness/sage/decision.py`) and
   `run_monthly --systems sage` / `sage_shuffled`. Solver called twice in lesson months
   (p_base and p_mem); full logging (plan 4.7); equivalence test against BASE.
7. **AUTOGOV-cal** (opt-in Debater variant in `agents.py`): AUTOGOV as published with
   the truthful harness text and the calibrated rubric critic; everything else as
   published.
8. **Critic rescoring** (`research/stage1/rescore_critic.py`, Stage 1 GPU job): the
   ~594 logged 2024 round-1 proposals under four variants (as-is; truthful harness +
   holdings + stateful rounds; plus the true brief; plus a shuffled brief); accept rate
   and direction mix; tau = median round-1 total of the brief variant, computed without
   outcomes and frozen.
9. **Study 3, synthetic market** (`research/study3/`). Stationary block bootstrap
   (mean block 21 days) of whole-date daily cross-sectional return vectors from the
   2023-2024 snapshot, demeaned per asset plus a common drift; fake tickers, future
   dates, >= 13 months of pre-history, written as price-cache pickles; conditions C0
   (null), C1 (aligned with the harness, Mom6M), C2 (orthogonal, onset sealed), C3
   (state-conditional on dispersion); parameters sealed by hash; the CPU verifier
   simulation that predicts admission windows; the exhaustive BH grammar scan; a
   pre-registration document.
10. **Study 4, held-out campaign** (`research/study4/`): `select_universes.py`
    (pre-registered maximin baskets from an archived 2024-12-31 constituent list),
    `ReAct/yesharnessgpt.py --info-lag`, the campaign driver (info lag 1 for every arm,
    3 staggered streams, all arms of a (universe, stream) in one job, determinism twin,
    blind monitoring audit with returns masked), the analysis script for H1-H4 and
    S1-S10, and its pre-registration. (later: the universe count and stream count
    come from the Step 0 power gate and sigma_shadow.)

## Order

Components 1-5 first (CPU-testable), then 6-8, then 9-10. The freeze and registration
(plan 5.8) happen after the dev-seed synthetic run, before any sealed or held-out call.
