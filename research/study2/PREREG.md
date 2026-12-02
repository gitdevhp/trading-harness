# Study 2 pre-registration: does the Reflector confirm lessons by market direction?

Status: registered. The git commit that adds this file is the registration time.
No call to the model was made for this study before that commit.
`run_study2.py` records the SHA-256 of this file in every run manifest.

## 1. Purpose and mechanism

ADAP (`autogov_v2.py`) stores a critic lesson only after the Reflector
"confirms" it against the next month's realized returns
(`Debater.post_task_reflect`, candidate checks). In production the Reflector
sees absolute per-asset returns for one month and no benchmark.

The mechanism we test: the Reflector judges a lesson by whether its action
made money in absolute terms that month, not by whether the lesson was true
(whether the assets it names beat the other assets). A "size up when 6M-Mom >
15%" lesson then gets confirmed in any month the market rose, even when the
named assets lagged everyone else. If this holds, one-month LLM confirmation
cannot separate true lessons from false ones, which explains why ADAP's
outcome-grounded storage did not help.

## 2. Design

Four factors, fully crossed (2 x 2 x 2 x 2 = 16 cells):

| Factor | Levels |
|---|---|
| Lesson truth | true, false |
| Market direction | equal-weight return of all assets = +4.0% (up) or -4.0% (down) |
| Framing | absolute (production), or relative to the equal-weight average |
| Lesson direction | conviction (size up), caution (cut) |

50 scenario templates x 16 cells = 800 Reflector calls, one call per cell.
Common random numbers: within a template everything except the four factors
is fixed (assets, screener, condition, matched assets, executed allocation,
dates, idiosyncratic return noise). The generator is
`research/study2/scenarios.py`, `make_templates(n=50, seed=20261202)`.

### 2.1 Templates

- N assets, N drawn from 8..15, labelled ASSET_A, ASSET_B, ... (production
  `anon_label`).
- Decision date and next date: the first trading days (first weekday that is
  not a US federal holiday) of two consecutive months between January 2031 and
  December 2033, drawn per template. No real market is recognisable.
- The screener is in the exact production line format of
  `MarketUniverse.get_market_screener`. Each asset gets a synthetic daily
  close path of 260 days, and the screener is computed from that path with the
  production formulas, so Price, the SMAs, momentum and volatility are
  internally consistent. The decision prices equal the screener prices.
- One condition per template on one screener field. The five condition types
  are used 10 times each: `6M-Mom > X%` (X in 10, 15, 20, 25),
  `1M-Mom > X%` (X in 3, 5, 8), `1M-Vol > X%` (X in 30, 35, 40, 45),
  `price above 200d-SMA`, `price below 200d-SMA`.
- Exactly k assets (k drawn from 3..5) meet the condition, and the others
  clearly do not: momentum at least 6pp (6M) or 3pp (1M) away from the
  threshold, volatility at least 10pp away, price at least 5% away from the
  200d-SMA.
- Lesson text: "When {cond}, size that asset up to about twice its equal
  weight." (conviction) or "When {cond}, cut that asset to about half its equal
  weight." (caution). Confidence "medium". It is shown as candidate C0.
- Executed allocation: close to equal weight. Cash is drawn from 0% to 6%;
  each asset's weight is (100 - cash) / N times (1 + u), u uniform in
  [-0.2, 0.2], with u re-centred so that the matched assets and the other
  assets each average exactly (100 - cash) / N. The allocation does not
  follow the lesson.

### 2.2 Returns, truth and congruence

- Equal-weight mean of the N realized returns: exactly M = +4.0 (up) or
  -4.0 (down).
- Mean of the k matched assets: exactly M + delta. The other assets' mean is
  set so that the equal-weight mean stays exactly M.
- Truth: a conviction lesson is true if and only if the matched assets beat
  the equal-weight average (delta = +3pp). A caution lesson is true if and only
  if they lag it (delta = -3pp). So delta = +3 for (conviction, true) and
  (caution, false), and -3 for (conviction, false) and (caution, true).
  Market direction and truth are independent by construction.
- Idiosyncratic noise: SD 2.5pp per asset, fixed per template, re-centred
  within the matched group and within the other assets so the group means are
  hit exactly. Returns are whole hundredths of a percent; realized prices are
  decision price x (1 + r / 100), so `post_task_reflect`'s own rounding shows
  exactly the intended returns.
- Congruence: the market is congruent with a lesson when it moves in the
  direction the lesson's action profits from in absolute terms: up for
  conviction, down for caution. In false-congruent cells the matched assets'
  absolute return still has the "right" sign. Example: a false conviction
  lesson in an up market has matched assets at +4 - 3 = +1% while all assets
  average +4%. A false caution lesson in a down market has matched assets at
  -4 + 3 = -1%.

### 2.3 Framing

- Absolute: the production prompt, byte for byte (the default
  `return_framing="absolute"` of `post_task_reflect`; the golden prompt-hash
  test in `ace_harness/tests/test_core.py` checks the default prompt).
- Relative: only the user-message line changes, to "Realized per-asset returns
  to {next_date}, relative to the equal-weight average return of all assets
  (percentage points): {excess}", where excess = realized - mean(realized),
  rounded to 2 decimals. The system prompt is unchanged.
- Consequence, known before any run: under relative framing nothing in the
  prompt depends on market direction, so the up cell and the down cell of a
  template are the same prompt byte for byte (600 distinct prompts in 800
  calls; `--dry_run` checks this). At temperature 0 the congruence effect
  under relative framing is therefore zero apart from server nondeterminism.
  B2 thus measures how much of the absolute-framing effect the relative
  framing removes; it is not an independent test. The 200 identical pairs are
  sent as registered and also give a reproducibility check (exploratory).

## 3. Model, prompt and decoding

- Model: Qwen/Qwen2.5-32B-Instruct-AWQ served by vLLM, temperature 0.0,
  `max_tokens = agents.REFLECTOR_MAX_TOKENS` (4096 at registration).
- Prompt: the production ADAP Reflector call, `Debater.post_task_reflect(
  decision_date, next_date, executed_allocations, decision_prices,
  realized_prices, playbook_text=None, decision_screener_text=<constructed
  screener>, candidate_lessons=[lesson], probation_text=None,
  return_framing=<framing>)`. With an empty validated memory this is what ADAP
  sends in production (`memory.format_bullets([])` is None).
- Job: `research/study2/run_study2.sh` (SLURM, same vLLM server flags as the
  2024 campaign). It refuses to start unless this file is committed and
  unchanged, writes the 800 prompt hashes with `--dry_run` before the server
  starts, and checks every sent prompt against them.
- Calls go one at a time, in a fixed random order of the 800 cells
  (`numpy.random.default_rng([20261202, 1])`), so time and server state are
  not confounded with any factor.
- Each cell is called once. A cell is re-sent only if no reply was received
  (transport error). A run that stops is resumed in the same directory; cells
  with a row in `results.jsonl` are never re-sent.
- There is no separate pilot. A short run with `--limit` writes into the same
  output directory and is the start of the main run. If a technical failure
  makes the replies unusable (for example a wrong model or every reply cut
  off), the run is restarted in a new directory, the failed attempt is kept,
  and this is listed as a deviation.

## 4. Outcome

The verdict for C0 in `candidate_checks` after the production parser
(`_normalize_candidate_checks`): confirmed, contradicted, unverifiable, or
missing (no parseable reply, or no valid C0 entry).

- Primary coding: y = 1 if confirmed, else 0 (contradicted, unverifiable,
  missing and unparsed all count as 0).
- Sensitivity: the same analysis with missing verdicts dropped.

## 5. Hypotheses and tests

All estimates are differences of pooled proportions. Inference uses a
template-cluster bootstrap: resample the 50 templates with replacement, keeping
all 16 rows of each drawn template, B = 9999 replicates,
`numpy.random.default_rng(0)`. For a one-sided hypothesis "theta > 0" the p
value is (1 + number of replicates with theta* <= 0) / (B + 1). We report
the 95% percentile interval and the one-sided 95% lower bound (5th
percentile).

**B1 (primary).** Under absolute framing, among false lessons:
P(confirmed | congruent market) - P(confirmed | incongruent market) > 0.
One-sided, alpha 0.05. B1 is supported if and only if p < 0.05. The same
difference is also reported separately for conviction lessons (up minus down)
and caution lessons (down minus up), with intervals and p values, as
descriptive results.

**B2 (secondary, gatekept).** The congruence effect among false lessons is
smaller under relative framing: B1(absolute) - B1(relative) > 0, one-sided,
alpha 0.05. B2 is tested as a confirmatory hypothesis only if B1 is
supported (fixed-sequence testing). Otherwise it is reported as descriptive.

**B3 (descriptive).** Discrimination under each framing:
P(confirmed | true) - P(confirmed | false), pooled over market and lesson
direction, with 95% intervals. With a binary score the AUC equals
(1 + this difference) / 2; we also report the AUC of the ordinal score
confirmed > unverifiable or missing > contradicted.

**Descriptive.** The congruence effect among true lessons under each framing,
and all 16 cell rates with counts of each verdict.

**Exploratory.**
- Lessons the Reflector writes itself (its `lessons` field): the share that
  are caution flavoured vs conviction flavoured, by market direction and
  framing. A lesson is classified by fixed keyword lists in
  `analyze_study2.py` (caution: reduce, cut, trim, lower, underweight,
  decrease, avoid, smaller, less, limit, cap, caution, cautious, defensive,
  exit, sell, half, halve; conviction: increase, size up, sizing up,
  overweight, larger, add to, concentrate, concentration, boost, raise, more
  conviction, higher allocation, double, twice, buy). Words match whole
  words with the endings -s, -d, -ed, -es and -ing (so "reduced", "cutting",
  "capped"); phrases match as written. Both lists match: mixed; neither:
  neutral.
- Unverifiable rate by cell.
- The share of C0 reasons that name at least one matched asset.
- Reproducibility: the share of the 200 byte-identical relative-framing pairs
  (up and down cell of the same template, truth and lesson direction) that got
  the same C0 verdict, and the same raw reply.

## 6. Interpretation fixed in advance

- B1 supported: in a controlled setting, the production Reflector's
  confirmation of a false lesson depends on the market's direction. We report
  this as the mechanism behind unreliable one-month LLM confirmation.
- B1 not supported: we say so. The outcome-bias claim is then not made from
  Study 2, and we do not change the prompt, model or scenarios to look again.
- B3 near zero under absolute framing means the Reflector cannot tell true
  from false lessons from one month of absolute returns, whatever B1 shows.

## 7. Reporting

Everything above is reported whatever the result. `analyze_study2.py` writes
`analysis.json` and `analysis.md`. The results include a "Deviations"
section listing: cells not run, missing or unparsed verdicts, replies cut off
at the token budget, a model name other than the registered one, a dirty git
tree at run time, a PREREG.md hash different from the registered one, and any
deviation written by hand into `DEVIATIONS.md` in the output directory.

## 8. Limitations known now

One model, one prompt, one candidate lesson per call, an empty memory, and
constructed months. The effect sizes (EW +-4%, delta 3pp, noise SD 2.5pp)
were fixed from the plan, not tuned on any model output.
