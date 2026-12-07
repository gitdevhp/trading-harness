# Study 2 pre-registration: does the Reflector confirm lessons by market direction?

## 0. Registration

- This file is registered by the annotated git tag `study2-prereg`. The text
  of this file at the tagged commit is the registered text. The tag's date
  (its tagger date) is the registration time.
- No call to the model is made for this study before the tag exists.
- An earlier version of this file was committed in the work-in-progress
  checkpoint 8eacb9d ("before review"). That version was an unreviewed draft.
  It is not the registration, and nothing was run from it.
- `run_study2.py` refuses to send any call unless the tag exists, HEAD
  contains it, this file equals the tagged text, and the generated prompts
  are the registered prompt set (section 3.1). `run_study2.sh` checks the
  same before it starts the model server. Every run manifest records the
  SHA-256 of this file and the tagged commit.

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
cannot separate true lessons from false ones. That would be consistent with
ADAP's result (its outcome-grounded storage did not help) and is a candidate
explanation for it. A constructed-month experiment cannot establish that link
on its own. The real-data link is the Step 0 check of ADAP's confirmation
rate against the graded month's equal-weight return (plan section 3, item
0.5).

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
  calls). At temperature 0 any market effect under relative framing is
  therefore zero apart from server nondeterminism. For this reason B2
  (section 5) is descriptive only. The 200 identical pairs are sent as
  registered and also give a reproducibility check (exploratory).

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
  2024 campaign).
- Calls go one at a time, in a fixed random order of the 800 cells
  (`numpy.random.default_rng([20261202, 1])`), so time and server state are
  not confounded with any factor.

### 3.1 Registered prompt set

`python3 -m research.study2.run_study2 --out DIR --dry_run` builds the 800
prompts with the production code and no model call: 800 prompts, 600 of
them distinct, with

prompt_set_sha256 = `aac405cbd08b8a295c79129f1d627d6347f263e90689316da018d5d41a22a56d`

(SHA-256 over the cell ids and the per-prompt SHA-256 in canonical cell
order, as computed by `run_study2.prompt_set_sha256`). A run that sends calls
refuses to start if the prompts it generates have another hash. Each prompt
actually sent is hashed and must equal its precomputed hash, and every row
already in `results.jsonl` must carry the same hash when a run is resumed.
The analysis lists a deviation if the run's prompt set differs from the
registered one.

### 3.2 Runs, resumes and technical failure

- Each cell is called once. A cell is re-sent only if no reply was received
  (transport error). A run that stops is resumed in the same directory; cells
  with a row in `results.jsonl` are never re-sent. Only one process may use a
  run directory at a time.
- A resume on a commit in which `ace_harness/agents.py`,
  `ace_harness/llm_client.py`, `research/study2/scenarios.py` or
  `research/study2/run_study2.py` changed since the first session is refused
  unless explicitly overridden; an override is a deviation. Sessions on
  different commits are listed as a deviation in any case.
- There is no separate pilot. A short run with `--limit` writes into the same
  output directory and is the start of the main run.
- Until all 800 cells have a row, `analyze_study2.py` writes only a quality
  summary: row counts, and the total numbers of replies cut off at the token
  budget, not parseable as JSON, or without a valid C0 entry, plus the model
  and decoding checks below. It computes no verdict rate and no hypothesis
  estimate. The hypotheses are computed only on the complete run.
- Technical failure is judged from that quality summary alone, before the
  run is complete. It is one of:
  (a) the served or configured model is not the registered model;
  (b) the temperature is not 0, or `max_tokens` is not 4096;
  (c) the prompts sent are not the registered prompt set (section 3.1);
  (d) at least 50 replies have been received and more than 20% of them are
  unusable (cut off at the token budget, not parseable JSON, or without a
  valid C0 entry).
- On a technical failure the job is stopped, the failed directory is kept,
  the cause is fixed, and the run starts again from the first cell in a new
  directory. This is listed as a deviation. A cause that could be fixed only
  by changing the registered prompt, model or decoding is not a technical
  failure: the run continues as registered and the problem is reported.
- Once all 800 cells have a row, the run is never restarted, for any reason.
  Any problem found afterwards is reported as a deviation.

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
value is (1 + number of replicates with theta* <= 0 + number of replicates in
which theta* is undefined because a group is empty) / (B + 1). We report the
95% percentile interval and the one-sided 95% lower bound (5th percentile)
over the defined replicates.

**B1 (primary).** Under absolute framing, among false lessons:
P(confirmed | congruent market) - P(confirmed | incongruent market) > 0.
One-sided, alpha 0.05. B1 is supported if and only if p < 0.05. The same
difference is also reported separately for conviction lessons (up minus down)
and caution lessons (down minus up), with intervals and p values, as
descriptive results.

How B1 relates to the plan: plan section 5.1 words B1 as P(confirmed | false,
market up) - P(confirmed | false, market down). We refine that to congruence
because the mechanism is about the absolute profit of the lesson's action. A
conviction lesson's action profits in an up market and a caution lesson's
action in a down market. A Reflector driven by the action's absolute outcome
confirms false conviction lessons in up months and false caution lessons in
down months; pooled over lesson direction, these two effects cancel in the
plan's contrast. The plan's contrast is kept as B1m.

**B1m (secondary, fixed sequence after B1).** Under absolute framing, among
false lessons, pooled over lesson direction: P(confirmed | market up) -
P(confirmed | market down) > 0. With the balanced design this equals
(B1 conviction - B1 caution) / 2. One-sided, same bootstrap, alpha 0.05. It is
tested as a confirmatory hypothesis only if B1 is supported; otherwise it is
reported as descriptive.

**B2 (descriptive).** B1(absolute) - B1(relative), with its interval and
one-sided p. Because the relative-framing up and down prompts are identical
(section 2.3), B1(relative) is zero at temperature 0 apart from server
nondeterminism, so B2 equals B1 up to that noise. It is not separate evidence
that relative framing removes the bias, and it is never reported as a
supported hypothesis.

**B3 (descriptive).** Discrimination under each framing:
P(confirmed | true) - P(confirmed | false), pooled over market and lesson
direction, with 95% intervals. With a binary score the AUC equals
(1 + this difference) / 2; we also report the AUC of the ordinal score
confirmed > unverifiable or missing > contradicted. We also report
B3(relative) - B3(absolute) with its interval and one-sided p, as a
descriptive result.

**Descriptive.** The congruence effect among true lessons under each framing,
and all 16 cell rates with counts of each verdict.

**Exploratory.**
- Lessons the Reflector writes itself (its `lessons` field): the share that
  are caution flavoured vs conviction flavoured, by market direction and
  framing. Only the action clause of a lesson is classified: for a lesson that
  starts with "When", "Whenever" or "If", the text after its first comma or
  "then"; otherwise the whole lesson. The classifier in `analyze_study2.py`
  is fixed now:
  - caution words: reduce, cut, trim, underweight, decrease, avoid, smaller,
    cap, caution, cautious, defensive, exit, sell, half, halve;
  - caution patterns: "lower", "less" or "limit" followed (after optional
    "the", "its", "their", "that", "this", "of", "to") by weight, weighting,
    allocation, exposure, position or stake; "size ... down" with at most
    three words in between;
  - conviction words: increase, overweight, larger, concentrate,
    concentration, boost, raise, double, twice, buy;
  - conviction patterns: "size ... up" with at most three words in between;
    "add to"; "allocate more"; "more", "higher" or "larger" followed by
    weight, weighting, allocation, exposure, position or stake; "more
    conviction".
  Words match whole words with the endings -s, -d, -ed, -es and -ing (so
  "reduced", "cutting", "capped"), case-insensitive. Both lists match: mixed;
  neither: neutral.
- Unverifiable rate by cell.
- The share of C0 reasons that name at least one matched asset.
- Reproducibility: the share of the 200 byte-identical relative-framing pairs
  (up and down cell of the same template, truth and lesson direction) that got
  the same C0 verdict, and the same raw reply.

## 6. Interpretation fixed in advance

- B1 supported: in a controlled setting, the production Reflector confirms a
  false lesson more often when the market moved the way the lesson's action
  profits from in absolute terms. We describe this as outcome bias: the
  confirmation follows the action's absolute outcome rather than the lesson's
  truth. We present it as a candidate mechanism for unreliable one-month LLM
  confirmation; the real-data link is the Step 0 check named in section 1.
- "By market direction" is used only in the congruence sense above. The
  claim that the Reflector confirms false lessons more often in up months is
  made only if B1m is supported.
- B1 not supported: we say so. The outcome-bias claim is then not made from
  Study 2, and we do not change the prompt, model or scenarios to look again.
- B3 under each framing is read as follows. If its 95% interval contains 0
  and its upper bound is below 0.10: the Reflector could not tell true from
  false lessons under that framing. If its 95% interval lies above 0: some
  discrimination, reported with the estimate. Otherwise: inconclusive.
- Numbers from an incomplete run are not interpreted.

## 7. Reporting

Everything above is reported whatever the result. `analyze_study2.py` writes
`analysis.json` and `analysis.md`. The results include a "Deviations"
section listing: cells not run, missing or unparsed verdicts, replies cut off
at the token budget, a model name other than the registered one, a
temperature other than 0 or a token budget other than 4096, a dirty git tree
at run time, sessions on different commits, any override flag used, a
missing registration, a PREREG.md hash or prompt set different from the
registered one, any session that started before the registration time, and
any deviation written by hand into `DEVIATIONS.md` in the output directory.

## 8. Limitations known now

One model, one prompt, one candidate lesson per call, an empty memory, and
constructed months. The effect sizes (EW +-4%, delta 3pp, noise SD 2.5pp)
were fixed from the plan, not tuned on any model output. The relative framing
hides the market's direction entirely, so this design cannot test whether a
benchmark shown next to absolute returns would remove the bias.
