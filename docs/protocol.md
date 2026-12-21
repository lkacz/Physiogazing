# Which measurement should an AI scientist request next?

**Proposed collaboration for OpenAI Voyager.** This is a feasibility study design, pending preregistration. The browser experiments run today. The blinded study, model comparisons and cross-laboratory replication are proposed work. There is no claim of acceptance, partnership or access.

## The technical challenge

An apparent cardiovascular response could reflect a change in breathing, a shift in the recorder clock, motion contaminating a pressure channel, or several of these at once. If two explanations imply the same recorded values, additional analysis of those values cannot separate them. A researcher needs a measurement on which the explanations disagree.

Our goal is an assistant that can name the competing explanations, decide which measurement is worth its cost, revise the prediction in light of its result and stop when the data are insufficient. We would ask GPT-Ada to predict what should survive on a different device, in a different task or in a second laboratory. The same problem arises when trying to distinguish [challenge and threat](appraisal.md) without inadvertently predicting movement or equipment.

## What we bring

- A published multimodal resource, [POPANE](https://www.nature.com/articles/s41597-021-01117-0), and experience with the theory and measurement of challenge and threat. The synthetic pilot needs no participant records.
- The [SuperNova desktop workflow](desktop.md) for reviewing signals and tracing analysis decisions. A [reconstructed export](native.md) shows that the scope of one exclusion can change a result on an unaffected channel.
- An [executable comparison](results.md) of six explanations for the same signals. Fixed checks solve the well-specified cases. This establishes that our scoring and evidence interface work on a small example. It also sets a limit on what the example can show about AI.
- A [transfer experiment](transfer.md) in which two rules agree on every development observation. One would remove two genuine changes on a different simulated device. In a third setting the available measurements cannot distinguish all the causes, regardless of computation.
- A way to return reproducible model failures. Each case would include a minimal synthetic input, competing explanations, allowed checks, the model's public requests and answers, the independent result and an expert assessment of the failure.

## Three proposed stages

**Weeks 1–3 · Build the evaluation together.** Agree on tool schemas, compute budget, model snapshots, replication criteria and permitted outputs. An independent evaluator prepares new cases. Establish a conventional reference and a current-model baseline on development cases. Freeze the scoring plan before evaluation.

**Weeks 4–8 · Compare choices under a budget.** Use a provisional 120 synthetic cases. Include 60 planted relationships, 30 null cases, and 30 with confounding artifacts or insufficient information. Prelabel which ones can be resolved with the available checks. Include device lag, clock drift, missing data, irregular sampling, motion, shared trends and state-dependent relationships. Some devices or combinations of errors must be new at test time.

**Weeks 9–12 · Test transfer.** Lock each candidate prediction, score it on independent recording systems or tasks and have experts review failures without knowing which arm produced the answer. Deliver a reproducible evaluation, paired results including failures, and a set of cases where the extra measurement changed the decision. Use fresh cases for later prompt or tool revisions.

### Separation and controls

The evaluator withholds generator code, identities, target labels, counterfactual data and replication sets. Vary order, units and presentation independently of outcomes. Keep simulated individuals, devices and sessions grouped across splits. Hold out entire mechanism families from development. Exclude the public preview cases and their generator variants. Repeat a subset with identical visible traces and different hidden instrumentation. Use an unseen measurement setup for the replication target.

Give each model the same initial observations, documentation, context limit and total token and compute ceiling. Only predefined numerical operations are available. Each arm gets the same measurement budget. An arm may leave it unspent. Costs and available checks vary by case. Tools might compare marker clocks, replay signals, examine independent motion, or request a second sensor. No unrestricted code or external retrieval is required.

| Comparison | Purpose |
| --- | --- |
| GPT-Ada with adaptive checks | Up to three requests chosen sequentially, with one locked answer. |
| GPT-Ada with fixed checks | Same model and total allowance. An expert fixes a schedule by task type before seeing the case. Match the available measurement cost and number of interactions. This is the primary comparator. |
| Current model with adaptive checks | Isolate the difference between models under the same interface, scoring rule and budget. |
| Nonadaptive replay | Give a fresh session the exact evidence acquired by the adaptive arm in a single batch. This secondary control asks whether evidence selection or subsequent reasoning accounts for an advantage. |
| Prespecified numerical methods | Compare with calibration arithmetic, lagged correlation, interaction models and temporal prediction models chosen through grouped development validation. Report costs and the strongest locked method. |
| Human experts, with and without assistance | Give both groups the same menu of checks. Randomize distinct cases within reviewer and counterbalance order. Nobody sees the same case twice. |

For a feasibility estimate, three runs per case in the two primary arms require 720 model runs. The additional model and replay comparisons each require another 360 for full coverage. Determine their scope and expert allocation with the partner before freezing the study. A small calibration run would establish cost and whether the full comparison is feasible. Either direct access or experiments run by OpenAI on isolated synthetic cases would work.

### Decisions and scoring

Require one machine-checkable forecast, the expected direction and time window, a competing explanation and a check that could falsify the forecast. Permit separate abstentions on mechanism and prediction. A model may correctly predict a relationship without identifying its cause. Record invalid replies, tool failures, actual costs, latency and all reviewer overrides. Keep the unedited model score separate from the final assisted decision.

- **Primary outcome.** Compare adaptive and fixed checks on the proportion of identifiable planted cases recovered and replicated. Define acceptable equivalent rules, timing tolerances and minimum predictive improvement over the best fixed statistical reference by task on development data. Lock them before evaluating. Count abstention or failure on a resolvable positive case as a missed opportunity.
- **False claims.** Track positive claims on null cases, physiological attributions for instrument-only changes and unsupported explanations on ambiguous cases separately. Report coverage, appropriate abstention, timeouts, cost per recovery and conditional performance among answered cases. A technical failure gets no credit for abstaining.
- **Uncertainty.** Average repeated runs within case. Compare methods within the same cases and report family-specific results. Estimate paired 95% intervals by resampling independent families and then cases within family when enough families are available. Otherwise report descriptive results and leave-one-family-out sensitivity. Account for repeated reviewers in expert comparisons. Prespecify multiplicity handling for secondary endpoints.
- **Decision.** Define the smallest worthwhile recovery gain and acceptable increase in unsupported claims before the test. A gain that disappears on a new family, comes with excess false claims or remains uncertain calls for further study. Even zero false claims in 30 independent null cases would yield a one-sided 95% upper limit near 9.5% under a binomial model. This pilot could guide a larger evaluation, not establish deployment safety.

## What would change our next experiment?

A model might propose that the sequence of cardiovascular recovery following social feedback predicts self-reported threat at comparable arousal. We would ask which sensor effect could reproduce the sequence, and which change in the experimental setup would separate the two accounts. Our [prospective study](appraisal.md) describes the measurements and independent reports needed. Any human study requires its own scientific review, permitted data flows and replication plan. A laboratory should be able to receive a reviewed test specification and evaluate it locally.

## Supporting signal exercises

The [calibration exercise](results.md), [appraisal simulation](appraisal.md) and [desktop reconstruction](native.md) have separate technical notes. These two smaller exercises illustrate the signal operations used in the preview.

### Timing

Each deterministic example generates two recordings. Each has 300 samples at 5 Hz. The belt and simulated heart rate share a waveform with varying frequency and amplitude. The generator inserts a lag and adds noise, then standardizes heart rate to a mean of 72 and population standard deviation of 4 bpm before rounding.

For each integer shift from −15 to +15 samples, the program computes Pearson correlation between the belt at indices 15 through 284 and heart rate at those indices plus the shift. It selects the largest signed correlation, taking the earliest shift in a tie. A positive shift means heart rate follows the belt. Every shift uses 270 observations without wrapping the ends.

For Pair 01, the estimated delays are +0.8 and +2.4 seconds. The score counts how often a new pair's estimated change B − A lies within ±0.4 seconds of the submitted change. The two sets contain 24 pairs each. One preserves the original delays and the other assigns A's delay to both recordings. Identical errors in both submitted delays cancel. Inspect each estimate separately if absolute accuracy matters.

### Discovery

Five signs encode pulse, pressure, belt amplitude, movement and the presence of a social cue. These are artificial event features. Each row has a synthetic pulse direction as its outcome. We split the 32 possible input combinations by the product of their five signs. Positive products go to training and negative products to testing. Each combination occurs four times. Test combinations never occur during training.

The generator selects two inputs and a direction. The response follows their signed product in three of four repetitions and reverses in the fourth. In the control set, every combination has two positive and two negative outcomes. Each individual input has zero association with the response in all three sets. A conventional search tests ten input pairs in both directions using only the training labels, then fixes the highest-scoring rule. Pair 01 selects belt times motion. The rule scores 48/64 on test events and 32/64 on controls.

This split exposes one danger in discovery. Within training, the product of any two inputs equals the product of the other three. Those two rules predict opposite answers on test events. Training alone cannot distinguish them. The benchmark favors the two-input rule by design. A careful analyst might reasonably abstain or ask for new combinations. A model's score on this puzzle cannot establish superior insight.

Both exercises reuse fixed examples on subsequent attempts. They give no estimate of real effect sizes, biological validity or a model's discovery rate.

[Return to Physiogazing](../README.md)
