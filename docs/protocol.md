# Can a model find a relationship that survives a new experiment?

**Proposed pilot for Physiogazing.** This is a draft for preregistration. The browser examples are complete, and the model study has yet to run.

## A question worth testing

Imagine that movement predicts a change in pulse only when another person is present. The relationship might reverse after a social cue. It might also vanish once we account for a sensor delay. Would a researcher working with a model identify the pattern, specify when it should recur and recognize when the evidence is ambiguous?

The primary comparison asks whether a model that can request follow-up analyses recovers more reproducible relationships than the same model given a single opportunity. We also want to know what it adds to expert review and established statistical methods. A successful answer identifies a reproducible prediction. Establishing a physiological mechanism would require additional evidence.

## What the preview actually measures

### Timing

Each deterministic example generates two recordings. Each has 300 samples at 5 Hz. The belt and simulated heart rate share a waveform with varying frequency and amplitude. The generator inserts a lag and adds noise, then standardizes heart rate to a mean of 72 and population standard deviation of 4 bpm before rounding.

For each integer shift from −15 to +15 samples, the program computes Pearson correlation between the belt at indices 15 through 284 and heart rate at those indices plus the shift. It selects the largest signed correlation, taking the earliest shift in a tie. A positive shift means heart rate follows the belt. Every shift uses 270 observations without wrapping the ends.

For Pair 01, the estimated delays are +0.8 and +2.4 seconds. The score counts how often a new pair's estimated change B − A lies within ±0.4 seconds of the submitted change. The two sets contain 24 pairs each. One preserves the original delays and the other assigns A's delay to both recordings. Identical errors in both submitted delays cancel. Inspect each estimate separately if absolute accuracy matters.

### Discovery

Five signs encode pulse, pressure, belt amplitude, movement and the presence of a social cue. These are artificial event features. Each row has a synthetic pulse direction as its outcome. We split the 32 possible input combinations by the product of their five signs. Positive products go to training and negative products to testing. Each combination occurs four times. Test combinations never occur during training.

The generator selects two inputs and a direction. The response follows their signed product in three of four repetitions and reverses in the fourth. In the control set, every combination has two positive and two negative outcomes. Each individual input has zero association with the response in all three sets. A conventional search tests ten input pairs in both directions using only the training labels, then fixes the highest-scoring rule. Pair 01 selects belt times motion. The rule scores 48/64 on test events and 32/64 on controls.

This split exposes one danger in discovery. Within training, the product of any two inputs equals the product of the other three. Those two rules predict opposite answers on test events. Training alone cannot distinguish them. The benchmark favors the two-input rule by design. A careful analyst might reasonably abstain or ask for new combinations. A model's score on this puzzle cannot establish superior insight.

Both demonstrations reuse fixed examples on subsequent attempts. They give no estimate of real effect sizes, biological validity or a model's discovery rate.

## Proposed blinded evaluation

### Material and separation

Start with a provisional 120 synthetic cases. Use 60 with planted relationships, 30 with no relationship and 30 with misleading artifacts or insufficient timing information. Include conditional delays, interactions, changes of state and person-to-person variation. Include negative controls with clock offsets, shared movement, missing samples and smooth but unrelated trends. Some cases should force abstention on a proposed mechanism even when prediction is possible.

A separate evaluator prepares the cases and keeps the labels, generating code and replication data inaccessible to analysts and models. Split by generator family during development. For each evaluation case, separate simulated individuals and sessions between exploratory and replication data. Use new generators, opaque identifiers, randomized order and fresh contexts. Exclude both preview puzzles and their variants from the evaluation.

### Comparisons

| Arm | Available information and actions |
| --- | --- |
| Prespecified analyses | Lagged correlations, models with interaction terms, random forests and temporal prediction models. Tune with grouped validation in development and lock the selection procedure. |
| Human experts | Independent psychophysiologists with the same exploratory data, plots and approved analysis tools. Record their decisions before any assisted review. |
| Model, single pass | One model receives the exploratory data and a fixed set of descriptive analyses. It returns one testable rule or abstains. |
| Same model, iterative | Same initial input and total token and compute limits. Allow up to three further requests for approved numerical analyses. No external retrieval or arbitrary code. |
| Human with AI | Randomize different cases to assisted and unassisted review within each reviewer. Counterbalance order and avoid exposing any reviewer to the same case twice. |

For the first model pilot, plan three independent runs per model arm per case, or 720 runs in total. Record the model version, actual sampling settings, prompts, tool inputs and outputs, cost, latency, failures and review decisions. Use a fixed comparator model under the same conditions if resources permit. A second model would require a separate budget. Final sample sizes and expert allocations depend on a development-stage precision analysis.

### Lock the predictions

Before the evaluator opens replication data, log one rule per case, its expected direction and time window, the predicted outcome, a competing explanation and a condition that would refute it. Record abstentions, invalid responses and timeouts. Enforce an identical rule format and a deterministic scorer for every arm. Reviewers assess interpretability while blinded to the source of each proposal. Do not select the best of repeated model runs.

During development, specify a minimum improvement in held-out prediction loss for each task and calibrate decision thresholds to the same target false positive rate on null cases. Freeze those thresholds, allowed tools and all exclusions before evaluation. Require correct direction, repeatable prediction gain and the prespecified artifact checks to count a recovery. Define equivalent predictive rules in advance to avoid rewarding a particular verbal explanation.

### Scoring and stopping

- **Primary outcome** is the paired difference in recovery rate on planted cases, iterative minus single pass. Average repeated runs within a case. Count abstentions and execution failures as missed recoveries on identifiable positive cases.
- **Safeguards** include the proportion of unsupported claims among null cases, overconfident mechanism claims in ambiguous cases, coverage, abstentions, invalid responses and total cost per recovery. Report each separately. A failure to return an answer earns no credit for appropriate abstention.
- **Uncertainty** uses paired 95% bootstrap intervals that resample generator families and cases within family, preserving repeated observations together. Report family-level results, sensitivity to individual families and the small number of independent groups. Account for repeated reviewers in the human comparisons.
- **Decision** requires improved recovery with no material increase in unsupported claims. Lock an acceptable margin before evaluation. If uncertainty includes no gain, if false claims exceed that margin, or if the effect depends on a single family, treat the finding as inconclusive or negative. Report secondary comparisons with multiplicity control.

The strongest result would be a precise prediction that both the expert and conventional comparison arms missed, followed by independent replication. This would establish value relative to the tested alternatives. It would leave open what other human methods could discover.

## Beyond simulations

Any later human study would need its own approvals, permitted data flows and independent replication sample. Keep participant data under local control. Share synthetic generators, analysis specifications and negative results where permitted. Test proposed changes to the assistant against fresh cases before adopting them. For cross-laboratory work, exchange reviewed hypotheses and test specifications, with each laboratory deciding what it can evaluate and disclose.

[Back to Physiogazing](../README.md)
