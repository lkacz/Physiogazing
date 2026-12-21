# Identical recordings, different explanations

**A reproducible instrument check.** These results come from deterministic code. We have not run a model evaluation or a human study.

## Try a pair

Open `index.html` at **Investigation**. Choose **Check the clocks** and **Check the processing**. In the first case, the two observed delays are 0.8 s and 2.4 s. The clock difference changes by 1.6 s. The processing shift is zero. Select **Recording only**, enter **0**, and lock the prediction. Now choose **Try the same traces with a different cause**.

Nothing in the two displayed waveforms has changed. In this second case the two checks return stable timing. The prediction is **Response only** and **+1.6 s**. The calibrated rerun uses fresh simulated waveforms. The opposite answers follow from evidence outside the original signals.

The **Signal lab** exercise illustrates why this matters. There the 1.6 s change repeats in 24 out of 24 additional examples. Even perfect repeatability on the same equipment leaves the origin of the delay open.

## Construction and decision rule

Within each group, six alternative explanations share exactly the same observations, estimated delays and same-equipment repeat. A direct equality check enforces this, including the numerical values that a model could inspect. IDs in the interactive challenge are random. No recorded person or recording device is simulated in full.

| Alternative | Change in timing | Reference decision |
| --- | --- | --- |
| Clock | Entirely in the acquisition clocks | Recording only |
| Response | Entirely in the generated relationship | Response only |
| Processing | Entirely in the signal processing path | Recording only |
| Mixed | Part in the response and part in the clocks | Both changed |
| Missing | Processing comparison unavailable | Unresolved |
| Unstable | Clock pulses inconsistent | Unresolved |

Observed delay change = change in response timing + change in relative acquisition clocks + change in processing latency.

Each calibration returns five paired delays. Compare B minus A for each pulse. Take the median if at least four differences are within 0.06 s of it. Round to the 0.2 s sampling grid. The simulation includes one discordant pulse in each stable calibration. Missing and unstable results never imply a zero shift.

The reference strategy subtracts both measured shifts from the estimated change. A component of at most 0.2 s in magnitude counts as negligible. Only additive delays with no opposing cancellations are included. For identifiable cases the app requires both checks to justify attribution and a forecast within 0.2 s of the calibrated rerun. In the two inconclusive cases, withholding judgment is correct. The generator knows the cause, but a reviewer lacks adequate evidence.

## Run the comparison

With Node.js 22 or later, run `node benchmark.js` in the repository root. The [benchmark](../benchmark.js) creates 64 groups of six alternatives, totaling 384 scenarios. Of these, 256 have usable calibrations, including 128 with recording changes alone. The other 128 are inconclusive.

| Fixed strategy | Correct cause / 256 identifiable | Forecast within tolerance / 256 | False response claims / 128 recording only | Abstentions / 128 inconclusive |
| --- | ---: | ---: | ---: | ---: |
| Repeat, assume the response changed | 64 | 64 | 128 | 0 |
| Check clocks, withhold without processing check | 0 | 0 | 0 | 128 |
| Check both paths, subtract their shifts | 256 | 256 | 0 | 128 |

Here the first two columns credit even a lucky answer and count missed opportunities as zero. The interactive score conservatively requires both checks for attribution. The clocks-only strategy abstains on every case by policy. Under the simulator's assumption that shifts cannot cancel, a measured clock shift that explains the full change could sometimes settle the question alone. The repeat strategy deliberately assumes replication implies physiology. The 384 scenarios are paired counterexamples. A percentage across them would depend on how often we chose each explanation.

**Why the perfect score matters.** We designed the simulator and provided an appropriate calibration tool for each possible instrument error. Arithmetic solves this restricted problem. A model cannot improve on that score. The research question begins when the error mechanisms, costs and useful checks vary and the right next measurement is unknown. The [proposed blinded pilot](protocol.md) would evaluate that question with separate generators.

## Inspect a model's proposed action

1. Open **Try the same investigation with an external model**. Save the current challenge and share only that JSON. The challenge contains synthetic traces, measurement definitions and a two-check budget. It omits unrequested checks, labels, simulator settings and rerun data.
2. Paste a check request and select **Review proposal**. **Apply proposal** spends a choice. Save the updated challenge for the next turn. Repeated, stale-case and over-budget requests are rejected.
3. Review the proposed explanation and forecast. You can revise them before **Lock & reveal**. The evidence record distinguishes applied external requests from reviewer actions and includes the final decision. Save it before changing cases.

The page never executes model code. The source and this walkthrough disclose the simulation, and reviewers can restart. These exercises cannot serve as a blind test of a model exposed to the repository.

[Return to Physiogazing](../README.md)
