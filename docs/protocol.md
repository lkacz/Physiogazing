# What we want to build

**Physiogazing is a workspace for people and AI to explore psychophysiology together.** We want researchers to bring a question, a recording or a surprising moment on a graph and leave with a better understanding of what they are seeing.

## From a question to a graph

Imagine a researcher selecting a stretch of gameplay and asking, *“What changes just after feedback?”* An assistant could notice that breathing and heart rate take longer to fall back into step after some events. The researcher could click the suggestion to see the events and signals that prompted it, including moments that do not fit.

The researcher might ask, *“Does that happen only when the player moves?”* A useful app would bring movement into the same view, show the time alignment and make it easy to compare intervals. If a device delay could explain the observation, the app should make that uncertainty visible.

## Where frontier AI fits

We want to integrate GPT-Ada into that back-and-forth. The software challenge is to keep the assistant connected to what the researcher can see and verify, even when recordings are long, instruments use different clocks and the researcher changes a setting mid-conversation.

- **Choose the context.** Let the researcher select signals, events and time windows and see what the assistant would receive.
- **Make suggestions inspectable.** Link an observation to specific intervals, units, processing settings and calculations the app can reproduce.
- **Keep the researcher in control.** Preview the effect of a proposed action, compare it with the original and let the researcher edit, accept or discard it.
- **Keep a useful record.** Save the relevant settings and decisions so a colleague can follow how an interpretation arose.

Our starting point is [SuperNova](desktop.md). Our first goal is a working version that connects the assistant to the signal viewer. In the longer term, we want researchers to carry that interaction across experiment design, recording, analysis and sharing. Useful methods could travel between labs while recordings stay local.

## What you can try today

The public browser preview uses generated examples. In **Signal lab**, the first pair has a built-in suggestion. Select **Try suggestion** to align the heart-rate traces with breathing. Switch recordings, adjust the sliders and inspect how your changes affect the result. The suggestion is an authored example of the interaction.

For a manual exchange with an external assistant, open **AI in Every Loop**. Save the current pair, decide whether to share the generated JSON, then paste a reply into the preview. The app checks the pair number and numeric ranges. For Pair 01, a valid illustrative reply is `{"example":1,"a":0.8,"b":2.4}`. Select **Review proposal in signal lab** to see it on the traces. No browser code contacts a model.

In **Investigation**, you can [review a suggested check](results.md#inspect-a-models-proposed-action) before the app applies it. You can also save a record of the checks and your decision.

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
