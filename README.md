# Physiogazing

**Can frontier AI find patterns in human physiology that we have never thought to look for?**

We can record far more than we can make sense of. A physiological response might depend on when someone moves, what happens socially and which other signals change first. Even a perfectly measured average can hide that relationship.

We call the search for these patterns **Physiogazing**. Our goal is to turn a surprising observation into a prediction that another lab can try to disprove.

**Research preview** · [Try the experiments](#try-the-experiments) · [The desktop project](docs/desktop.md) · [Proposed evaluation](docs/protocol.md)

![Physiogazing with two synthetic traces, adjustable delays, and the results for repeated patterns and controls](assets/preview.png)

## Try the experiments

Download the ZIP from **Code → Download ZIP**, extract the folder and open **index.html** in a modern browser. Everything runs locally. No installation, account, model key or server is required.

### 1. Find a difference between two recordings with the same average

In **Signal lab**, both simulated heart-rate traces average 72 bpm. Switch between **Recording A** and **Recording B**. Move the delay sliders until the peaks line up with the breathing trace. Choose **Test on fresh pairs**. Then compare your estimate with **Estimate both by correlation**.

The first example gives a change of +1.6 seconds. That prediction matches all 24 additional pairs with the planted timing change and none of the 24 no-change controls. A shift in the sensor clock could also explain a delay. What independent evidence would you need before interpreting it as physiology?

### 2. Look for an interaction

In **Discovery**, a simulated social cue appears alongside pulse, pressure, belt amplitude and movement. None individually predicts the direction of the next pulse change. Open **Try your own rule** and combine two rows. Test your rule on 64 events whose input combinations were absent from training.

**Reveal conventional benchmark** shows what a simple interaction search can achieve. In the first example it gets 48 of 64 right, compared with 32 of 64 for any individual input. The generator controls these proportions. Both puzzles have conventional solutions. A useful AI system will have to earn its place against strong alternatives.

### 3. Invite an independent prediction

1. Save a challenge from **Discovery** or **AI in Every Loop** before revealing a solution.
2. Give only the downloaded JSON to another researcher or a model of your choice. Ask for the rule, a competing explanation and the requested JSON response. An abstention is a valid response.
3. Keep the same example open. Paste only the JSON response to score the predictions or inspect the suggested delays. Save the timing result for comparison.

The app makes no model calls. It checks structured replies locally and never executes model-generated code. It contains only generated examples and accepts no participant recordings. The source reveals the answers, so these exercises are suitable for demonstration and debugging. The [proposed blinded study](docs/protocol.md) would use separate, unreleased cases.

## AI in Every Loop

Physiogazing grew out of **SuperNova**, our desktop software for experimental psychophysiology. Our longer-term goal is to connect experiment design, acquisition, processing, analysis and sharing in one research environment. The [desktop capability brief](docs/desktop.md) describes the work implemented so far. This repository contains the standalone browser preview.

| Role | What a researcher should be able to do | SuperNova desktop status |
| --- | --- | --- |
| Explain | Ask how a method works and where it can fail. | Implemented |
| Observe | Let an assistant inspect a defined part of the analysis. | Implemented |
| Act | Review a proposed change and its target before applying it. | Implemented |
| Iterate | Run the next check in light of the last result, within a set budget. | Experimental implementation |
| Evolve | Turn a recurring failure into a candidate improvement and retest it. | In development |
| Federate | Let another lab evaluate a reviewed lesson on its own system. | In development |

## Reproduce the checks

With Node.js 22 or later, from the extracted folder run

```sh
node --test tests/engine.test.js tests/privacy.test.js
```

[engine.js](engine.js) defines the simulations, scoring and challenge formats. [app.js](app.js) handles the browser UI. The checks cover the timing convention, controls, separation of test inputs, proposal validation, file inventory and offline design. Review changes manually before any wider release.

This preview illustrates research methods. It contains no human measurements, clinical guidance or results from a frontier model.
