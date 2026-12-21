# Physiogazing

**When a physiological response and a recording error produce identical signals, can AI decide what to measure next?**

We can record far more than we can make sense of. We are building Physiogazing to help experimental psychophysiologists discover patterns across the body, behavior and social interactions. Our first question is whether the timing of cardiovascular and respiratory responses helps distinguish **challenge from threat at similar levels of arousal**. A recording artifact can look just as convincing as a discovery.

**[Download the offline preview](https://github.com/lkacz/Physiogazing/archive/refs/heads/main.zip) · [Inspect a failure](docs/transfer.md) · [Read the Voyager proposal](docs/protocol.md) · [Reproduce the results](#reproduce-the-results)**

### A two-minute research problem

Heart rate appears to follow breathing **1.6 seconds later** in the second block. The effect repeats. In one simulation the entire change disappears when we recalibrate the recorder. In another the change survives. The original waveforms are identical.

We want to work with OpenAI through [Voyager](https://openai.com/index/voyager/) to test whether GPT-Ada can choose an informative check while it is still possible to collect it, revise a hypothesis and predict what will replicate on a new device. We would return reproducible failure cases and expert assessments, including cases where the right answer is to withhold judgment.

![Two synthetic recordings and independent instrument checks in Physiogazing](assets/evidence.png)

## Try the preview

[Download the ZIP](https://github.com/lkacz/Physiogazing/archive/refs/heads/main.zip), extract the folder and open **index.html**. The preview runs offline in a modern browser without a server, installation or model key. All measurements are synthetic. The results here come from deterministic methods. No GPT-Ada evaluation has been conducted.

In **Investigation**, try **Check the clocks** and **Check the processing**. Choose an explanation and predict the delay change after calibration. Lock your answer. Select **Try the same traces with a different cause** and compare the predictions. [Inspect the answer key and limitations](docs/results.md).

| Open this view | What to try | What it tests |
| --- | --- | --- |
| **Lab transfer** | Fit on Lab A, lock the rule, then inspect B02. | [Two rules score 16/16 in A. One falls to 8/16 in B.](docs/transfer.md) |
| **Challenge & threat** | Move the slider from +100 to −100. | Does a cardiovascular rule still work when movement changes its association with the task? |
| **SuperNova** | Compare excluding pressure alone with excluding both channels. | Can a cleaning decision remove a genuine response in a second signal? |
| **Signal lab** | Adjust delays in recordings with identical averages and check 24 additional pairs against 24 controls. | Can a repeatable timing change still have an ambiguous cause? |
| **Signal lab → Explore discovery** | Combine two measurements and test a rule on new combinations. | Can a social cue or a movement signal matter only in combination with another signal? |
| **AI in Every Loop** | Inspect the six roles and review a proposed timing change. | Which actions should a researcher allow, inspect or decline? |

For a model comparison, open **Try the same investigation with an external model**. Save the synthetic challenge JSON, provide it separately to a model and review each returned request before applying it. The page makes no model calls. All visible reference results come from deterministic code. The scoring rules are open for inspection, so the browser exercises are unsuitable for blinded evaluation.

## Why challenge and threat?

A racing heart may accompany a task someone feels ready for or a demand that feels overwhelming. We want to understand which responses help people perform under pressure, recover from stress and enjoy what they are doing. Can physiological dynamics tell us something about a person's appraisal beyond how activated they feel?

In our **synthetic stress test**, a cardiovascular index drops from 94% to 19% accuracy in the same simulated people when we reverse a movement artifact. The underlying responses stay fixed. These numbers illustrate a failure we planted. They say nothing about human classification accuracy. The [proposed human study](docs/appraisal.md) measures challenge, threat, arousal and pleasantness separately and tests new people, tasks and laboratories.

## Where the work began

Our lab's public [POPANE dataset in *Scientific Data*](https://www.nature.com/articles/s41597-021-01117-0) covers eight biosignals and 1,157 cases across seven studies. Our [earlier meta-analysis](https://pubmed.ncbi.nlm.nih.gov/29680521/) examined the relationship between cardiovascular responses and performance. Predicting how someone experiences a situation is a separate, open question. This repository includes no participant data from either project.

We built **SuperNova** to inspect multimodal recordings, align events, document exclusions and reproduce analyses. The separate desktop engine processed a generated four-minute study for this preview. A pressure artifact overlapped 42 valid heartbeats. Excluding both channels changed task heart rate from 93.387 to 90 bpm. Excluding only pressure preserved the heart-rate response. [Verify the 36 exported summaries](docs/native.md) against an independent reconstruction.

![Reconstruction of a SuperNova pressure-only exclusion retaining all 186 heartbeats in the task](assets/desktop.png)

## AI in Every Loop

| Role | Researcher control | SuperNova desktop status |
| --- | --- | --- |
| Explain | Inspect the assumptions behind an analysis. | Implemented |
| Observe | Select the context an assistant can examine. | Implemented |
| Act | Review a proposed change and its target. | Implemented |
| Iterate | Choose the next check in light of the last result, within a budget. | Experimental implementation |
| Evolve | Test a candidate improvement against earlier failures and new cases. | In development |
| Federate | Let another lab evaluate a reviewed method on its own system. | In development |

The [desktop capability brief](docs/desktop.md) describes the separate research software. This repository contains the standalone browser preview, a manual interface for structured proposals and tests. The desktop source, participant recordings and study notes stay outside this preview.

## What would count as progress?

Two known calibration checks solve all 256 identifiable cases in our [timing benchmark](docs/results.md). There is no score left to gain on those cases. A harder test gives the model unfamiliar instruments, different measurement costs and a limited time to act.

Our [proposed blinded pilot](docs/protocol.md) would compare adaptive requests with a fixed expert schedule using the same model and budget. We would measure how often a prediction survives a new task or device, how often the model mistakes artifacts for physiological responses and when it recognizes insufficient evidence. We would start with independently generated synthetic cases. The [human study](docs/appraisal.md) is a separate proposal.

## Reproduce the results

From the repository root with Node.js 22 or later, run

```sh
node --test
node benchmark.js
```

The tests cover calibration, matched observations, challenge and threat, transfer across instruments, desktop export arithmetic, event prediction, proposal validation, file inventory and the offline design. The code uses no third-party packages. For the timing and interaction calculations, see [supporting methods](docs/protocol.md#supporting-signal-exercises).

Research preview only. No clinical guidance or inferences about identifiable people.
