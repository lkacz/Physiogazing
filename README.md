# Physiogazing

**Can AI tell us which measurement would distinguish a change in human physiology from an error in the recording?**

We can record far more than we can make sense of. Our goal is to build an integrated environment for experimental psychophysiology, from designing a study and collecting signals to analyzing and sharing results. We want an assistant that can notice a pattern we never thought to look for, propose a way to disprove it and predict what another laboratory will observe.

**[Try the preview](#try-the-preview) · [Measured results](docs/results.md) · [SuperNova desktop](docs/desktop.md) · [Proposed Voyager study](docs/protocol.md)**

![Physiogazing investigation with the same change in two physiological traces and two independent instrument checks](assets/evidence.png)

## Try the preview

Choose **Code → Download ZIP**, extract the folder and open **index.html**. The preview runs offline in a modern browser. All data are synthetic. It requires no server, installation, account or model key.

**The first two minutes.** In **Investigation**, two blocks show a 1.6-second change in how heart rate follows breathing. Spend two checks, choose an explanation and predict what a calibrated recorder would see. Lock your answer. Select **Try the same traces with a different cause**. The original measurements are identical. A different prediction can now be justified. [Inspect the answer key and limitations](docs/results.md).

| Open this view | What to try | What it tests |
| --- | --- | --- |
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

The [desktop capability brief](docs/desktop.md) describes the underlying research software. This repository contains the standalone Physiogazing preview, with a manual interface for structured proposals.

## The question for OpenAI Voyager

What should a model do when several explanations fit the data equally well? In our [reproducible example](docs/results.md), two known calibration checks suffice. In a real study, the relevant checks change with the instruments, processing pipeline and task. Some opportunities to take a measurement expire when the experiment ends.

We propose testing GPT-Ada on its ability to choose the next measurement under a budget, carry a prediction into an unfamiliar setting and recognize when the answer remains uncertain. We would provide reproducible synthetic failures, blinded replication cases and expert review. Our [evaluation plan](docs/protocol.md) specifies conventional, model and human comparisons. This is a proposal for [OpenAI Voyager](https://openai.com/index/voyager/). No GPT-Ada results or partnership are claimed.

## Reproduce the results

From the repository root with Node.js 22 or later, run

```sh
node --test
node benchmark.js
```

The tests cover calibration, matched observations, challenge and threat transfer, desktop export arithmetic, event prediction, proposal validation, file inventory and the offline design. The code uses no third-party packages. For the timing and interaction calculations, see [supporting methods](docs/protocol.md#supporting-signal-exercises).

Research preview only. No clinical guidance or inferences about identifiable people.
