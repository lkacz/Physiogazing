# Challenge or threat when the heart speeds up?

The same racing heart can accompany a difficult task a person feels ready to tackle or one they feel unable to handle. Can we predict that difference in a new person doing a different task? And can we tell when the recording equipment has given us a shortcut?

## Why this remains an open question

In the biopsychosocial model, appraisals depend on perceived resources relative to demands. The familiar cardiovascular comparison considers whether cardiac output rises more and total peripheral resistance falls more under challenge. Challenge can feel unpleasant and people can experience both challenge and threat. We therefore separate **appraisal**, **pleasantness** and **arousal**. See the [challenge and threat tutorial](https://link.springer.com/article/10.3758/s13428-022-01817-4) and the [review of mixed appraisals](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2019.01255/full).

[Behnke and Kaczmarek’s meta-analysis](https://pubmed.ncbi.nlm.nih.gov/29680521/) examined 19 studies linking cardiovascular measures to **performance**. That is a different target from an individual's report of threat. The distinction matters. An association with task success supplies no estimate of the accuracy with which a model can classify someone's appraisal.

## A reproducible failure

In the preview, each simulated person has a challenge or threat label assigned before any physiology is generated. A pair of people with opposite labels has exactly the same change in heart rate. Other measurements overlap. Movement contaminates both cardiac output and resistance. The relationship between movement and label changes across tasks.

![Two artificial groups and a slider controlling the association of movement with the synthetic label](../assets/appraisal.png)

The index subtracts standardized change in total peripheral resistance from standardized change in cardiac output. Training sets the means and standard deviations. A positive index predicts challenge. This is a deliberately simple illustrative classifier. Neither the decision threshold nor its accuracy is a clinical or physiological standard.

| Movement association in the same 200 test people | Heart rate alone | Cardiovascular index | Index after ideal correction |
| --- | ---: | ---: | ---: |
| More movement with challenge | 50% | 94% | 68% |
| No systematic association | 50% | 64% | 68% |
| More movement with threat | 50% | 19% | 68% |

The familiar task shown alongside the slider uses a different 200 people and scores 96% on the index. Compare the **new task** at different slider values to isolate the effect of shifting the movement association. The baseline uses 200 other people for training. Every group is balanced. No human data or AI model contributed to these percentages.

The ideal correction knows the exact coefficients used to plant the error. We would not generally know those coefficients in a real experiment. Movement can be meaningful behavior. Removing all movement-related variation could remove part of the phenomenon being studied. The simulator also simplifies the mathematical dependence between cardiovascular quantities. A real evaluation would document how instruments derive each signal and test explicitly for shared inputs.

Run `node benchmark.js` to reproduce the table. [Inspect the generator](../appraisal.js) and its [tests](../tests/appraisal.test.js).

## Proposed human study

**Primary question.** Do the timing and coordination of physiological responses add predictive information about independently reported challenge and threat beyond felt arousal, pleasantness, task context, movement and conventional cardiovascular summaries?

1. **Elicit different appraisals.** Counterbalance tasks that change demands and resources, including practice or support. Vary movement demands independently where possible. Record task difficulty, social evaluation, speech and movement. Task assignment is an experimental condition, never a person's label.
2. **Ask people.** Collect separate graded reports of challenge, threat, demands, resources, felt intensity and pleasantness. Retain mixed and low-intensity reports. Use separate challenge and threat outcomes. Treat the pleasant versus unpleasant contrast at comparable arousal as a separate question. Prespecify how to compare trials with overlapping ratings of arousal and report how many lack a match. Equal heart-rate change cannot establish equal felt intensity.
3. **Protect the time order.** Use a fixed window ending before each prompt. Exclude the rating action, future feedback and any preprocessing that uses future samples. Keep clocks, sensor calibration, respiration, processing choices and uncertainty visible. Distinguish an unavailable channel from a zero reading.
4. **Build hard comparisons.** Fit a context and movement model, then add heart rate and the conventional hemodynamic measures, then test dynamic features. For instance, does the order in which heart rate and vascular resistance return toward baseline after feedback add information? Require the assistant to give a predicted direction, a time window and a measurement artifact that could mimic it. Include a physiology-only model and a metadata-only control. A model using self-reports of arousal or pleasantness answers a conditional research question and cannot claim physiology-only prediction.
5. **Lock and transfer.** Keep every visit from a person in the same split. Fit transforms and choose features only on training data. Test new people, then a different task, then a separate laboratory with a different measurement chain. For each outcome report the change in mean absolute error per person against the prespecified reference, with paired 95% intervals from resampling people. Report calibration, missingness and results by task. Limit inference to observed laboratories unless enough independent sites are available.
6. **Try to refute the claim.** Reverse or break the relationship between movement and appraisal. Repeat calibration after changing devices. Perturb event timing within measurement uncertainty. If a result follows a sensor, disappears on a new task or depends on a person identifier, withhold the generalization claim.

This is a research proposal. It needs independent approvals, data-use checks and a precision plan before human evaluation. The public POPANE descriptor motivates the multimodal setting. It does not establish that the specific appraisal labels or replication design proposed here are available. The first proposed collaboration uses synthetic cases.

[Research plan](protocol.md) · [Return to the preview](../README.md)
