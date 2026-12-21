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

## How to explore this in the app

Open **Challenge & threat**. Move the slider from +100 through zero to −100. Watch which dots cross the decision boundary. The underlying responses, the labels and the rule stay fixed. Only the relationship between movement and the assigned label changes.

This is the kind of follow-up we want to make easy in Physiogazing. If an assistant flags a pattern, a researcher should be able to ask which observations support it and see what happens when one assumption changes. Here the simulator supplies the answer. In a real recording the app would need to distinguish measured movement, the participant’s own account and an analyst’s interpretation.

[Software vision](protocol.md) · [Return to the preview](../README.md)
