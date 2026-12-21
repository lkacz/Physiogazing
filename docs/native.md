# A pressure artifact during a genuine heart-rate change

**A test of the SuperNova desktop engine on generated beats** · [Exported values](native.json) · [Independent check](../tests/native.test.js)

A sensor shifts just as the task gets harder. Should a reviewer throw away those 24 seconds? In this example, the pressure reading is contaminated and the heart-rate response is genuine by construction. The choice changes the conclusion.

## Three decisions on the same measurements

![The browser reconstruction of the pressure-only decision and its effect on the heart-rate channel](../assets/desktop.png)

We ran SuperNova 0.1.0 Research Preview locally through the processing and export services used by the desktop application. The table shows arithmetic means over beats. The two-minute rest block averaged **75 bpm** and **121 mmHg** in all three runs.

| Decision | Task heart rate | Beats used | Task systolic pressure | Beats used |
| --- | ---: | ---: | ---: | ---: |
| Automated pass | 93.387 bpm | 186 | 125.516 mmHg | 186 |
| Exclude the interval from pressure only | 93.387 bpm | 186 | 121.000 mmHg | 144 |
| Exclude it from both channels | 90.000 bpm | 144 | 121.000 mmHg | 144 |

The automated pass corrected one isolated pressure spike. It also **flagged a sustained pressure shift for review** while keeping the readings in the mean. This left an apparent rise of 4.516 mmHg. The targeted exclusion removed the bias in this example. Excluding both channels erased 42 valid heart-rate readings, attenuating the task mean by 3.387 bpm.

The simulation supplies the reason to exclude pressure. A genuine pressure rise could produce the same observations. In a real study, check an independent sensor, a device log or another source of evidence. If the origin remains uncertain, retain the competing interpretations and report the sensitivity of the result.

## Reconstruct the input

Use half-open windows in seconds. Rest runs from 0 to 120 and task from 120 to 240. The faster task interval runs from 200 to 224. Repeat each four-second cycle below, recording a beat at the start of each listed interval. Heart rate in bpm is 60,000 divided by that interval in milliseconds, rounded to the nearest integer.

| Cycle | Intervals in ms | Underlying systolic pressure in mmHg |
| --- | --- | --- |
| Rest | 800, 820, 830, 780, 770 | 118, 120, 122, 124, 121 |
| Ordinary task | 660, 680, 680, 680, 660, 640 | 118, 120, 122, 124, 122, 120 |
| Faster task | 600, 580, 560, 555, 550, 570, 585 | 118, 120, 122, 124, 122, 120, 121 |

- Add 120 mmHg at 145.34 s, beat 188 counting from zero. The reading becomes 242. Its neighbors are 120 and 124, each 0.68 s away.
- Add 20 mmHg during the faster interval, beats 270 through 311. The underlying mean pressure remains 121. The expected task mean with this step is 121 + 20 × 42 / 186.
- The faster beats average 105 bpm. The other task beats average 90. The expected task mean is (42 × 105 + 144 × 90) / 186.
- Append one endpoint at 240 s with 91 bpm and 118 mmHg. It supports the last time interval and falls outside every sample mean.

## What was checked

We supplied in-memory beat series to the Finapres workflow. The local median absolute deviation detector used a 20 s window and threshold 3. Linear filling was limited to two seconds and three beats. The isolated pressure spike was the only filled point. We generated each full block and two 60 s bins, then exported samples, means in long and wide layouts, and an analysis manifest for each decision.

For each run, a separate calculation checked 674 channel observations, including the endpoints, against the specified input. It checked the original and analysis values, detector flags, fill anchors, region membership, sample use, support for time integration, settings and the agreement of both summary layouts. The original arrays remained unchanged.

The compact JSON contains 36 summary rows from those exports. Each row gives the window in seconds, number of samples, region exclusions, fills, mean, time-weighted mean and covered seconds. The flag indicates a sustained shift warning. Time means integrate straight lines between consecutive eligible observations. Excluding 24 seconds also removes the incoming 0.64-second interval. Pressure therefore has **95.36 s** of time support in the reviewed task.

Run `node --test tests/native.test.js` from the repository root to regenerate the inputs and independently check the expected arithmetic and warning pattern. This check uses the recorded desktop output and a separate calculation. Running the desktop detector itself requires SuperNova. The exercise tests one specified case. It does not evaluate file import, clinical validity, AI performance or reliability across devices.

[Back to Physiogazing](../README.md)
