# A rule that works in one lab can discard a real response in another

**Three simulated instruments · 48 constructed examples · No model calls**

Imagine a primary sensor that always goes from 121 to 141 mmHg. A second sensor reads **103 then 122**. Is the rise real? In a device with a constant bias, comparing the absolute levels can give the opposite answer from comparing the changes. Open **Lab transfer** in the [offline preview](../README.md#try-the-preview) to test this.

![Simulated lab comparison with the primary and second pressure readings for a single example](../assets/transfer.png)

## What changes between labs?

The primary values are the means of two 24-second windows in the [synthetic desktop experiment](native.md), immediately before and during the shift. The second sensor measures the simulated pressure with a fixed bias and an error in the change. The two points represent window means. No human recordings enter this exercise.

Each lab has five matched pairs. For each pair we give the second sensor the same constant bias and change error. In one example all 20 mmHg come from a primary sensor offset. In the other all 20 come from a genuine rise. Two further examples have a 10 mmHg rise and a 10 mmHg offset. Two lack a reading and two have failed quality checks. The expected decision for these last six is to defer.

| Method | A · calibrated | B · fixed biases | C · lower precision |
| --- | ---: | ---: | ---: |
| Compare levels within 2 mmHg | 16/16 | 8/16 | 9/16 |
| Compare changes within 2 mmHg | 16/16 | 16/16 | 10/16 |
| Compare changes within 5 mmHg | 16/16 | 16/16 | 14/16 |

**Lab A.** The second sensor starts at 121 mmHg with change errors up to 2 mmHg. Comparing its later level with 121 and 141 is equivalent to comparing its change with zero and 20. Both rules give exactly the same decisions at every allowed tolerance. Fitting on A cannot establish which rule will travel better.

**Lab B.** The starting level can shift by a constant bias. In B02 the second sensor starts 18 mmHg below the primary. It finishes at 122, close to the primary's initial 121. The fitted level rule would treat the primary change as an offset, losing a genuine rise. Comparing changes preserves the rise because the second sensor increased by 19 mmHg. Across this set the level rule would discard two genuine rises.

**Lab C.** The second sensor starts 3 mmHg higher with errors up to 5 mmHg. Compare C02 and C14. Both second sensors read 124 and then 139. In one example a real 20 mmHg rise combines with a −5 mmHg error. In the other, a 10 mmHg rise combines with a +5 mmHg error while the primary sensor also shifts by 10. C08 and C13 give a second indistinguishable pair. A deterministic rule using only the supplied observations must miss at least two labels. The wider tolerance gets 14 right but makes two unsupported claims on mixed cases. What additional calibration would distinguish them?

## Reproduce the comparison

Run `node benchmark.js` in the repository root. Inspect the [case generator and rules](../transfer.js) and [tests](../tests/transfer.test.js). Each decision requires two valid reference readings and exactly one target within the inclusive tolerance. The fit tries both methods at each integer tolerance from 0 to 9 mmHg using A only. Ties in total agreement favor fewer false exclusions, then fewer unsupported claims, then a smaller tolerance, then levels. This last convention selects the same rule as the fixed comparator.

Correct decisions include correct deferrals. False exclusions count genuine rises called offsets. Missed offsets include both incorrect attributions and deferrals on pure offsets. Unsupported claims count either pure attribution when deferral is expected. Total deferrals overlap other counts.

These are deliberately chosen counterexamples. The scores describe this construction only. Switching rules after seeing B or C is exploratory. The [proposed evaluation](protocol.md) requires new, independently prepared cases and a prediction locked before seeing its outcome.

[Return to Physiogazing](../README.md)
