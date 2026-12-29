# Can an inherited circuit change what an organism learns from the same outcome?

[Artificial Life](../README.md) · [Study 92 in the research log](README.md#92--can-internal-signals-change-the-lesson-learned-from-a-meal) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory)

> Imagine that a small meal after a long hungry spell teaches a stronger lesson than the same meal when full. Here inherited connections let changes in an animal’s internal signals alter how strongly it learns from the consequences of a movement.

**It often changed the learning signal. A benefit to the family was harder to find.** With alternating food supply and a slow regulator, the inherited circuit altered 95.31% of eligible updates. In fresh competitions the extra margin associated with having expressed the circuit during evolution was **−0.070 living bodies** with a 95% interval of **[−0.504, 0.367]**.

[Design](revaluation-design.md) · [Reinforcement circuit](../alife/neural/valuation.py) · [Experiment](../alife/experiments/revaluation.py) · [Histories and estimates](../results/revaluation/)

![The matrix changes feedback in the source population. Family margins in new competitions and the comparison between the two histories have broad intervals.](../results/revaluation/revaluation.png)

## How internal signals change reinforcement

In [the earlier populations](valuation.md) an inherited set of three weights determined how a private motor learner valued changes in energy and integrity and the amount paid out to a child. A body retained those weights for life. Its learned preferences could change.

Here six more inherited numbers connect changes in two internal concentrations to the three weights. The concentrations respond to recent sensations. When the body acts, the change in concentrations since the previous action can raise or lower the weights. When the consequence arrives a step later, the learner uses those same weights on the physical changes. A change in weights alone earns nothing. The connection has no direct path to the motor.

We supplied this wiring, the trained controller, the rule for adjusting motor preferences and the [population life cycle](brood.md). All inherited coefficients started at zero and mutated at birth. The new connections could affect learning in one population and remained silent in another. In both, descendants could inherit changes in the three fixed coefficients and began with no parental memories. The body had no access to the food renewal schedule.

## What happened during evolution?

Twelve anchored founders could produce offspring at their own expense in a world with 24 places. In cyclic worlds the replenishment rate switched between .30 and .50 every 16 decisions. In steady worlds it stayed at .40. Each world had its own starting phase. The immediate regulator used a learned output directly. The latent one also had passive accumulation and inhibition.

For each experienced update we calculated the amount by which the new circuit changed feedback, holding the actual transition fixed. We counted differences above .000001 in absolute value. The table gives the frequency and mean absolute size over all eligible transitions in the active populations. Neither measure includes the first action or outcomes after death. Both measures were zero in the silent populations.

| Regulation and supply | Updates changed | Mean absolute change | Births, active / silent | Occupied worlds, active / silent |
|---|---:|---:|---:|---:|
| Latent, cyclic | 95.31% | .0523 | 1,353 / 1,347 | 994 / 993 |
| Latent, steady | 63.53% | .0401 | 1,290 / 1,290 | 1,001 / 1,001 |
| Immediate, cyclic | 95.47% | .1746 | 1,164 / 1,160 | 966 / 959 |
| Immediate, steady | 76.96% | .1573 | 1,117 / 1,117 | 971 / 977 |

Births are per starting world over 2,048 decisions. Occupancy counts worlds with living members at the end, out of 1,024 per condition. There were 16 fits of each controller and 64 worlds per fit. Many small changes in reinforcement could leave the next command unchanged. We tested the consequences separately.

## Compete on fresh ground

Draw two donors with replacement from each occupied world. For each donor, start six founders with its complete genome and six with the same genome except that the six new connections are zero. Give complete genomes access to their connections in the contest **even if their ancestors never expressed them**. This tests how much a new connection can do simply by varying. Use both assignments to the starting positions and stop mutation. Every family can learn and reproduce. Count living bodies after 512 decisions, long past the maximum founder lifespan of 192.

Each margin subtracts the count for the family with the connections removed. The final column then subtracts the margin of the previously silent group. Positive differences favor the combination that evolved with the circuit active.

| Regulation and supply | Active in source | Silent in source | Difference, 95% interval |
|---|---:|---:|---:|
| Latent, cyclic | +.005 | +.075 | −.070 [−.504, .367] |
| Latent, steady | +.166 | −.370 | +.536 [−.249, 1.257] |
| Immediate, cyclic | +.266 | −.095 | +.360 [−.131, .839] |
| Immediate, steady | −.060 | −.443 | +.383 [−.089, .805] |

In the planned first row, the two intervals for the margins separately were [−.275, .291] and [−.329, .517]. The difference was positive in seven of sixteen fits. Changing cyclic to steady renewal gave no clear pattern. The difference between cyclic and steady effects was −.605 [−1.436, .175] with latent regulation and −.023 [−.576, .509] with immediate regulation.

| Fit | Planned difference | Fit | Planned difference | Fit | Planned difference | Fit | Planned difference |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 187117 | +1.084 | 187121 | +.066 | 187125 | +.727 | 187129 | −.765 |
| 187118 | +1.177 | 187122 | −.692 | 187126 | +.162 | 187130 | −.137 |
| 187119 | −1.583 | 187123 | −1.020 | 187127 | +.549 | 187131 | −.089 |
| 187120 | +1.512 | 187124 | −.032 | 187128 | −.781 | 187132 | −1.294 |

A near tie on average hides many losses. On alternating ground with the latent regulator and a previously active circuit, 32.55% of contests ended with only the complete family present and 33.40% with only its rival. Both were present in 33.52% and both disappeared in .53%. The complete family had 3.03 fewer births and 3.04 fewer deaths on average.

The signal changed on experienced transitions, but neither that frequency nor a large coefficient establishes that selection favored using the circuit. Neutral variation can also influence feedback when expressed. Changing the learning rule can change the genetic background and which donors survive. The competition tests surviving combinations starting at equal frequencies. It leaves rare variants and invasion open.

## Reproduce

Use the [repository environment](../README.md#reproduce), [source controllers](../results/valuation/policies/) and [trial records](../results/revaluation/). The audit checks histories, changes in the inherited means, donor counts and family balances. The CUDA run repeats evolution and both assignments of the fresh competition. All source worlds contribute to the population results. Only occupied source worlds supply donors. Keep all contests, including double extinctions. Average assignments and donors within each source world, then eligible worlds and fits. The intervals resample the sixteen whole fitted pairs 32,768 times and are pointwise.

```bash
python -m unittest tests.test_revaluation
python -m alife.experiments.revaluation --out results/revaluation --audit
python -m alife.experiments.revaluation --out results/revaluation --device cuda --capture 4 --reproduce
python -m tools.plot_revaluation
```

---

**Related experiment** · [Can a family benefit from the way its ancestors valued a meal?](lineage-test.md)
