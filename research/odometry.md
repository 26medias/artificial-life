# Can a body learn to use its own movement to find its way back?

[Artificial Life](../README.md) · [Study 100 in the research log](README.md#100--can-animals-use-their-own-footsteps-to-find-the-way-back) · [Glossary of senses](../GLOSSARY.md#senses)

> A creature measures its own movement with a little error. It can add the movements since each meal to estimate how far it has traveled in each direction. We supply that running total and let a network learn what to do with it.

**Movement memory helped every follow-up controller on the plane.** When the body could compare its commands with the displacement since each meal, its lower nutrient store averaged **17.67%** of capacity. Erasing just the two directions reduced it to **4.43%**. But in nine of eleven fits the body typically moved *away* from the endpoint of its last meal of the scarcer nutrient.

[Design and development](odometry-design.md) · [Training curves and parameters](../results/odometry/policies/) · [All trajectories](../results/odometry/evaluation/)

![The development controller and two follow-ups had high reserves on a plane. Most follow-ups kept much less. Removing projections onto displacement hurt all eleven on the plane.](../results/odometry/odometry.png)

## What the body can learn

In a [previous transfer](wayfinding.md), reaching both nutrients once was easy. The difficult part was eating again before a reserve ran out. We gave the organism a new receptor. It senses how far it just moved, with noise in each component. It has stable sensing axes and no coordinates, world dimensions or source bearings.

A newborn starts without a map of its own motor. Each life has a new orientation of the motor axes and a random order of the commands. The body updates a private mean displacement for the command just tried. It also adds up measured movements since the last receipt of each nutrient. An intake resets only the corresponding record. Each record starts at the endpoint of the movement during which a contact occurred. That can differ from the source center and the actual contact point.

A [neural scorer](../alife/neural/odometry.py) considers each available command. The inputs include its measured effect, its projection onto the preceding movement and its projection onto each accumulated displacement. We supply this representation. The scorer learns whether to continue, turn back or do something else. No part of the objective refers to direction, navigation, alternating meals or revisits.

A [regulator](../alife/neural/regulation.py) uses three recent frames and the previous concentrations of four internal signals. The frame includes a five-number encoding of the local chemical mixture, the two stores, intake pulses, whether each nutrient has been experienced and two bounded record lengths. The motor and value networks use the frame and updated concentrations. Neural output controls release. The concentration dynamics include passive decay and inhibition.

## Training and test

Train only on disturbed two-dimensional ground. The training signal is .1 times the lower store after each movement. The [actor and critic](../alife/learning/odometry.py) train across 600 batches of 192 fresh lives of 192 movements each. The [sensory encoders](routes.md) are already fitted and frozen. Movement calibration and displacement records are private to an individual. There is no selection, inheritance, death or individual weight update here.

Both the training surface and test spaces repeat. The plane is 5 × 5 with four commands. The volume is 3 × 3 × 3 with six. Each movement is .75 units plus an independent disturbance of up to 1/16 per component. A steady condition omits that disturbance. The separate measurement error is normally .02 standard deviation per component. Entering a source of radius .5 replenishes one store. Staying inside gives no further intake. Both stores lose 1/16 of capacity per movement.

For each body and fit run 96 new individuals for 768 movements. Use the same initial worlds, wiring and random draws for every intervention. When we erase directions we set **only** the projections onto accumulated displacements to zero. The calibration, lengths, previous movement, chemistry and intake signals stay available. Once the body takes a different path it can experience different contacts. These tests measure that whole change in life history.

## A strong development run

Each entry below is the mean lower store as a percentage of capacity over movements 385–768 on disturbed ground. The differences are in percentage points. We report seed order so a successful fit cannot conceal the others.

| Fit | Plane | Erased | Difference | Volume | Erased | Difference | Reversed in volume |
|---|---:|---:|---:|---:|---:|---:|---:|
| 227101, development | 61.86 | 5.32 | 56.53 | 50.86 | 3.36 | 47.50 | 4.00 |
| 227102 | 11.58 | 3.84 | 7.74 | 3.43 | 3.35 | 0.08 | 18.70 |
| 227103 | 10.24 | 6.54 | 3.70 | 2.76 | 3.25 | −0.49 | 5.23 |
| 227104 | 6.22 | 3.76 | 2.46 | 3.99 | 3.27 | 0.72 | 3.27 |
| 227105 | 11.59 | 3.04 | 8.55 | 3.33 | 3.61 | −0.28 | 38.09 |
| 227106 | 11.96 | 4.33 | 7.63 | 3.66 | 3.44 | 0.22 | 4.37 |
| 227107 | 8.52 | 4.50 | 4.02 | 3.15 | 3.37 | −0.22 | 31.39 |
| 227108 | 7.21 | 3.23 | 3.98 | 3.79 | 3.31 | 0.48 | 20.60 |
| 227109 | 6.90 | 3.81 | 3.09 | 3.38 | 3.46 | −0.08 | 38.24 |
| 227110 | 48.12 | 4.58 | 43.54 | 11.90 | 3.14 | 8.76 | 2.95 |
| 227111 | 10.94 | 5.13 | 5.82 | 3.83 | 3.18 | 0.65 | 30.57 |
| 227112 | 61.10 | 6.02 | 55.08 | 31.36 | 3.85 | 27.51 | 3.31 |

The primary comparison excludes 227101. The mean improvement on the disturbed plane was **13.24 points** [4.72, 24.73]. The median was 5.82 points. Two large improvements contributed most of the mean. In the disturbed volume the improvement was 3.40 [0.03, 8.54] with seven positive fits.

Reversing the two projections hurt all eleven on the disturbed plane. It **improved** the mean lower store in the volume from 6.78% to 17.88%. The interval for reversed minus intact was wide, −0.47 to 21.81 points. In four fits the reversed version topped 30%. It did poorly on the two strongest unmodified controllers. Training did not establish a single direction of travel that works equally well in both spaces.

## First contact and later feeding

Every intact, erased and uniform mover found both nutrients in both disturbed spaces. They differed in how often they could reach one nutrient soon after the other and how much they retained.

| Body and policy | Lower store | Both stores positive | Other nutrient within 15 moves |
|---|---:|---:|---:|
| Plane, intact | 17.67% | 34.82% | 60.11% |
| Plane, erased | 4.43% | 12.28% | 33.67% |
| Plane, reversed | 3.77% | 9.30% | 21.56% |
| Plane, uniform | 2.44% | 7.03% | 23.79% |
| Volume, intact | 6.78% | 13.70% | 35.68% |
| Volume, erased | 3.39% | 8.63% | 28.84% |
| Volume, reversed | 17.88% | 30.25% | 54.02% |
| Volume, uniform | 2.64% | 6.65% | 24.75% |

The first two columns use every late movement. The last uses nutrient receipts with a full 64-move observation window in the second half. We give eligible receipts equal weight within a fit. Among reversed movers, 66.48% on the plane and 98.20% in the volume found both nutrients during the entire test. A high conditional rate can coexist with individuals that never find both.

## Which signals mattered?

The values are the lower store as a percentage of capacity, with one intervention at a time. The volume also changes source density and the number of commands.

| Available information | Disturbed plane | Steady plane | Disturbed volume | Steady volume |
|---|---:|---:|---:|---:|
| All | 17.67 | 18.98 | 6.78 | 9.08 |
| Erase directions | 4.43 | 4.36 | 3.39 | 3.37 |
| Reverse directions | 3.77 | 4.89 | 17.88 | 18.98 |
| No measured movement | 1.74 | 1.70 | 2.54 | 2.46 |
| Zero concentrations at readout | 11.64 | 11.73 | 5.58 | 6.34 |
| Show both reserves as half full | 11.95 | 12.30 | 6.62 | 7.90 |
| Zero local chemical code | 18.08 | 18.86 | 6.93 | 8.80 |
| Exact movement readings | 17.91 | 19.36 | 7.07 | 8.69 |
| Movement error .12 | 12.35 | 13.01 | 4.46 | 5.65 |
| Uniform commands | 2.44 | 2.48 | 2.64 | 2.60 |

Removing measured motion also removes the body's ability to calibrate the motor. Silencing the concentrations at readout reduced the lower store on the disturbed plane by 6.03 points [2.29, 11.57]. The corresponding loss in the volume was 1.20 points [0.34, 2.45]. That reverses the impression from the development controller alone, which did better in the volume without those signals. Removing chemistry had little effect here. We cannot infer that chemistry is generally unhelpful from a terrain where the field repeats and offers no direct source measurement.

## Heading after a meal

Why did reversing direction help several bodies in the volume? After seeing the first four follow-ups, we [specified a further analysis](odometry-design.md#exploratory-analysis-after-the-first-four-follow-ups) of the recorded commands. The organism never received these measurements.

For the nutrient in shorter supply before a movement, compare the intended command with two references. The first points back toward the endpoint of the previous movement that delivered that nutrient. We integrate the actual path without wrapping. The second points to the closest copy of its source center in the periodic field. A cosine of +1 points directly toward a reference and −1 directly away. We require unequal reserves, a previous meal of that nutrient and two nonzero directions. The last columns restrict attention to movements where the two references make an angle greater than 90°.

| Disturbed body and policy | Eligible | References disagree | Endpoint | Center | Endpoint when opposed | Center when opposed |
|---|---:|---:|---:|---:|---:|---:|
| Plane, intact | 76.6% | 50.2% | −.470 | .193 | −.529 | .382 |
| Plane, erased | 62.6% | 51.6% | −.173 | .032 | −.190 | .129 |
| Plane, reversed | 39.5% | 17.3% | .097 | .146 | .266 | −.305 |
| Plane, uniform | 52.4% | 48.9% | .001 | .000 | .002 | −.002 |
| Volume, intact | 57.4% | 47.0% | −.372 | .040 | −.367 | .166 |
| Volume, erased | 50.0% | 50.0% | −.149 | .001 | −.149 | .074 |
| Volume, reversed | 65.0% | 23.7% | .201 | .200 | .211 | −.136 |
| Volume, uniform | 43.8% | 49.0% | .002 | −.003 | .001 | −.003 |

Nine follow-up fits had a negative mean endpoint cosine on the disturbed plane. The two strongest had .041 and .811. Development had .820. In the volume the reversed policy tended to move back toward the earlier endpoint. It also changed which choices were eligible. These [properties of trajectories](../results/odometry/evaluation/heading.json) can change with the distribution of movements. They leave open how the network represents a place. On the steady plane fit 227108 had no eligible opposed directions under reversal, so that conditional aggregate is undefined.

Traveling away from one copy can lead to another. A [separate experiment](tiles.md) tests what happens if most copies stop supplying nutrients after a life is already in progress.

## Reproduce

All summaries give the eleven follow-up fits equal weight. The [protocol](odometry-design.md) specifies the one primary comparison. Intervals are descriptive pointwise 95% limits from 32,768 whole-fit resamples using seed 827201 for the [planned statistics](../results/odometry/evaluation/summary.json) and 827202 for headings.

The [CPU audit](../alife/analysis/odometry.py) reconstructs contacts from the calibrated movements, starts and disturbances. It also checks synchronization up to the first point where an accumulated displacement can affect an action. The motor tests check rotation, command permutation and the reset of one nutrient record independently of the other.

```bash
python -m unittest tests.test_odometry
python -m alife.experiments.odometry --out results/odometry/policies --audit
python -m alife.experiments.evaluate_odometry --out results/odometry/evaluation --audit
python -m tools.inspect_heading --audit
python -m tools.plot_odometry
```

For a fresh run with the published sensory models use the following commands.

```bash
p=runs/odometry
python -m alife.experiments.odometry --out "$p/policies" --device cuda --graph
python -m alife.experiments.evaluate_odometry --out "$p/evaluation" --policies "$p/policies" --device cuda --capture 4
python -m tools.inspect_heading --root "$p/evaluation"
python -m tools.plot_odometry --root "$p"
```

We repeated all twelve fits and test runs on the original RTX 3080. For exact replay use `p=results/odometry` and add `--reproduce` to the two experiment commands. A different device or software stack can change random draws and fitted weights.

---

**Related experiment** · [Did the animal go back to the same meal?](tiles.md)
