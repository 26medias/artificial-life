# Can a body find its way back between grid points?

[Artificial Life](../README.md) · [Study 99 in the research log](README.md#99--can-an-animal-find-food-again-when-it-can-land-anywhere) · [Glossary of worlds and bodies](../GLOSSARY.md#worlds-and-bodies)

> On a grid a creature can step back onto exactly the same spot. On open ground a small disturbance can leave it nearby with a slightly different sensation. We ask how often it can keep two nutrients supplied when there are no fixed squares.

Every one of the **1,056 individuals** with the learned regulator found both nutrients on the disturbed plane. Yet both stores were above zero on just **7.80%** of movements in the second half of life. A stable sensory field helped a little. It raised the mean lower store from **2.43% to 2.76%** of capacity compared with moving the field independently of the nutrient sources before each reading.

[Design](wayfinding-design.md) · [Habitat](../alife/habitats/wayfinding.py) · [Trajectories and estimates](../results/wayfinding/) · [Spacing of visits](../results/wayfinding/visits.json)

![First visits approach 100 percent. The lower store stays low, with a larger benefit from stable sensory fields when movement is steady.](../results/wayfinding/wayfinding.png)

## Leave the grid

We took the [regulators trained on a grid](exploration.md) into a square and a cube. Each new body starts with a fresh 32-record memory and a different assignment of commands to movements. It can sense a local chemical mixture, its two reserves and the intake from its last movement. The planner links readings to the consequences of movements. The regulator can choose to try a random command. The body receives no coordinates, heading, source bearings or measurement of displacement.

Each command moves .75 units along an axis fixed for that individual. The axes rotate between individuals. Disturbed movement adds up to 1/16 of a unit independently per component. A source occupies a disc or ball of radius .5. Entering it at any point in a movement refills the corresponding store. Starting inside it earns nothing. Both stores lose 1/16 of capacity per movement and a body can still move with empty stores. An individual that feeds just once every sixteen moves on one nutrient has little time to spare.

The local mixture changes smoothly between samples on a fixed grid. In the comparison condition, translate the whole field by a fresh random offset before each observation. The sources stay put. Give both versions the same initial conditions and movement disturbances. A body choosing uniformly made exactly the same movements, followed the same path and received the same intakes under both sensory conditions.

## Stable readings help most with repeatable movements

Lower store and both supplied average over movements 385–768. Found both counts all individuals that encountered both nutrients by the end of 768 movements. Stable and translated columns give percentages of capacity. The change is stable minus translated in percentage points with a 95% interval. The final two columns use stable sensing.

| Body and movement | Stable | Translated | Change | Found both | Both supplied |
|---|---:|---:|---:|---:|---:|
| Plane, disturbed | 2.76 | 2.43 | +.34 [.24, .43] | 100% | 7.80% |
| Plane, steady | 7.44 | 2.36 | +5.08 [3.99, 6.09] | 96.02% | 13.89% |
| Volume, disturbed | 3.15 | 2.67 | +.48 [.35, .61] | 100% | 7.57% |
| Volume, steady | 6.06 | 2.66 | +3.39 [2.73, 4.05] | 100% | 11.45% |

These are changes across entire lives. Once actions diverge, so do memories and intake histories. A translation can affect both the route predictions and how the regulator uses them. Disturbances can make a route harder to record and harder to follow. The volume and plane differ in nutrient density as well as dimensionality.

## Did the learned timing transfer?

Use the original sensory field. Reassign the learner's sequence of decisions about whether to try a uniform command to another individual. Also use the planner alone, uniform movement alone or the best of seven fixed probabilities chosen separately on each fit's test outcomes. Each number is the mean lower store as a percentage of capacity.

| Setting | Learned | Reassigned | Planner | Uniform | Best fixed |
|---|---:|---:|---:|---:|---:|
| Plane, disturbed | 2.76 | 2.83 | 2.81 | 2.27 | 2.99 |
| Plane, steady | 7.44 | 7.09 | 3.40 | 2.30 | 7.69 |
| Volume, disturbed | 3.15 | 3.33 | 3.22 | 2.63 | 3.39 |
| Volume, steady | 6.06 | 4.97 | 9.95 | 2.69 | 10.01 |

The learned timing gained 4.36 percentage points on the distinct grid plane. Here its advantage over reassignment on a disturbed plane was **−.06 points [−.19, .08]**. In a disturbed volume it was −.18 [−.27, −.08]. On the steady volume it gained 1.08 [.39, 1.75] but using the planner on every movement did much better. Timing a random draw has little effect if all commands already have equal scores. In the last 96 moves on a disturbed plane the learner drew uniformly on 9.21% of decisions and departed from the planner's maximizing set on .73%.

## After a meal

We added this check [after seeing the first three follow-ups](wayfinding-design.md#exploratory-check-added-during-the-transfer-tests). For every intake on movements 385 through 704, look ahead to the next intake of either kind **separately**. The interval of fifteen movements matters because the store just filled still has some of that nutrient left. The two columns can overlap. A single meal can be followed by both kinds of intake in that time.

| Body and movement | Same within 15 | Other within 15 | Other within 64 | Mean wait for other, capped at 64 |
|---|---:|---:|---:|---:|
| Plane, grid | 99.27% | 83.76% | 85.22% | 12.17 |
| Plane, steady | 94.31% | 17.03% | 35.76% | 49.30 |
| Plane, disturbed | 74.86% | 18.40% | 64.40% | 41.38 |
| Volume, grid | 99.49% | 89.84% | 90.99% | 8.41 |
| Volume, steady | 69.77% | 40.50% | 73.04% | 31.10 |
| Volume, disturbed | 51.51% | 25.72% | 68.63% | 37.64 |

All individuals contributed at least one intake in this window. On the disturbed plane **99.15%** received both nutrients in the window, but just **18.40%** of all meals were followed by a different nutrient within fifteen steps. With the planner alone that rate was 18.41% and with uniform movements it was 23.01%.

We weight meals equally within a fit for these conditional estimates. Frequent feeders count more. The stores above give equal weight to starting individuals, including any that received nothing. This distinction matters on the steady plane. A group can have few alternating meals overall while some individuals repeatedly reach both nutrients. The earlier grid differs in movement, the sensory field and the contact rule. It provides context for the loss of performance. It cannot identify its cause.

A later [movement study](odometry-design.md) asks whether a body can learn to use a record of the distance and direction it has traveled since feeding.

## Replication

We used 96 new worlds per body and fit, with no further training. The primary comparison was stable minus translated sensing on the disturbed plane. The development fit gave −.156 points and was excluded. All eleven fresh differences were positive. In seed order 217102–217112, in percentage points, they were

```text
.526  .441  .597  .408  .050  .231  .375  .244  .268  .138  .449
```

The intervals use 32,768 paired resamples of complete fits, giving them equal weight. All secondary comparisons are exploratory. The [audit](../alife/analysis/wayfinding.py) replays the quantized geometry with every recorded movement and disturbance, checks path and bodily histories against the saved digests and verifies the matched random schedules.

Use the [repository environment](../README.md#reproduce), [encoders](../results/routes/), [fitted controllers and grid histories](../results/exploration/) and the archives above.

```bash
python -m unittest tests.test_wayfinding
python -m alife.experiments.wayfinding --out results/wayfinding --audit
python -m tools.inspect_visits --audit
python -m tools.plot_wayfinding
```

To repeat the trials on the original CUDA setup, replace `--audit` in the wayfinding command with `--device cuda --capture 4 --reproduce`.

---

**Related experiment** · [Can animals use their own footsteps to find the way back?](odometry.md)
