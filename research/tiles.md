# When a creature eats again, does it return to the same place?

[Artificial Life](../README.md) · [Study 102 in the research log](README.md#102--did-the-animal-go-back-to-the-same-meal) · [Glossary of experiments](../GLOSSARY.md#experiments)

> Picture an orchard repeated in all directions. Finding an apple tree again might mean you found the way back, or simply passed the next tree. We can mark the physical source of each meal without showing those marks to the animal.

**Most of these trained controllers relied on finding another copy.** On the plane, 82.79% of return meals came from a different physical copy of the same nutrient. At the end of a matched test, the lower store averaged **17.28%** of capacity when all copies still supplied food and **4.53%** when only the nearest remained. One of the eleven follow-up controllers repeatedly used exactly the same two sources.

[Design](tiles-design.md) · [All trajectories](../results/tiles/) · [Summary by fit](../results/tiles/summary.json)

## Where the paths split

![Three simulated bodies follow their old paths or diverge after losing access to repeated sources. One keeps crossing the plane. One visits nearby copies. One stays near the same two sources.](../results/tiles/paths.png)

These are top views of the first individual in three fits chosen after examining the aggregate results. Each column shows 32 movements from the same starting point in two futures. The zoom varies by column. The thin black line follows the actual path. A hollow blue circle marks the point where we copied the life. The cross marks the final position.

At left, a long path intercepted several copies of both nutrients. With just one source of each kind the same individual missed all of them. In the middle, a body stayed close to its starting point but kept using different copies of the orange source. It still found the green source when we removed the copies. On the right, the individual reached the same two sources in either world. Its path stayed identical.

This question arose from [an analysis of heading](odometry.md). Most controllers in that study tended to travel **away** from the endpoint where the scarcer nutrient last entered the body. How could that help? A world that wraps around can also be viewed as open ground with a repeating pattern of identical sources. The tests here use fresh worlds and the previously fitted brains.

## One history, three futures

Let the body move 384 times in the repeating landscape. Copy everything, including its private calibration, sensory history, movement records and reserves. Continue each branch for 96 movements.

- Leave every copy in place.
- Keep only the nearest source of each kind as of the fork.
- Keep only the source that most recently supplied each nutrient. If a body had never received that nutrient, keep the nearest.

A retained source stays fixed. The body can take another meal by leaving and entering it again. A removed copy offers no intake. Local chemistry continues repeating as before. The field, motion noise, sensor errors and random draws match across branches. The organism has no coordinates, tile count, wall signal or warning of the change. A command must match through the first missed intake, including the movement that causes it. All branches passed that check.

We measured the lower of two stores over movements 417–480, after allowing 32 movements for previously acquired reserves to run out. All 1,056 starting individuals per body and condition count, even if neither store is positive. Every intake replenishes one store. The body uses 1/16 of both per movement and can keep moving at zero.

## What depended on the extra supplies?

![For most fits, limiting the world to two fixed sources removes almost all late intake. The effect is larger on the plane than in the volume.](../results/tiles/tiles.png)

The primary difference on the disturbed plane was **12.76 percentage points** [8.28, 19.88]. The effect was positive in every fit. In these same histories the percentage of decisions with both stores positive went from 34.17% to 7.32% over movements 417–448 and from 34.48% to 7.05% over movements 449–480.

| Body and supply | Lower store, moves 385–416 | 417–448 | 449–480 | Found both after fork | Meals per body after fork |
|---|---:|---:|---:|---:|---:|
| Plane, repeated | 17.57% | 17.09% | 17.48% | 95.83% | 9.54 |
| Plane, nearest | 8.51% | 4.57% | 4.48% | 13.45% | 2.88 |
| Plane, last used | 7.40% | 5.26% | 5.22% | 9.19% | 2.86 |
| Volume, repeated | 6.56% | 6.61% | 6.47% | 76.04% | 6.00 |
| Volume, nearest | 3.06% | 1.89% | 1.86% | 6.53% | 1.73 |
| Volume, last used | 3.37% | 2.89% | 2.99% | 7.77% | 2.25 |

| Body and retained supply | Missed at least one intake | Commands changed | Both stores positive in each successive 32-move interval |
|---|---:|---:|---|
| Plane, nearest | 92.42% | 28.47% | 17.57%, 7.32%, 7.05% |
| Plane, last used | 90.91% | 29.38% | 14.71%, 8.28%, 8.24% |
| Volume, nearest | 91.19% | 29.92% | 6.16%, 2.89%, 2.70% |
| Volume, last used | 87.78% | 28.06% | 6.12%, 4.44%, 4.40% |

The repeated branches had both stores positive on 34.64%, 34.17% and 34.48% of movements on the plane and 13.47%, 13.28% and 12.63% in the volume. Keeping only the last-used sources reduced the late lower store by 12.04 points [6.85, 19.74] on the plane and 3.61 [2.65, 5.10] in the volume. With the nearest sources the volume lost 4.67 points [2.86, 7.15].

## Different ways to feed

Count a return whenever a body receives a nutrient it has encountered before. Identify the supplying site in unwrapped space and compare it to the previous site for that nutrient. This includes cases where the previous meal occurred before the fork. In the repeating branch, 82.79% of returns on the plane and 80.03% in the volume came from a different copy. We weight meals equally within a fit and fits equally in the comparison.

Nine plane fits changed copies on **89.56% to 98.27%** of returns. All nine had zero mean lower store over the final 64 movements with the nearest sources alone. The other two tell different stories.

- **227110** changed copies on 43.22% of returns. The lower store fell from 45.87% to 0.83% with the nearest sources and to zero with the last-used sources.
- **227112** changed copies on none of its 2,286 qualifying returns. Its lower store was 57.64% with all copies and also 57.64% with the last-used ones. Keeping the nearest left 48.97%. The closest source to the body at the fork can differ from the one it has used before.

Development fit 227101 also had zero copy changes on the plane. It was unusually good at revisiting the same locations. We excluded that fit from every follow-up estimate.

## Could any movement lose just as much?

Change the movement policy from birth. Erase or reverse only the projections of calibrated commands onto the private displacement records, or choose movements uniformly. Run the same three branches within each condition. The starting worlds match across policies but their states can differ by the time we limit supply.

| Movement | Plane, all | Plane, nearest | Plane loss in points | Volume, all | Volume, nearest | Volume loss in points |
|---|---:|---:|---:|---:|---:|---:|
| Intact | 17.28% | 4.53% | 12.76 | 6.54% | 1.87% | 4.67 |
| Erased | 4.21% | 0.22% | 3.99 | 3.52% | 0.06% | 3.46 |
| Reversed | 4.20% | 2.42% | 1.78 | 17.83% | 14.94% | 2.89 |
| Uniform | 2.25% | 0.23% | 2.02 | 2.68% | 0.04% | 2.65 |

Uniform movement also lost intake. The complete uniform histories agreed in all three branches on every command. On the plane the loss under the intact policy exceeded that under erased directions by **8.77 points** [4.32, 15.99]. In the volume the difference was 1.21 [−0.50, 3.55]. Reversal was especially useful in the volume, where even the restricted branch outperformed the unmodified policy on repeating terrain.

These are whole-history comparisons. A policy that feeds more effectively in the first place has more to lose. Restricting supply changes resource density as well as the value of traveling far. A trajectory can exploit repetition without representing the layout. The [next experiment](homing.md) changes supply during training and tests the same starting weights in fresh worlds.

## Reproduce

We used 96 new worlds per fit and body with the seeds in the [design](tiles-design.md). The eleven starts 227102–227112 contribute equally. Intervals use 32,768 paired whole-fit resamples with seed 847201. Secondary measures and the examples are exploratory.

The [CPU audit](../alife/analysis/tiles.py) reconstructs the unwrapped positions from each motor and disturbance, computes the closest approach along every movement, identifies every receipt and checks the reserves. The [habitat](../alife/habitats/tiles.py) uses a different contact calculation. All twelve evaluations reproduced on the original CUDA device.

```bash
python -m unittest tests.test_tiles
python -m alife.experiments.tiles --out results/tiles --audit
python -m tools.plot_tiles
python -m alife.experiments.tiles --device cuda --capture 4 --out results/tiles --reproduce
```

Omit `--reproduce` and use `--out runs/tiles` to write a separate run. Use [the published motor policies](../results/odometry/policies/) or follow [the training procedure](odometry.md#reproduce).

---

**Related experiment** · [What if there’s only one place to get each food?](homing.md)
