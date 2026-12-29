# Can the last movement distinguish places that feel alike?

[Artificial Life](../README.md) · [Study 95 in the research log](README.md#95--can-remembering-how-you-arrived-make-you-forget-where-you-are) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory)

> Two intersections can look identical. Remembering the road you took to get there might tell them apart. It might also make a familiar intersection seem new if you arrive from the other side.

Sometimes. In a network with four repeating textures, a body that remembered the last sensation and motor command reached the needed nutrient in **42.42%** of tests. Its twin using only the current sensation managed **26.11%**. But on a plane with distinct textures, that extra detail brought success down from **98.96% to 31.25%**. A body can remember the way it arrived so specifically that it no longer recognizes a place when it returns another way.

[Design](context-design.md) · [Sensory history](../alife/neural/context.py) · [Records](../results/context/) · [Estimates and individual fits](../results/context/summary.json)

![The extra context reduces mistaken matches but also leaves the body with fewer known movements at each record. Larger memories recover some useful routes.](../results/context/context.png)

## Same past, different ways to recognize a place

In the [first route study](routes.md), a body explored for 192 moves with two full stores. After we emptied one, it had six movements to replenish it. The body learned what followed each motor command at each sensory record. A supplied planner compared those paths using the new need. Repeating textures often caused the learner to recall a record that originated at a different site. [Inspect an example from that study](https://26medias.github.io/artificial-life/routes.html?textures=repeated).

Here the same twelve frozen encoders encounter fresh worlds. Every key includes the current local reading. We compare adding the preceding command, the preceding reading, both together (**arrival**), or the two preceding reading and command pairs. A delayed comparison includes one such pair from eight moves ago. The matcher normalizes each part and matches the concatenation at a cosine threshold of 0.96. An absent part contributes zeros. The body receives no site number, route or indication of whether it is right.

The memories have either 32 or 200 slots. The larger capacity prevents replacement across all 198 decisions. Each individual keeps learning. Increasing the number of key components changes how the similarity threshold works and increases storage per slot. Only slot count is controlled. Neither the history length nor the planner was learned.

## Reaching the needed nutrient

Each entry is the percentage of tests in which the planner refilled the empty store within six moves. Four means a supply of four textures assigned to sites with replacement. Distinct means a fresh texture draw at every site. The plane has four motor commands, the volume six and the directed network three.

| Body and textures | Slots | Current | + Command | + Reading | Arrival | Two pairs | Delayed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plane, four | 32 | 24.66 | 25.76 | 29.38 | 30.50 | 21.70 | 20.38 |
| Plane, four | 200 | 24.66 | 25.75 | 29.43 | 47.05 | 36.20 | 22.35 |
| Volume, four | 32 | 26.42 | 28.16 | 30.50 | 26.48 | 21.01 | 20.90 |
| Volume, four | 200 | 26.42 | 28.16 | 30.52 | 45.31 | 28.24 | 21.50 |
| Network, four | 32 | 26.11 | 27.96 | 35.43 | 42.42 | 28.43 | 25.02 |
| Network, four | 200 | 26.11 | 27.96 | 35.45 | 51.58 | 52.44 | 26.66 |
| Plane, distinct | 32 | 98.96 | 30.76 | 31.02 | 31.25 | 21.78 | 20.20 |
| Plane, distinct | 200 | 98.96 | 77.82 | 86.10 | 87.58 | 38.95 | 21.45 |

The primary effect was arrival minus current on the plane with four textures and 32 slots. It was **+5.84 percentage points** with a paired 95% interval of **[5.11, 6.61]**. The network gained 16.31 points [14.73, 18.05]. The volume gained 0.07 [−1.25, 1.37]. On the distinct plane the change was −67.71 [−68.68, −66.85]. Each difference uses unrounded estimates.

In the volume with four textures, the preceding reading alone worked better than the reading and command together at 32 slots. At 200 slots this ordering reversed. The delayed pair carries as many components as arrival but performs worse across the settings. It also has a longer period with no history at the start.

## The cost of avoiding mistakes

An observer knows where each key was first stored. At every exploration decision it counts a match to the same physical site, a match to another site or the opening of a record. A split is a new record created while a record originating at the current site still exists. All four percentages use **all exploration decisions** as the denominator. The split column is contained in the new column. The last column measures the share of commands with a known consequence at the first choice under a new need.

| Plane, 32 slots | Key | Same site | Other site | New | Split | Commands known |
|---|---|---:|---:|---:|---:|---:|
| Four | Current | 16.03% | 81.84% | 2.14% | 0.02% | 99.84% |
| Four | Arrival | 29.66% | 33.98% | 36.36% | 20.52% | 29.96% |
| Four | Two pairs | 8.47% | 4.99% | 86.54% | 57.89% | 3.79% |
| Distinct | Current | 85.77% | 1.26% | 12.97% | 0.12% | 84.15% |
| Distinct | Arrival | 32.88% | 0.02% | 67.09% | 41.56% | 9.82% |

On the distinct plane, more detail nearly eliminated matches to the wrong site. It also left the planner knowing the outcome of about one command in ten. When the body approaches a site by a different path, the record of a useful departure may be in another slot.

With four textures, arrival and 200 slots, the plane's wrong-site fraction **rose** from 33.98% to 39.89% relative to 32 slots. Yet known commands rose to 65.17% and success to 47.05%. A score that penalized only false matches would miss this gain.

## Does the planner use the links?

Keep the arrival key and 32 slots. The one-step control reads only predicted immediate intake. Rewiring changes the destination used for foresight and leaves those immediate predictions intact. Random movement ignores both.

| Setting | Plan | One step | Rewired | Random |
|---|---:|---:|---:|---:|
| Plane, four | 30.50% | 24.14% | 23.75% | 19.58% |
| Volume, four | 26.48% | 23.11% | 23.03% | 20.00% |
| Network, four | 42.42% | 31.90% | 31.40% | 23.67% |
| Plane, distinct | 31.25% | 23.26% | 23.60% | 19.58% |

## Replication

Use all twelve encoders in order 207101–207112. The primary differences in percentage points were

```text
7.81  3.71  8.20  4.30  5.86  6.45
6.84  6.05  5.27  5.08  4.30  6.25
```

Each setting uses 256 worlds per fit. Both needs share the exploratory path. Average the needs within each world and the worlds within each fit. Intervals use 32,768 paired whole-fit resamples and are pointwise. The other comparisons are exploratory. The [archive reader](../alife/experiments/context.py) checks matching exploration and random paths across memory choices. The [independent observer](../alife/analysis/routes.py) verifies the movement, intake, stores and directed choices from the recorded matches. We also regenerated every match and choice with the original GPU simulation. Both checks passed.

```bash
python -m unittest tests.test_context tests.test_routes
python -m alife.experiments.context --out results/context --audit
python -m alife.experiments.context --out results/context --device cuda --reproduce
python -m tools.plot_context
```

Use [the repository environment](../README.md#reproduce) with `results/routes` and `results/context` present. The [next experiment](forecast-choice.md) asks whether a body can choose how much history to use from the accuracy of its own sensory forecasts.

---

**Related experiment** · [Can an animal tell which kind of memory will help it navigate?](forecast-choice.md)
