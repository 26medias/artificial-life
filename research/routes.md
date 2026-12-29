# Can an organism learn routes before it needs them?

[Artificial Life](../README.md) · [Study 94 in the research log](README.md#94--can-an-animal-learn-a-route-before-it-gets-hungry) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory)

> Imagine exploring a town before you know whether you’ll need food or water. This agent can record which moves connect one local sensation to another. When a need appears, a planner we built can use those private records to look for a route.

Yes, when local sensations distinguish places. On a 5 × 5 plane, a body that explored with full stores found the newly needed nutrient within six moves in **98.86%** of tests. Its twin with the same experience and only one move of foresight succeeded in **50.85%**. The difference fell from **48.01 to 1.07 percentage points** when just four textures covered the plane.

[Design before fitting](routes-design.md) · [Reusable memory](../FRAMEWORK.md#learn-routes-from-sensory-changes) · [Individual paths and fitted encoders](../results/routes/) · [Estimates by fit](../results/routes/summary.json)

![With distinctive textures, the planner pulls ahead of the one-step controller on the second move. With four textures the planner often uses a memory formed at a different site.](../results/routes/routes.png)

### Inspect one decision

In [world 9 of the first fit](https://26medias.github.io/artificial-life/routes.html), the body stands at site 17. It picks motor 4 to reach nutrient A in three moves. [Empty store B instead](https://26medias.github.io/artificial-life/routes.html?need=1) and it takes a different first step, refilling in two moves. [Repeat four textures](https://26medias.github.io/artificial-life/routes.html?textures=repeated) and the same body at site 17 recalls a record from site 6. It misses A.

The inspector opens this example to show both success and error. It contains all 256 worlds for each body from [the first fit](../results/routes/207101.json.gz). An [independent reader](../docs/route-book.js) reconstructs the private links and command values from the stored choices and sensory matches. The physical layout and the placement of the memory records on it are observer information. A dashed path is one possible explanation for the score, and later choices may change it.

## A body can value an old experience in a new way

Start a body with both stores full. Give it a noisy twelve-channel reading of the material in contact with its body, the previous intake of two substances and its two store levels. Each movement takes it to a new reading. It learns which readings follow each motor command and how much of each substance it absorbs. Even with full stores it can sense intake. It chooses at random while exploring.

After 192 moves, branch this life. Empty one of its stores in one copy and the other store in a second copy. From this point on, a unit of the newly needed nutrient is worth one. The other nutrient is worth zero. Each copy has six movements to enter the needed site, including if it starts there.

**Supplied** · A 32-entry memory, cosine matching, a rule for recording transitions, a value for each intake determined by current need, six rounds of planning and a uniform draw among tied commands. The planner looks for the highest single discounted intake in its records. It replans after each move. There is no mortality, search cost or reward for taking a shortest path.

**Trained before life** · A five-dimensional encoder learned to denoise unrelated mixtures. Mean squared reconstruction error was 0.00071 on unseen mixtures versus 0.00123 for the noisy reading itself. The fitting data contained no actions or nutrients. This comparison does not isolate a benefit of training over using raw sensations for recognition.

**Learned during life** · The private sensory records, their links and their consequences. Each individual has its own randomly permuted motors. The learner never receives the coordinates, the layout, the sites of the nutrients or the distance to either one. It has no inherited map. There is no selection in this experiment.

## Is remembering what follows a move useful?

Each control starts with the same past. The one-step controller consults the immediate intake predictions alone. Rewiring shifts each destination to the next occupied record while planning, preserving every immediate prediction. Random choices ignore the predictions. Each branch keeps recording what happens.

| Body | Textures | Plan | One step | Rewired | Random | Plan minus one step in points [95% interval] |
|---|---|---:|---:|---:|---:|---:|
| Plane | Distinct | 98.86% | 50.85% | 45.44% | 20.04% | +48.01 [46.91, 49.10] |
| Volume | Distinct | 99.45% | 58.82% | 54.59% | 18.75% | +40.62 [39.36, 41.70] |
| Network | Distinct | 99.28% | 52.02% | 52.60% | 23.05% | +47.27 [45.90, 48.58] |
| Plane | Four | 25.33% | 24.25% | 23.62% | 20.04% | +1.07 [0.47, 1.71] |
| Volume | Four | 24.56% | 24.10% | 23.67% | 18.75% | +0.46 [−0.37, 1.24] |
| Network | Four | 26.04% | 25.81% | 24.59% | 23.05% | +0.23 [−0.44, 0.88] |

The three movement systems use four commands on a periodic plane, six in a periodic 3 × 3 × 3 volume and three on a directed network of 24 sites. Both spatial bodies move between lattice sites. Each texture in the distinct condition is drawn separately, so very similar mixtures can still occur by chance.

On the distinct plane, the two controllers find the nutrient on their **first** move in 13.02% and 13.54% of cases. After four moves these numbers reach 94.17% and 39.97%. Preserving the one-step predictions while changing where the links lead removes most of the benefit. This helps separate useful knowledge of the transitions from simply remembering the last bite.

## Where the first choice leads

A separate observer knows the physical connections. It can ask whether the first command reduces the true distance to the target, restricting this comparison to starts at least two moves away. That restriction keeps 80.21%, 73.21% and 84.80% of plane, volume and network tests. It excludes immediate access to the nutrient.

| Body | First move on a shortest route, distinct | Same measure, four textures | Changed first move with need, distinct | Same measure, four textures |
|---|---:|---:|---:|---:|
| Plane | 87.40% vs 44.99% | 45.47% vs 44.78% | 64.62% | 42.87% |
| Volume | 83.28% vs 39.31% | 39.14% vs 38.94% | 69.53% | 57.10% |
| Network | 90.24% vs 49.24% | 49.77% vs 49.06% | 57.32% | 32.75% |

The pairs compare planning with one step. The last two columns use all worlds and the planner alone, changing which store empties while holding sensory noise and the tie-breaking draws fixed. A different first command can still be a mistake.

## Why the repeated textures matter

At each exploration reading, an observer records where the currently matched key was first stored. With independent textures, **1.37% to 1.39% of all readings** reuse a key from a different site. With four textures, **81.68% to 83.26%** do. In the latter condition about 4.1 slots out of 32 are occupied at the end. The learner can overwrite the route from one place with a route from another while plenty of memory remains free.

The world, exploratory choices and intake history match exactly across the texture change. A useful next test is to let the body distinguish otherwise similar readings by how it arrived. The challenge is to recognize a place even when the body takes a different route back.

## Replication and audit

Each of 12 independent fits has 256 worlds per body, each with two needs, two texture conditions and four controllers. Average needs within worlds, then worlds within fits. The intervals resample whole paired fits 32,768 times and are pointwise. The distinct plane comparison was primary. Its effects in percentage points, in seed order 207101–207112, were

```text
48.24  45.12  46.09  45.70  48.44  49.22
50.39  46.48  50.98  46.29  48.63  50.59
```

All fits count. Development included a small smoke test with the first encoder. These are replications of one protocol across draws of the materials and worlds. They do not establish transfer to large, changing or continuous environments.

The [independent observer](../alife/analysis/routes.py) reconstructs movement, intake, stores and memory links from the records. It checks each directed choice with integer path lengths, without the controller's discounted scoring function. It checks legal memory updates given the recorded match. The numerical sensor and match themselves require regenerating the simulation. We ran both the CPU audit and the full repeat with CPU fitting and CUDA simulation. They reproduced the archives and estimates exactly.

```bash
python -m unittest tests.test_routes
python -m alife.experiments.routes --out results/routes --audit
python -m alife.experiments.routes --out results/routes --device cuda --reproduce
python -m tools.plot_routes
```

Use the [installation instructions](../README.md#reproduce) with the matching CUDA build for the repeat, and `requirements-figures.txt` for the figure. For a fresh CPU run in `runs/routes` omit the options. Different devices can change decisions near a matching threshold.

[Habitat and receptors](../alife/habitats/routes.py) · [Denoising fit](../alife/learning/routes.py) · [Memory and planning](../alife/neural/routes.py) · [Experiment](../alife/experiments/routes.py)

[Next study](context.md) · Does remembering how a body arrived help it tell similar places apart?

---

**Related experiment** · [Can remembering how you arrived make you forget where you are?](context.md)
