# Do bodies follow others onto ground that is easier to eat from?

[Artificial Life](../README.md) · [Study 75 in the research log](README.md#75--are-animals-following-each-others-tracks-to-find-food) · [Glossary of experiments](../GLOSSARY.md#experiments)

> Imagine following another animal across a crust of soil. Its footsteps may expose food. Eating from the openings could be a lucky accident, so we measure both the food those openings supply and how often an animal reaches fresh tracks.

**They made extensive use of earlier work by others. Evidence for following a fresh track was weaker.** With a lethal hunter, 40.3% of the food eaten by the ordinary group depended on someone else having opened the ground earlier. Allowing that benefit increased the survival advantage of accurate peer motion by an estimated 2.85 steps. One of the seven follow-up searches accounted for much of that difference.

[Design](openings-design.md) · [All eight comparisons](../results/openings/summary.json) · [Per-world measurements](../results/openings/) · [Surface accounting](../alife/habitats/openings.py)

![Contributions to each meal, time alive when older openings are available and comparisons across searches](../results/openings/openings.png)

## Leave a mark on the surface

The steering networks from the [two-pressure study](pressures.md) can produce close, sustained travel. Families also [lived longer with mutual visibility](companions.md). A body moving across the ground makes local food easier to reach. So a visible neighbor could be useful even without the two bodies traveling together.

In a **shared** world every press opens a cell for everyone. Access decays by 8% per step. In a **restricted** copy a body can use its own previous work and all presses at the present step, including other bodies pressing simultaneously. It cannot use earlier work by others. The physical mark remains visible in both worlds. The simulator keeps individual accounts for the intervention. The body gets only its local ground measurements and optical rays.

Every test began with 14 bodies, a moving short-range hunter and a fresh surface. No births occurred. Each of the eight paired searches supplied its own hunter and steering networks. We tested 256 matched starts per search in 24 conditions, for 49,152 worlds. All could run for up to 192 steps.

## Who opened the ground?

On the ordinary shared path with a lethal hunter, first count what the body could extract using just its own work. Add what it could get from others pressing simultaneously. Attribute the remaining increment to earlier presses by others. Keep the realized stock allotment fixed during this calculation.

| Peer information | Own work | Others on the same step | Earlier work by others | Arrived alone on recently visited ground |
|---|---:|---:|---:|---:|
| Accurate | 53.84% | 5.81% | 40.34% | 8.42% |
| Random apparent directions | 66.19% | 2.40% | 31.41% | 8.84% |
| Blank peer rays | 79.43% | 1.12% | 19.45% | 5.81% |
| Selected with blank peer rays | 67.75% | 1.72% | 30.52% | 9.28% |

The first three columns are shares of actual intake. Their values depend on the order of attribution because ground access saturates and food can run out. Earlier work supplied .01897 food units out of .04699 per living decision under ordinary vision. Its share was **40.34%** [39.55, 41.17]. Simultaneous work added another **5.81%** [5.07, 6.30].

The last column counts decisions. Only one body can currently occupy the cell. It must have missed the cell for eight steps while another body touched it during that period. True motion changed this rate by **−.42 percentage points** [−1.14, +.24] relative to randomized motion. At the same time true motion increased the share of food from past work by **8.93 points** [6.22, 11.54]. The visit measure misses returns to the body's own earlier cells, older marks and simultaneous visits. More intake from shared openings need not mean more solitary arrivals along recent tracks.

## Let the whole world respond

The restricted world lets differences in stock, pursuit and mortality propagate. Bodies still see the common surface, so the same mark can now be a poor guide to accessible food. If demand exceeds available stock, each body gets the same fraction of its request.

| Lethal hunter | Shared steps alive | Restricted steps alive | Starved, shared | Starved, restricted |
|---|---:|---:|---:|---:|
| Accurate motion | 137.82 | 84.68 | 15.1% | 75.2% |
| Random apparent directions | 127.94 | 77.65 | 25.5% | 72.6% |
| Blank peer rays | 101.51 | 74.63 | 65.1% | 76.8% |
| Selected with blank peer rays | 141.02 | 88.02 | 18.0% | 75.3% |

Rotating a peer's apparent velocity preserves its position, speed and occlusion. Blanking its rays preserves occlusion but removes its visual features. The last row comes from a different network selected with those rays already blank. It survived at least as long on average as the ordinary one. Removing a sense from a body that uses it and evolving without it have different consequences.

**How much did earlier openings add to the value of seeing real motion?** Subtract steps alive under randomized motion from steps under accurate motion in each world. The primary comparison subtracts the restricted difference from the shared one.

| Comparison | Gain with sharing | Gain with restriction | Difference, with 95% interval |
|---|---:|---:|---:|
| Lethal contact | +9.88 | +7.03 | **+2.85** [+.44, +6.05] |
| Lethal, ground receptors held at initial values | +12.14 | +7.99 | +4.14 [+1.25, +7.36] |
| Harmless contact | +3.01 | +7.74 | −4.73 [−9.14, +.90] |
| Harmless, ground receptors held at initial values | +9.47 | +9.57 | −.10 [−4.99, +4.26] |

Changing the entire peer image had a larger effect. With lethal contact the benefit of true images over blank peer rays was **36.31 steps** on shared ground and **10.05** on restricted ground. The difference was +26.26 [22.46, 29.65]. A visible neighbor conveys more than a velocity.

## Variation between searches

| Search | Earlier share under ordinary vision | Motion gain, shared | Motion gain, restricted | Difference |
|---|---:|---:|---:|---:|
| 175101, development | 41.26% | 13.02 | 6.13 | +6.90 |
| 175102 | 41.02% | 8.97 | 9.86 | −.89 |
| 175103 | 38.78% | 10.84 | 10.34 | +.50 |
| 175104 | 42.01% | 6.77 | 7.07 | −.30 |
| 175105 | 39.24% | 4.53 | .27 | +4.26 |
| 175106 | 39.88% | 9.93 | 7.42 | +2.52 |
| 175107 | 41.42% | 8.37 | 5.88 | +2.49 |
| 175108 | 40.04% | 19.76 | 8.37 | +11.39 |

Five of the seven follow-ups were positive. Omitting the largest effect as a sensitivity check reduces the mean from +2.85 to +1.43 steps. The table uses lethal contact throughout. Intervals use 32,768 paired resamples of the seven whole follow-up searches. The original movement results were available when we designed the intervention.

The ground experiment changes access and the reliability of surface readings. It leaves opportunities to approach, cluster, disperse or evade capture. It does not isolate the effect of alignment itself, an intention to follow a particular neighbor or deliberate assistance.

## Reproduce

```bash
python -m alife.experiments.openings --out results/openings --audit
python -m unittest tests.test_openings
python -m tools.plot_openings
```

The audit checks policy and hunter identities, the meal decomposition, population and resource accounts, paired differences and intervals. To rerun the physics with PyTorch 2.7.1 and CUDA 12.6 use `python -m alife.experiments.openings --device cuda --out results/openings --reproduce`. This also compares the lethal shared trials with the original habitat. Omit `--out results/openings --reproduce` to write a fresh set under `runs/`.

---

**Related experiment** · [Do the families that survive longest flock more?](turnover.md)
