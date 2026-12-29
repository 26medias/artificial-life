# A route emerged when contact became movement

[Artificial Life](../README.md) · [Study 21 in the research log](README.md#21--can-a-brain-trained-to-eat-learn-anything-about-walking) · [Glossary of worlds and bodies](../GLOSSARY.md#worlds-and-bodies)

> A stationary body chooses where to open to feed. In a second body that choice also takes a step. We keep the brain and look for a route it might follow without ever having practiced walking.

A neural controller trained on passing materials had never moved a body. When given a walking body, it frequently shuttled back and forth. Among triples of consecutive openings that began with a change of location, **85.1%** returned to the first location. In a control with equally probable actions the rate was 24.2%.

Preventing that return cost 12.2 ticks of life out of 96 compared with removing another movement option. When resources replenished immediately, the cost rose to 15.2 ticks. These effects appeared in all eight paired fits.

![Survival in four bodies and interventions on movements in a 2D body](../results/foraging/survival.png)

[Design and excluded pilot](foraging-design.md) · [Source](../alife/experiments/foraging.py) · [Per-life measurements](../results/foraging/) · [Estimates](../results/foraging/summary.json)

## One shared interface, four bodies

The [training habitat](appraisal.md) presented an array of local surface readings. The controller could refuse or choose one to sample. Here it receives the same six channels at every reachable tip, plus feedback from past intake. It gets no address, distance traveled or list of desirable materials. The policy weights are frozen. Internal state and private associations start fresh. The physical world changes the meaning of opening.

- A rooted body extends one of four arms.
- A walker takes a step in a periodic plane.
- A body in a volume can move in six axial directions.
- A body on a ring can traverse one of four edges from each node.

The selected site supplies up to one unit, then slowly recovers. Half the landscape favors beneficial materials and the other half favors harmful ones. Motion costs .04 energy and staying alive costs .10 per tick. Closing leaves the body where it is and does not stop metabolism. We tested 256 lives per fit and condition. Newborns and age deaths were disabled.

| Controller | Rooted | 2D | 3D | Graph |
|---|---:|---:|---:|---:|
| Uniform actions | 52.07 | 34.86 | 31.89 | 46.83 |
| Latent | 79.24 | 65.67 | 64.62 | 63.89 |
| Grounded | 79.30 | 69.45 | 68.27 | 65.08 |
| Decoded | 79.37 | 68.28 | 65.66 | 64.16 |
| Immediate | 79.29 | 66.95 | 64.14 | 64.47 |
| Fixed | 59.00 | 40.47 | 34.91 | 48.93 |

These are mean ticks alive, including the tick of a terminal contact. Each trained row averages the eight fits. The uniform controller has no training seed. The grounded controller was trained to predict benefit and injury with two concentrations. The fixed controller was trained with both concentrations constant. It still had private associations. No controller was trained on a route, survival in these worlds, or these spatial correlations.

## The walker revisited a few familiar locations

| Grounded walker | Ticks alive | Alive at 96 | Sites sampled | Refusal | Return among triples |
|---|---:|---:|---:|---:|---:|
| Ordinary | 69.45 | .652 | 5.99 | .473 | .851 |
| Block recall | 35.98 | .092 | 13.48 | .257 | .273 |
| Hold concentrations at .5 | 65.34 | .612 | 10.13 | .011 | .663 |
| Permute material locations | 82.66 | .810 | 6.39 | .485 | .861 |
| Full renewal | 74.00 | .707 | 3.50 | .054 | .945 |

Removing recall more than doubled the number of distinct sites sampled even as life became shorter. Harm per live tick rose from .044 to .229. Under ordinary renewal the body obtained only .490 units per opening on average. Returning to partly depleted places reduced the amount obtained, yet it could still support longer lives than taking a chance on an unknown site.

The terrain result is a caution about transfer. Permuting the field improved survival by 13.21 ticks, with a descriptive 95% interval of [12.43, 14.24]. The permutation keeps each mark paired with its effect and preserves the overall counts. It also changes the local options at the starting position. An organism surrounded by hazards might have few ways out. This experiment does not isolate that explanation.

## Intervene after the brain has scored the sites

Consider a path from A to B. When one available command would return to A and another reaches a third site, remove one command after the network has produced its scores. Renormalize over all remaining choices including refusal. In one condition remove the return command. In the other remove a uniformly chosen command to a third site. The controller sees the same receptors and its private state records the movement actually taken. Only the external intervention uses location identities.

| Renewal | Command removed | Opportunities per life | Ticks alive | Alive at 96 | Sites sampled |
|---|---|---:|---:|---:|---:|
| Limited | Return | 15.94 | 57.36 | .470 | 9.83 |
| Limited | Other | 16.77 | 69.60 | .653 | 5.93 |
| Full | Return | 25.47 | 58.85 | .489 | 9.26 |
| Full | Other | 50.53 | 74.01 | .707 | 3.46 |

An opportunity is counted before the third decision, even if the individual then refuses. A return fraction is conditioned on three actual openings. Those denominators differ. The intervention also changes later opportunities. The estimates concern the effect of a restriction throughout life.

All differences below are in ticks. Recall, clamp and permutation are relative to ordinary lives. The two right columns compare blocking return to blocking a different option. Intervals use 32,768 paired resamples of training indices with shared test worlds.

| Training seed | Block recall | Clamp | Permute | Return restriction, limited | Return restriction, full |
|---|---:|---:|---:|---:|---:|
| 108007 | −33.60 | −4.09 | +13.27 | −13.16 | −15.22 |
| 108011 | −34.14 | −2.29 | +12.63 | −13.81 | −18.38 |
| 108029 | −35.76 | −3.19 | +13.39 | −13.16 | −16.36 |
| 108047 | −36.74 | −1.89 | +12.34 | −9.82 | −13.63 |
| 108061 | −28.58 | −5.31 | +13.14 | −17.88 | −19.21 |
| 108079 | −31.55 | −4.29 | +16.38 | −6.94 | −10.89 |
| 108089 | −32.65 | −4.79 | +12.95 | −12.45 | −16.26 |
| 108107 | −34.75 | −7.05 | +11.56 | −10.68 | −11.32 |
| Mean | −33.47 | −4.11 | +13.21 | −12.24 | −15.16 |
| 95% interval | [−35.02, −31.74] | [−5.21, −3.05] | [12.43, 14.24] | [−14.33, −10.15] | [−17.08, −13.18] |

The paired change in the effect under full renewal was −2.92 [−3.78, −1.98]. With very limited memory and no coordinates, recognizing a previously useful material at a neighboring site can generate a route. This is evidence of a useful repeated movement under a particular actuator mapping. It leaves open whether the organism represents a location, plans a route or could return from a greater distance.

## Reproduce

```bash
python -m alife.experiments.foraging --out results/foraging --audit
python -m alife.experiments.foraging --resume
python -m pip install -r requirements-figures.txt
python -m tools.plot_foraging
```

The first command checks all 41 records and recomputes the statistics from the archived life histories. The second uses the [saved intake policies](../results/appraisal/policies/) and writes to `runs/foraging`. The figure reads the checked-in summary by default.

---

**Related experiment** · [Can a stationary feeder’s brain guide a moving body?](roaming.md)
