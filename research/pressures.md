# Can two survival pressures favor sustained travel together?

[Artificial Life](../README.md) · [Study 65 in the research log](README.md#65--what-makes-a-flock-form) · [Glossary of evolution](../GLOSSARY.md#evolution)

> A grazer needs energy and can also be caught by a hunter. We give fourteen grazers one shared way of steering and select groups for time alive. Separately we watch for a traveling flock when the hunter is gone.

[**Try it with fourteen live swimmers**](https://26medias.github.io/artificial-life/flock.html) · [How to read their movement](../FLOCKING.md) · [Glossary](../GLOSSARY.md)

**Yes, in a search for one controller shared by a group.** After selection for time alive under both hunger and pursuit, 14 bodies traveled close together in the same direction on 53.65% of measured steps in a separate test without a hunter. Selection under either pressure alone gave less than .01% on average. Scrambling the motion seen on other bodies abolished the behavior. The same group could still feel the ground and the effects of its neighbors on it.

The groups gained time alive from seeing each other. Yet a different controller selected from the start without that view lived about as long. The result shows a way to discover coordinated movement. It leaves open how much of the survival gain comes from that movement and how much from other uses of vision.

[Inspect the same 14 bodies with and without peer vision](https://26medias.github.io/artificial-life/inspect.html?record=surface-peers.json) · [Selection design](pressures-design.md) · [Measurements](../results/pressures/)

![Alignment, proximity, connected groups and time alive in matched tests](../results/pressures/pressures.png)

## What changed during selection?

Each small body casts 24 optical rays and samples stock and access at the same angles on a surface it can open and deplete. Its only choice is how to turn. The larger body uses an independently selected network to steer from its own optical measurements. Contact can end a life. Running out of reserve can also end a life. The [habitat](../alife/habitats/foraging.py) can turn off either consequence while keeping movement, contact and consumption.

We selected 50 weights of a [reflection-symmetric network](../alife/neural/steering.py). Every candidate steered all 14 small bodies in each of eight worlds. Its score was the fraction of possible steps alive after movement. The search saw no reward for agreement, proximity, speed of the group or number of neighbors. The controller never saw a neighbor list, target direction or measurement of its own success. Weight selection took place between groups over 80 rounds. There was no individual learning, reproduction or mutation during a trial.

We compared the last controller from each search in 256 new worlds. We kept the first hunter apart because we had used it in development. The summaries below weight each of the other seven paired searches equally. The 95% intervals are descriptive, pointwise estimates from 32,768 resamples of whole search pairs. The world and time samples within each pair are repeated measurements.

## Alignment, proximity and travel

For this test we removed the hunter and disabled mortality. Each group had 192 steps on the changing surface. We scored the last 96. The [three conditions](../alife/analysis/travel.py) require mean heading length above .90, mean distance to the nearest neighbor below .35 and mean heading length over the last 16 steps above .80 at the same time. The stricter test also requires at least 11 of 14 bodies to be linked by gaps below .65.

| Pressure during selection | Aligned | Close | Moving steadily | All three | Also connected |
|---|---:|---:|---:|---:|---:|
| Capture | 100% | 0% | 100% | 0% | 0% |
| Hunger | 0.15% | 99.88% | 0.19% | 0.009% | 0.009% |
| Both | 57.52% | 98.69% | 75.36% | 53.65% | 38.99% |

The combined condition met all three thresholds on **92,295 of 172,032** measured steps. Capture alone gave zero and hunger alone gave 16. The primary difference, computed against the better single pressure within each pair, was **+53.64 percentage points** (+35.67 to +71.94). The stricter difference was +38.98 points (+21.93 to +55.34). With a harmless hunter still moving through the scene the combined controller met the three thresholds on 14.34% of steps. The paired advantage fell to +14.16 points (+8.97 to +19.98).

| Search | Close travel | Also connected | Longest run, mean steps | Time alive | Motion scrambled | Peers masked | Adapted to mask |
|---|---:|---:|---:|---:|---:|---:|---:|
| 101, development | 60.8% | 18.3% | 37.4 | 133.6 | 114.0 | 93.8 | 141.1 |
| 102 | 49.8% | 38.4% | 24.7 | 138.6 | 132.1 | 106.7 | 141.0 |
| 103 | 10.9% | 6.8% | 7.6 | 140.0 | 130.9 | 100.8 | 142.0 |
| 104 | 97.9% | 75.4% | 89.5 | 133.0 | 121.8 | 92.6 | 140.1 |
| 105 | 49.6% | 49.5% | 23.2 | 145.0 | 140.2 | 125.5 | 144.5 |
| 106 | 43.2% | 6.3% | 26.2 | 138.7 | 129.9 | 96.3 | 139.3 |
| 107 | 62.4% | 49.8% | 38.4 | 142.9 | 132.6 | 95.4 | 137.3 |
| 108 | 61.7% | 46.7% | 37.3 | 135.1 | 113.9 | 93.6 | 142.5 |

Search numbers omit the prefix 175. The first three columns describe the test without a hunter. The last four come from the separate lethal tests below. Search 106 shows why connectivity matters. Several small groups can meet all three thresholds despite being far apart.

### What do the bodies need to see?

Blanking any ray ending on a peer or giving each visible peer a random apparent heading at each observation reduced close travel to **zero**. Physical movement still followed the controller. Blanking the ground readings to their initial values instead left 70.44% close travel, although the difference from ordinary conditions varied across searches. Unselected weights gave 10.30% on average. Straight steering and random ranking gave zero here. The architecture alone can occasionally produce close travel.

The mean nearest distance under both pressures was .205, only a little above a diameter of .164. Some bodies overlapped despite contact corrections. Doubling the corrections from eight to sixteen in [new worlds](../results/pressures/evaluation/strict/summary.json) reduced overlaps deeper than 1% of a diameter from 3.46% to .09% of body observations. Close travel changed from 53.65% to 52.85%. Group displacement agreed with the mean of the propulsion vectors within .00002 of body speed.

## Survival under both risks

Each entry is an average per starting body. Time alive counts steps survived out of 192. A body can feed on its last step. Capture and starvation are mutually exclusive in the accounting. Only the final column uses the longer-range hunter.

| Controller or intervention | Steps alive | Captured | Starved | Surviving | Intake | Energy lost | Steps, long range |
|---|---:|---:|---:|---:|---:|---:|---:|
| Both | 139.0 | 36.9% | 14.8% | 48.3% | 6.60 | 7.12 | 107.0 |
| Capture only | 89.2 | 15.9% | 83.8% | 0.2% | 2.61 | 4.21 | 86.2 |
| Hunger only | 80.7 | 91.9% | 1.0% | 7.1% | 3.89 | 5.33 | 62.0 |
| Motion scrambled | 128.8 | 42.5% | 25.2% | 32.4% | 5.13 | 6.33 | 103.3 |
| Peer rays blank | 101.6 | 29.9% | 65.3% | 4.8% | 3.32 | 4.89 | 93.5 |
| Ground readings fixed | 129.3 | 36.0% | 25.7% | 38.3% | 5.67 | 6.51 | 101.4 |
| Selected with blank peer rays | 141.0 | 37.8% | 18.1% | 44.1% | 5.70 | 6.82 | 121.4 |
| Unselected | 74.0 | 54.3% | 44.3% | 1.3% | 2.34 | 3.92 | 68.8 |
| Random ranking | 68.7 | 48.5% | 51.5% | 0.03% | 1.94 | 3.54 | 66.8 |
| Straight | 68.6 | 54.4% | 45.6% | 0% | 1.99 | 3.59 | 65.7 |

The ordinary controller gained 37.5 steps (30.5 to 43.0) over its masked copy, and 10.3 steps (7.2 to 14.3) over scrambled motion. Masking increased starvation particularly sharply. The controller selected with blank peer rays never met all three movement thresholds, yet outlived the ordinary controller by 1.9 steps on average (−1.2 to +4.9). With a longer-range hunter its advantage grew to 14.5 (10.2 to 18.9).

**More time flocking need not mean longer life.** Search 104 had the most close travel and the shortest mean survival of the seven ordinary controllers. Fixed ground readings also let the groups move together for much of the test while costing 9.8 steps of life on average. Neither intervention isolates the effect of group geometry from other uses of the readings.

## Can one apparent turn spread through the group?

One way to test whether the bodies follow each other is to show one of them turning when it actually keeps going. We specified this [second test](apparent-turn-design.md) after seeing the first two searches. We used 256 fresh worlds per search, including worlds where the group was scattered.

We let the 14 bodies travel for 96 steps. We then made two copies of the same scene. For one decision, only the rays that saw body zero reported a different velocity. It appeared to turn .30 radians one way in one copy and .30 the other way in the other copy. It experienced no change itself. The bodies had the same locations, physical velocities and motor noise.

A response of +1 on our signed scale would reproduce the full difference between the two displayed headings in the direction of the apparent turn. Zero means no average turn that way. We also measured the size of the change regardless of direction.

![First response to an apparent turn and its spread to bodies outside the original line of sight](../results/pressures/turn/response.png)

Across the **six new searches**, the other 13 bodies turned in the displayed direction by **.0466** on average at the first decision (95% interval .0405 to .0523). Among bodies that could see the source, the response was .1624 (.1432 to .1792). The source and every body without a view gave identical first commands in the two copies.

When we substituted each of the other networks at the instant of the intervention, capture alone gave .0393 and hunger alone .0156. The paired difference from capture alone was small and uncertain (+.0073, −.0043 to +.0176). The network selected under hunger alone responded more weakly in all six comparisons (difference +.0311, +.0243 to +.0365). The substituted networks faced scenes produced by another controller.

| Search | Direct viewers | Other peers | No viewer, worlds | All peers, signed step 1 | Indirect, size step 2 | Indirect, later vision blocked |
|---|---:|---:|---:|---:|---:|---:|
| 101, development | 658 | 2,670 | 1 | .0382 | .0183 | .0001 |
| 102, development | 1,047 | 2,281 | 2 | .0574 | .0342 | .0023 |
| 103 | 878 | 2,450 | 0 | .0407 | .0196 | .0010 |
| 104 | 846 | 2,482 | 1 | .0482 | .0258 | .0007 |
| 105 | 1,503 | 1,825 | 1 | .0564 | .0353 | .0010 |
| 106 | 768 | 2,560 | 3 | .0338 | .0134 | .0002 |
| 107 | 882 | 2,446 | 0 | .0478 | .0223 | .0008 |
| 108 | 981 | 2,347 | 1 | .0527 | .0289 | .0006 |

**One decision later**, bodies outside the original line of sight had a signed response of .0194 (.0149 to .0238). The size of their response fell from .0242 to .00072 when views of peers were blocked after the first decision. The paired difference was .0235 (.0181 to .0290). Even body zero changed its motion in response to the group.

This establishes a short chain of influence. It does not identify every link. Bodies can also touch each other, change the ground or see the source later. By step 32 the two worlds could look quite different even when later vision was blocked. The average signed effect among initially indirect peers was then close to zero (+.0009, −.0366 to +.0353). Large differences in later paths need not carry the direction of the initial turn.

## Reproduce the evidence

The [training records](../results/pressures/policies/) preserve the settings, selected weights and search histories. The [evaluation](../results/pressures/evaluation/main/summary.json) includes movement flags by world and step in the accompanying compressed files. The [turn experiment](../results/pressures/turn/summary.json) preserves separate responses and the number of affected rays for each body. The CPU audits below recheck all conditions, population and energy accounting and rebuild the estimates.

```bash
python -m alife.experiments.pressures --out results/pressures/policies --audit
python -m alife.experiments.evaluate_pressures --root results/pressures/policies --out results/pressures/evaluation --audit
python -m alife.experiments.apparent_turn --out results/pressures/turn --audit
python -m tools.plot_pressures
python -m examples.record_surface
```

To repeat the simulations into fresh files, use the following commands. Selection used PyTorch 2.7.1 with CUDA 12.6 and graph capture. The main evaluations ran on CUDA. The turn experiment used PyTorch 2.7.1 on CPU. Add `--reproduce` with the corresponding recorded paths to check exact histories on compatible hardware. Small floating point changes can lead to different trajectories after contact.

```bash
python -m alife.experiments.pressures --device cuda --graph
python -m alife.experiments.evaluate_pressures --device cuda
python -m alife.experiments.apparent_turn --root runs/pressures
```

The [next experiment](mixed-travel.md) removes the assumption of shared weights. Individuals must pay for their own young while other families use the same ground.

---

**Related experiment** · [Do the families that survive longest flock more?](turnover.md)
