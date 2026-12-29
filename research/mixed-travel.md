# Does an inherited way of traveling spread when other bodies can compete?

[Artificial Life](../README.md) · [Study 70 in the research log](README.md#70--can-one-founder-introduce-a-way-of-traveling-into-a-population) · [Glossary of evolution](../GLOSSARY.md#evolution)

> To see whether a way of traveling could spread, we put one family among rivals with different steering. Each child inherits its parent’s network. We can change how common a family is at the start and count the time its members live.

**It depended on how many families already used it.** With seven of 14 founders, families that could see their peers accounted for 56.85% of time lived. With one founder their share fell from 7.14% to 5.80%. With 13 it rose from 92.86% to 95.71%. These are averages across seven paired searches.

[Watch one founder in two worlds](https://26medias.github.io/artificial-life/inspect.html?record=mixed-travel.json) · [Design](mixed-travel-design.md) · [Individual world records](../results/mixed-travel/) · [All estimates](../results/mixed-travel/summary.json)

![Ordinary families gained more when contact was harmless and lost share when rare. Whole populations survived more often with ordinary vision.](../results/mixed-travel/mixed-travel.png)

## What the families inherit

In the [group searches](pressures.md), one controller steered all 14 bodies. Selection on time alive under hunger and pursuit often produced close, aligned travel when bodies could see each other. With peer images blocked, a separately selected controller lived about as long in the original 192-step trial without meeting the movement criterion.

Here we take those weights into a world where each individual must find enough energy to pay for offspring. The **ordinary** type has normal optics. Its **adapted** competitor has the other network, selected with peer images blocked. A third type, **masked**, has the ordinary network with its view of peers blocked at test. Every body still blocks the rays that hit it. Each can sense the surface it moves over and see an unobstructed hunter.

The small bodies compete over the same ground. They start with 1.6 units of reserve, pay .045 per decision and can hold 3.2. From age 32, reaching a balance of 2.65 allows a transfer of 1.28 to a newborn if a slot is free. Up to 24 bodies can live at once. Newborns inherit the steering weights and sensitivity of their parent unchanged. A family mark follows every descendant for the census. No controller receives the mark, family frequency, group alignment or reproductive success. Neither learning within a life nor new mutations occur here.

Each pair faced the same short-range hunter as in selection. We used 128 fresh worlds per pair and condition. For even starts, we also exchanged the founder positions of the two types. Each individual contributes one unit of time per decision, including the last. We first calculate the ordinary share of total time **within each world**, keeping worlds that die out. We give worlds equal weight within a search and each search the same weight.

## When a strategy is rare

We kept the first search separate because its hunter was used in development. Across the other seven, the planned difference from an even split against adapted families was **+6.85 percentage points** (95% interval +2.42 to +11.43). Five of seven searches favored the ordinary type. The effects took time to develop. The ordinary share went from 50.00% at step 96 to 50.27% at 192, 53.94% at 384 and 56.85% at 768.

| Search | Seven ordinary | Seven, harmless | Seven vs masked | One ordinary | Thirteen ordinary |
|---|---:|---:|---:|---:|---:|
| 175101, development | 54.83% | 71.95% | 71.83% | 4.68% | 95.25% |
| 175102 | 66.35% | 85.89% | 71.79% | 7.37% | 97.04% |
| 175103 | 59.04% | 80.78% | 73.15% | 5.45% | 96.57% |
| 175104 | 63.88% | 85.38% | 77.84% | 6.06% | 96.68% |
| 175105 | 49.80% | 54.33% | 45.83% | 7.17% | 93.50% |
| 175106 | 49.11% | 50.44% | 75.84% | 4.86% | 94.92% |
| 175107 | 54.03% | 65.63% | 79.30% | 5.13% | 94.86% |
| 175108 | 55.78% | 71.28% | 69.67% | 4.55% | 96.37% |

Entries are the ordinary share after 768 steps. The competitor is adapted and contact is lethal unless indicated. The intervals use 32,768 matched resamples of the seven searches. Repeated measurements within each search stay together. These are descriptive pointwise intervals.

- **One founder** lost 1.34 percentage points on average (−2.08 to −0.55). Only two searches gained share.
- **Thirteen founders** gained 2.85 points (+1.90 to +3.67). Every search gained.
- **A masked competitor** gave the ordinary type a 70.49% share in an even mix. Switching from the adapted competitor to this one increased the ordinary share by 13.64 points (+6.38 to +20.85). Removing a sense from an existing controller makes a different comparison from selecting a controller with that restriction from the start.
- **Harmless contact** increased ordinary share against adapted rivals to 70.53%. Lethal contact reduced it by 13.68 points (7.79 to 19.00), in the same direction across all seven pairs. The hunter still steers, touches bodies and recovers in both tests.

We had seen movement and survival from the first five group searches when we specified the competition. In the last three, ordinary families in an even mix took 52.97% against adapted competitors, 62.45% when contact was harmless and 74.94% against masked competitors. The last three averaged a loss of 2.30 points when rare and a gain of 2.53 points when common.

## What survived?

The absolute population outcomes matter. A family can gain share as all families decline. Here are averages per starting world with lethal capture.

| Ordinary founders | Other type | All time lived | Births | Mean steps occupied | Occupied at step 768 |
|---|---|---:|---:|---:|---:|
| 0 | Adapted | 2,777 | 1.05 | 354 | 1.00% |
| 1 | Adapted | 2,760 | 1.06 | 356 | 0.33% |
| 7 | Adapted | 4,429 | 9.26 | 471 | 19.36% |
| 7 | Masked | 5,049 | 13.69 | 498 | 29.19% |
| 13 | Adapted | 7,260 | 20.97 | 600 | 41.18% |
| 14 | None | 7,648 | 22.22 | 620 | 44.87% |

All-ordinary worlds stayed occupied for 266 more steps than all-adapted worlds (212 to 314). At the endpoint only .89% of the even mixtures retained both types. Making contact harmless raised occupancy of the even mixtures to 84.99% and coexistence to 12.95%.

In even lethal mixtures against adapted competitors, ordinary families averaged 2,904 decisions and 7.86 births against 1,525 decisions and 1.40 births. Ordinary individuals took in 133.16 energy units per world in total, compared with 62.26 for competitors. Per thousand decisions they died of starvation 1.76 times against 2.92, and of capture 2.75 times against 2.66. Pooling time across worlds would give longer-lived worlds more influence and raise the ordinary share to 65.6%.

## Do they still travel together?

For a changing population we asked whether the nearest living neighbor was within .35 units at the start of a decision and whether the pair's heading cosine exceeded .90. The ordinary type had a close neighbor on 85.4% of decisions, and a close, aligned one on 45.4%. Adapted competitors had 51.6% and 11.6%. This local measurement allows small pairs and short encounters. It cannot establish sustained group travel or explain why a particular family reproduced.

A rare ordinary founder has few peers who can respond to its motion. Its surroundings, competition and encounters with the hunter can all change as its numbers increase. [Changing one family's eyes separately from the other families](companions.md) showed that the value of peer vision depended on who else could see. In the [random founder experiment](turnover.md), descendants outlived random families of the same sizes while spending less time in close travel.

## Inspect and reproduce

In the [paired recording](https://26medias.github.io/artificial-life/inspect.html?record=mixed-travel.json), the hunter catches founder 5 on the left at step 46. With harmless contact on the right, the founder produces child 14 at step 159. Follow that child to grandchild 17 at step 252. This is an extra CPU world with seed 179301. After the founding generation, the same birth number can belong to different families across the two panels.

Use the stored histories for the audit. It checks the starting assignments and their exchanges, traces stored counts through births and deaths, balances energy and ground stock and reconstructs the estimates. The [simulation](../alife/experiments/mixed_travel.py) additionally checks contacts and inheritance as it runs.

```bash
python -m alife.experiments.mixed_travel --root results/pressures/policies --out results/mixed-travel --audit
python -m tools.plot_mixed_travel
python -m examples.record_mixed_travel
python -m unittest tests.test_mixed_travel
```

To run new worlds under the original sampling procedure, use `python -m alife.experiments.mixed_travel --root results/pressures/policies --device cuda`. Add `--out results/mixed-travel --reproduce` to compare with the recorded trajectories on compatible hardware. The archived trials used PyTorch 2.7.1 with CUDA 12.6. Small numerical differences can propagate through births and contact.

---

**Related experiment** · [Does seeing others help most when they can see you too?](companions.md)
