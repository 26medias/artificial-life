# Can selection favor moving an object to uncover food?

[Artificial Life](../README.md) · [Study 66 in the research log](README.md#66--can-an-animal-discover-a-use-for-a-loose-object) · [Glossary of worlds and bodies](../GLOSSARY.md#worlds-and-bodies)

> A loose disk can scrape food out of the ground. The creature can only turn as it moves forward. If it starts steering into the disk, replaying the same paths without scraping lets us count how much of its diet depended on that push.

**Yes, in a world where a loose disk can scrape open the ground.** The organism had one motor command, a turn. Across eight searches selected for intake, the controllers found the disk, pushed it and ate from the trail. In 2,048 new worlds they averaged 13.02 units. Replaying their paths without the disk exposing stock left just 2.88 units.

Useful pushing was present in the starting networks. Ranking 64 candidates once recovered most of the performance. The strongest evidence for an effect of continued selection is how consistently fresh networks from the final distribution used the object. There is little evidence of flexibility. The controllers kept pushing a fixed disk even as intake fell below the straight-line control.

[Watch a push](https://26medias.github.io/artificial-life/inspect.html?record=surface-disk.json) · [Original design](abrasion-design.md) · [Starting population follow-up](first-draw-design.md) · [Measurements](../results/abrasion/)

![Food accumulated with and without scraping, paired controller comparisons, and distributions of intake before and after selection](../results/abrasion/abrasion.png)

## What the body could do

The body sees a 24-ray panorama of nearby surfaces, with distance, reflectance and apparent motion. At the same bearings it samples the stock and opening of the ground. A [network of 50 weights](../alife/neural/steering.py) shares calculations between angles. Its only output is steering. The habitat supplies forward thrust, noisy turning, collision mechanics and automatic intake. The disk starts at rest, can move only through contact and momentum, and loses speed between steps. It has no behavior.

The [ground](grazing.md) starts covered and equally stocked everywhere. Sliding over a cell exposes more of its stock. The amount of work scales with actual travel. The organism can work alone. A rough disk does five times as much work per distance. A smooth one does none. The centers are too far apart to occupy a cell together. Any effect of scraping on food must pass through a later visit.

For each of eight starting seeds we trained one controller with a rough disk and one with a smooth disk. The only score was food taken in 160 ticks. The 48 rounds of [parameter search](../alife/experiments/selection.py) supplied no reward for approaching the disk, touching it or following its path. There were no births or deaths, and no controller updated its weights within an individual life.

## What did the disk contribute?

Run all controllers against a rough disk. At every step, settle a second copy of the ground on the same path. Give the consumer its actual motion, work and demand. Suppress just the disk's work. Let both copies refill and deplete separately. The second copy is invisible to the organism.

| Selection or intervention | Intake | Same path without disk work | Added food | Disk travel | Ticks pushing | Ticks on previously scraped cells |
|---|---:|---:|---:|---:|---:|---:|
| Rough training | 13.021 | 2.876 | 10.145 | 3.735 | 145.2 | 136.2 |
| Smooth training | 3.860 | 3.859 | .001 | .849 | 111.2 | .3 |
| First candidate | 7.532 | 3.190 | 4.342 | 1.683 | 65.1 | 58.4 |
| Random ranks | 4.276 | 3.435 | .841 | .409 | 17.2 | 11.9 |
| Straight | 3.517 | 3.503 | .014 | .049 | 2.7 | .4 |
| Rough training, hidden disk | 3.900 | 3.475 | .425 | .207 | 9.0 | 5.9 |
| Rough training, uniform ground readings | 13.008 | 2.864 | 10.144 | 3.740 | 145.2 | 136.3 |
| Rough training, fixed disk | 1.978 | 1.978 | 0 | 0 | 145.2 | 0 |

The primary comparison subtracts the added food for the smooth-trained network from that for the rough-trained network in each search. The difference was **+10.144 units** (95% interval +10.117 to +10.169), positive in all eight pairs. Comparing actual intake gave +9.161 (+9.127 to +9.192). The difference is meaningful. The pushing paths cost the organism some of its own opportunities to feed.

Every evaluated life with the rough-trained network and the rough disk gained food from scraping. Each had one continuous run of positive impulses. The mean was 145.2 of 160 ticks. The smooth-trained networks frequently touched the same disk but gained extra food in only 99 of 2,048 lives. Contact counts alone would have missed this difference.

The [recording](https://26medias.github.io/artificial-life/inspect.html?record=surface-disk.json) shows a separate start. At tick 11 the body moves the disk. Its first extra food arrives at tick 19. Compare **Total intake** with **Without scraping** in the left panel. On the right the body actually experiences the changed ground, so the paths can diverge.

## How much did selection add?

Four of the eight first candidates obtained more than seven extra units from disk motion. That prompted a [follow-up](first-draw-design.md). We regenerated every starting candidate and reproduced the original first-round mean, maximum, standard deviation and updated mean search scale. In each search we nominated the best network using only its six training worlds. We compared that network, all starting candidates and the final center on 32 new worlds with common initial positions and motor disturbances.

| Seed | Added food after rough training | After smooth training | First candidate | Mean initial intake | First winner intake | Final center intake |
|---|---:|---:|---:|---:|---:|---:|
| 176101 | 10.170 | .002 | .004 | 4.94 | 11.87 | 12.94 |
| 176102 | 10.072 | .001 | 7.982 | 5.72 | 12.54 | 12.94 |
| 176103 | 10.122 | .000 | 9.546 | 4.90 | 11.45 | 13.11 |
| 176104 | 10.121 | .000 | .000 | 5.46 | 10.42 | 13.01 |
| 176105 | 10.154 | .000 | 9.440 | 5.18 | 12.48 | 13.19 |
| 176106 | 10.180 | .001 | .001 | 5.08 | 11.45 | 13.07 |
| 176107 | 10.138 | .001 | .000 | 6.14 | 12.97 | 13.08 |
| 176108 | 10.200 | .000 | 7.766 | 5.28 | 12.45 | 13.14 |

The first three numeric columns measure food added by scraping in the original test. The last three measure total intake on the new worlds. The initial population averaged 5.34. Picking its best candidate once gave 11.96. Continuing to 48 rounds gave 13.06. The final center beat the first winner in each pair by an average of **1.105 units** (+.607 to +1.651).

We then sampled 64 fresh networks per search from each of three weight distributions. The samples shared standard normal draws across distributions. Each network faced those same 32 new worlds.

| Source of fresh weights | Mean intake | Median intake | Mean added by scraping |
|---|---:|---:|---:|
| Initial distribution | 5.42 | 3.53 | 2.07 |
| After smooth training | 3.96 | 3.80 | .26 |
| After rough training | 13.00 | 13.05 | 10.13 |

A fresh draw after rough training gained 7.572 units (+7.286 to +7.886) on average over a fresh initial draw. The distributions in the figure show the full range across 512 candidates each. Some initial networks performed as well as typical final ones.

## What transferred, and what failed?

Hiding the disk cut intake by 9.121 units (8.684 to 9.474). Replacing the ground readings with the initial uniform values cut it by .013 (−.029 to +.053). The results fit a controller that keeps steering toward the visible disk. It can continue the same motion without seeing whether the ground opened.

When both controllers experienced a smooth disk, the rough-trained controller took 2.866 and the smooth-trained one took 3.866. The rough-trained controller still pushed for 145.2 ticks. With a fixed disk, it kept applying force even though the disk never moved. The experiment found a successful physical interaction and a failure to adjust to its loss. Flexible choice, understanding the cause of the gain, and planning remain open questions.

| Change in the rough environment | Intake after rough training | Intake after smooth training | Difference in food added by scraping |
|---|---:|---:|---:|
| Disk radius .14 → .18 and mass 2 → 4 | 8.27 | 3.71 | +5.526 (+5.429 to +5.607) |
| Body radius .08 → .065, speed .055 → .072, turn .40 → .31 | 12.18 | 3.43 | +9.805 (+9.760 to +9.846) |

Both tests kept the same senses, one disk and one type of ground. Only the organism provided propulsion. There was no alternative object to choose and no reason for a successful controller to distinguish appearance from usefulness during training.

## Reproduce

[Habitat](../alife/habitats/abrasion.py) · [Contact solver](../alife/spatial/impact.py) · [Search](../alife/experiments/abrasion.py) · [Path comparison](../alife/analysis/abrasion.py) · [Evaluation](../alife/experiments/evaluate_abrasion.py) · [First generation](../alife/experiments/first_draw.py)

Use the [CPU environment](../README.md#reproduce). To audit the stored runs without training, run the following from the project root.

```bash
root=results/abrasion
python -m alife.experiments.abrasion --out "$root/policies" --audit
python -m alife.experiments.evaluate_abrasion --root "$root/policies" --out "$root/evaluation" --audit
python -m alife.experiments.first_draw --root "$root/policies" --out "$root/first" --audit
python -m tools.plot_abrasion
python -m examples.record_surface
```

Use `--reproduce` in place of `--audit` to rerun against the stored numerical results. To produce a new set, use an empty output root with `--resume` on all three commands. The plot also reads the public [illustrative recording](../docs/records/surface-disk.json). Training and validation used PyTorch on CPU with two threads.

The [main summary](../results/abrasion/evaluation/summary.json) and [follow-up summary](../results/abrasion/first/summary.json) report paired resampling over eight searches, with 32,768 draws and pointwise percentile bounds. Repeated worlds, individual candidates and time steps contribute to those eight estimates. The intervals describe variation across these searches under this particular model and set of assumptions.

Each archive includes a check of the food budget on both paths. The largest absolute difference between initial stock plus refill and final stock plus intake across the main tests was below .00002 units. The paired computation preserves the mechanical path, including time spent pressing against the disk. Removing the object entirely would change that path and answer a different question.

A second CPU run reproduced all 16 searches, including each logged generation, final parameters and search scales. It also reproduced the 112 main evaluation archives and eight first-generation comparisons exactly. This checks the numerical implementation on the same machine. The repeated runs contribute no additional independent observations.

---

**Related experiment** · [Is a useful habit hard to give up?](bouts.md)
