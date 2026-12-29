# Can a reliable detour hide a one-sided habit?

[Move the logs](https://26medias.github.io/artificial-life/detour.html) · [Trace one signal](../DETOUR.md) · [Plan written before the follow-up](detours-design.md) · [Research log](README.md#117--can-a-reliable-detour-hide-a-one-sided-habit)

A beetle walks up to wood, turns away from the smell of food, follows the inside of a barrier, goes around its end and comes back to the meal. It does this every time. Does it know how to get out?

**Try lengthening the side it usually follows.** Every one of the 24 new brains we tested could get out through its usual route. Every one missed the meal when only the other route was short enough. We could predict which version would fail before seeing the new ground.

[![Same ground and berry, different trained brains. Bean runs out of steps on the long route. Fig walks around the short end and reaches the berry on step 72.](../results/guide/forest.gif)](https://26medias.github.io/artificial-life/detour.html?layout=lower)

Bean and Fig are the two early brains we used to develop the experiment. Here they face clearing 19 with the top log extended. [Try reversing it.](https://26medias.github.io/artificial-life/detour.html?layout=upper) All the counts below exclude these two brains unless explicitly stated.

## The test

Start a walker inside a three-sided pocket with the opening behind it relative to the berry. The animal can face any direction. The stationary berry produces a smell that crosses the wood. The animal can’t walk through wood and can’t see the ends of the logs. Its battery lasts 120 steps.

We used **256 clearings** to identify a side for each brain, counting the route it used on successful trips. Nineteen favored the top, five the bottom. Two brains missed one meal each. All 6,142 successful trips in this first set followed the respective favorite. There were no ties.

Then we used **512 different clearings**. Each brain saw the same starting poses and scent fields in paired copies. We extended one horizontal piece by seven units, leaving its near end exactly in place. Walking out around the extended end and back would exceed the maximum travel distance of 14.4 units. The other route stayed short. The creature could first discover the change by reaching the part where the logs differed.

| Available routes | Meals in 12,288 trips | Brains reaching all 512 meals |
| --- | ---: | ---: |
| Both short | 12,288 | 24 |
| Top short, bottom long | 9,728 | 19 |
| Bottom short, top long | 2,560 | 5 |
| Both long | 0 | 0 |

**The prediction held separately for all 24 brains.** With only the favorite side short, each reached 512 meals. With only the other side short, each reached zero. The mean difference was 100 percentage points. All 32,768 resamples of whole brains gave 100 points too. That interval collapses because the measured differences are identical. It gives no guarantee about the next brain or a new kind of barrier. [Read the individual results.](../results/detours/preferences.csv)

The animal is doing a real detour. On ordinary ground every success included a step away from the berry. A trip took 72.08 steps on average, of which 20.54 increased the distance to food. There was no reward for doing this. On open ground the same brains took 29.39 steps on average. They found all the meals behind a single wall or a corner.

![Each column on the left shows the same brain with different routes available. The top and bottom results split into two groups of nineteen and five. On the right, reversing the two scent tips is much more damaging than exchanging the two feeler contacts.](../results/detours/detours.png)

## What cues mattered?

We made both horizontal pieces 1.15 units longer than ordinary, still short enough to get around. We changed one source of information per test. Every comparison kept the real solid wood in place. Hiding contact leaves the body just as capable of getting stuck.

| Change on deeper ground | Meals out of 12,288 | Reached | Range per brain, out of 512 |
| --- | ---: | ---: | ---: |
| None | 12,275 | 99.89% | 509–512 |
| Exchange left and right touch | 11,960 | 97.33% | 466–512 |
| Reset the four neuron inputs from the past each step | 11,113 | 90.44% | 217–509 |
| Hide contact along both feelers | 2,816 | 22.92% | 75–212 |
| Hide the outcome of blocked steps | 2,415 | 19.65% | 5–263 |
| Hide all three scent readings | 163 | 1.33% | 0–44 |
| Hide all contact | 0 | 0% | 0 |
| Exchange left and right scent | 0 | 0% | 0 |

Contact was essential in this test. Knowing *which* feeler touched wood was less important than keeping the two chemical signals on their usual sides. A high score with touch reversed is consistent with the circuit using contact mainly to notice wood. That observation does not identify a single rule in the network.

**Two different uses of the past.** Compare [beetle 22](https://26medias.github.io/artificial-life/detour.html?brain=351022&layout=deep&field=1&sense=no_recurrence) and [beetle 20](https://26medias.github.io/artificial-life/detour.html?brain=351020&layout=deep&field=1&sense=no_recurrence) on clearing 1. Choose **Restore senses** on each. With the past hidden, one runs out of energy while the other eats on step 99. With the past restored, both eat. We chose these two after seeing the extremes in the table. Even with these four values erased, the body retains its heading, position and last collision.

## What actually learned?

The programmers supplied chemical and contact receptors, the energy budget, solid wood and the ability to turn and take a step. The [brain diagram](../DETOUR.md#follow-one-signal) shows how six local readings and four numbers from the previous decision lead to one steering request. The brain has no coordinates, object labels, map, bearing to food, remaining step counter or instruction to follow a wall. A blocked move turns in place. The physics doesn’t slide the animal along a surface.

**Offline training** tried 256 sets of connection values per round. Each faced the same 48 fresh fields. The score was zero for missing a meal, otherwise `1 − 0.5 × (step − 1) / 120`. The best 24 helped set the center and spread of the next round. After 100 rounds we took the center, regardless of performance. [Rewind this search.](https://26medias.github.io/artificial-life/detour.html#training)

For each training seed, one search faced open ground, walls and ordinary pockets. Another got the same initial search draws, starting poses, berry positions and evaluation budget on open ground alone. All 24 open-ground controls reached all 512 meals on open ground. They reached **zero** on every barrier shape with unaltered senses. Adding receptors and a working ability to follow scent did not by itself produce the tested detours.

**During each walk** the four neuron values can change. The connections stay fixed. Individuals start each walk with those four values cleared. The experiment measures neither learning between trips nor inheritance in a breeding population.

## What the test leaves open

- The creature can’t know which log is long at the start. We did not establish whether it still had enough time to return after finding out. The result shows a predictable failure with this budget. It cannot decide whether the animal can plan.
- The same berry always emits the same kind of smell. Scent crosses wood without attenuation. Wind, gaps, competing emitters, curved wood or a moving meal could change the result. The ground editor lets you try some new layouts. They are outside the measured sample.
- The split of nineteen and five describes these training runs. The top is a screen direction in this setup. We have no evidence that this is a universal preference or an analogue of biological handedness.
- These beetles forget between trips. In [the next study](return-trips.md), a second memory survives the reset. [Try giving a beetle another chance.](https://26medias.github.io/artificial-life/again.html)

## Check the evidence

[Protocol and training seeds](detours-design.md) · [All training histories](../results/detours/controllers/) · [Per-brain counts](../results/detours/cases.csv) · [Summary](../results/detours/summary.json) · [Raw trial records](../results/detours/trials.json.gz)

Use a full checkout and the [Python environment](../README.md#reproduce). The analysis and chart use `requirements-figures.txt`. The first command rebuilds all 52 final weight vectors from the archived candidate scores, including both control conditions and the development pair. The second recalculates first arrivals, route, steps away and blocked steps in double precision for every trip. It checks each movement against a separate segment intersection calculation.

```bash
python -m alife.experiments.detours --mode audit --out results/detours
python -m alife.experiments.evaluate_detours --root results/detours --check
python -m tools.detour_report
python -m tools.plot_detours
python -m tools.export_detours --check
node tools/check_detours.cjs
python -m unittest tests.test_detours
node --test tests/detour.test.cjs
```

The compressed JSON stores one sequence of bytes per measurement in field order, encoded as base64. Zero means no arrival or no crossing on a successful trip. Side 1 means top and side 2 means bottom. The counts in `cases.csv` sum steps away and blocked steps on successful trips only. Use `tools.detour_report.decode` to read the failed trips too.

**A numerical limit.** Including the controls and the two pilots, the independent JavaScript implementation agreed with Python on whether food was reached, the arrival step and the successful side in all **412,672 trips** spanning 42,471,013 steps. Five unsuccessful walks disagreed on secondary movement counts. All five were the open-ground control for seed 351011 with scent tips reversed, on zero-based indices 28, 167, 175, 322 and 336. None is in the 24 clearings offered by the website.

Replaying the original motor commands in JavaScript reproduced the original counts on those five paths. Evaluating one step at a time from the original states gave a largest numerical discrepancy below `6.1 × 10⁻¹⁵`. Small differences can accumulate through feedback. The browser always runs its own network. The study uses the Python trajectories.

To repeat the search from scratch on a suitable CUDA installation, use a separate output directory. The original RTX 3080 runs repeated exactly, including the checksums of every batch of first-arrival steps. On other hardware, arithmetic can change the ranking of candidates and later training can diverge.

```bash
python -m alife.experiments.detours --device cuda
python -m alife.experiments.detours --device cuda --mode repeat
python -m alife.experiments.evaluate_detours
python -m tools.detour_report --root runs/detours
python -m tools.plot_detours --root runs/detours
```
