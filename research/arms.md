# Do more arms help, or just more ways to choose a meal?

[**Try eight arms**](https://26medias.github.io/artificial-life/build.html?arms=11111111) · [Research log](README.md#115--do-more-arms-help-or-just-more-ways-to-choose-a-meal) · [Test plan](arms-design.md) · [Body diagram](../BODY_PLAN.md) · [Glossary](../GLOSSARY.md)

Give a hungry animal eight arms instead of four. It can reach more patches of food. But something else changes inside its brain. It has **eight ways to eat and only one way to wait**. Could extra chances to pick a meal explain why it lives longer?

**Extra arms helped most when the animal was stuck in one place and food grew back slowly.** In that setting, animals with eight arms lived **6.19 steps longer** than animals with four arms and twice as many ways to use them. Let the animal walk to its meals and that advantage shrank to **0.97 steps**.

![Four arms with double weight and eight arms with regular weight both gave a 44.8% chance of eating on the first decision. The four-arm animal lived 25.96 steps on average, versus 32.15 with eight arms.](../results/arms/arms.png)

## What does one more arm change?

[Open the editor](https://26medias.github.io/artificial-life/build.html?step=4#chance). Nori’s arms A, C, E and G each measure the surface under their tips. The brain gives each one a share of a bar. Waiting gets a share too. The animal draws a random number to choose a segment of the bar. Adding arm B can move the boundary between E and G even when B never opens.

To isolate that effect, imagine offering a new button for each of Nori’s four arms. Each button does exactly what its twin does. The animal still sees four patches at most, and can still take only one meal at a time.

| Condition | What it can do | If every option got an equal score |
| --- | --- | --- |
| **Four** | Use one of four arms or wait | Eat 4 times out of 5 |
| **Double** | Same body. Two copies of each feeding command | Eat 8 times out of 9 |
| **Eight** | Four new arms, each between two of the originals | Eat 8 times out of 9 |
| **Half** | Eight arms with half weight per arm, equivalent to two ways to wait | Eat 8 times out of 10 |

Those fractions illustrate the mechanism. The real brain favors some options over others. It [trained on survival with two openings](hunger.md), then we [transferred it to a flat landscape](roaming.md). Its learned weights stay fixed. The scores change as it senses new surfaces, gets hungry and remembers meals.

## The same appetite can lead to a different fate

For each of six separately trained brains, we used the same 4,096 starting worlds. All four treatments shared surface properties, starting positions, bodily reserves, measurement noise at matching tips and the stream of random choices. The first column is the **probability the brain assigned** to eating, averaged over those starts. The other columns count what actually happened.

| Rooted body, slow regrowth | Eat on step 1 | Steps lived | Alive at 48 | Starved | Too injured |
| --- | ---: | ---: | ---: | ---: | ---: |
| Four | 40.28% | 25.98 | 36.31% | 43.01% | 20.68% |
| Double | 44.79% | 25.96 | 36.33% | 41.72% | 21.95% |
| Eight | 44.81% | 32.15 | 54.65% | 23.10% | 22.25% |
| Half | 40.30% | 32.24 | 54.63% | 24.24% | 21.13% |

Look down the Double and Eight rows. The chance of eating on the first step was almost identical **on average**. The striking change came later. With eight arms the share that starved fell from **41.72% to 23.10%**. Deaths from injury were similar. Giving the animal the same four arms twice changed feeding probability but had little effect on mean lifetime.

### When is an extra arm worth less?

An empty patch recovers a quarter of its missing food each step in the slow setting. Fast regrowth completely refills it before the next choice. A walking animal moves onto a patch when it eats, bringing different ground into reach. A rooted one stays put.

| Setting | Four | Double | Eight | Half | Eight minus Double, with 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rooted, slow | 25.98 | 25.96 | 32.15 | 32.24 | +6.19 [3.98, 8.29] |
| Walking, slow | 37.19 | 36.87 | 37.83 | 38.15 | +0.97 [0.57, 1.40] |
| Rooted, fast | 38.22 | 37.98 | 38.61 | 38.88 | +0.64 [0.33, 0.92] |
| Walking, fast | 37.18 | 36.78 | 37.66 | 38.04 | +0.88 [0.45, 1.35] |

All numbers are steps out of 48, counting a step if the animal was alive when it started. We calculated differences before rounding. The [planned primary comparison](arms-design.md#what-to-measure) is the first row. Other comparisons are secondary.

For the rooted, slow setting, Eight outlasted Four by **6.17** steps [3.95, 8.22]. Doubling the weight on four arms changed mean life by **−0.02** [−0.10, 0.06]. Giving eight arms half their usual weight still bought **6.26** steps [4.04, 8.35] over Four.

[All results by brain](../results/arms/networks.csv) include outcomes for each setting. In that file, `limited_anchor` means rooted and slow, `limited_stride` walking and slow, `anchor` rooted and fast, and `stride` walking and fast. `active` counts decisions, `first` is the chance of eating on the first decision and `both` counts simultaneous starvation and fatal injury. The latter never occurred in these trials.

### How consistent was the main result?

| Network | Four | Double | Eight | Half | Eight minus Double |
| --- | ---: | ---: | ---: | ---: | ---: |
| 187103 | 22.57 | 22.55 | 31.33 | 31.42 | +8.78 |
| 187104 | 32.96 | 32.90 | 34.80 | 34.90 | +1.90 |
| 187105 | 24.03 | 24.04 | 30.84 | 31.15 | +6.80 |
| 187106 | 22.61 | 22.58 | 30.89 | 31.01 | +8.30 |
| 187107 | 22.27 | 22.09 | 30.63 | 30.73 | +8.54 |
| 187108 | 31.44 | 31.58 | 34.43 | 34.24 | +2.85 |
| 187101, pilot | 29.51 | 29.59 | 33.10 | 33.27 | +3.51 |
| 187102, editor | 21.69 | 21.80 | 30.23 | 30.19 | +8.43 |

Each follow-up network contributed one vote. We resampled these six networks 32,768 times with replacement, keeping each set of paired worlds together. The intervals describe variability across these training runs. They exclude the pilot and editor brains. The editor uses a separate set of sixteen worlds.

## What can we learn from this?

The same controller can look more inclined to eat just because a host offers more ways to eat. This matters when moving a policy between bodies or game engines. Compare **what a body can reach** with **how many ways it has to select each movement**.

The extra survival time here is consistent with access to a wider food supply. The additional arms also change the sensory readings and how they combine inside the brain. Walking changes later positions. The comparison cannot untangle all those effects. First-step averages can also hide differences from world to world. And these arms cost nothing to grow. We chose their number. Which anatomy selection would favor is a different question.

## Reproduce and inspect

Use the [full Python checkout](../README.md#reproduce) with the plotting dependencies. The study uses the CPU. The commands below write to a new run directory.

```sh
python -m alife.experiments.arms
python -m alife.experiments.arms --mode replay
python -m alife.experiments.arms --mode repeat
python -m tools.arms_report --root runs/arms
python -m tools.plot_arms --root runs/arms
diff results/arms/networks.csv runs/arms/networks.csv
```

The [experiment](../alife/experiments/arms.py) uses eight batches of 512 starts, seeds 336101 to 336108. Across all eight networks, four settings and four conditions that gives **524,288 lives**. For each arm it multiplies the weight by adding the logarithm of the multiplier to the score before normalization. At every adjusted decision it independently duplicates the appropriate commands, adds up the resulting probabilities and checks that the regulator and recall signals agree. The largest probability discrepancy was below 0.00000034.

[Saved traces](../results/arms/traces/) contain a digest of the network, every physical feeding command, first-step probabilities averaged within batches, and population totals after each step. `replay` rebuilds movement, depletion, regrowth, stores and deaths from commands without asking the network. `repeat` reruns every choice and compares the entire record. The two checks address different possible mistakes. To verify the published traces directly, add `--out results/arms` to the replay and repeat commands.

[Estimates and intervals](../results/arms/summary.json) · [Analysis](../tools/arms_report.py) · [Tests](../tests/test_arms.py) · [Body editor](https://26medias.github.io/artificial-life/build.html)
