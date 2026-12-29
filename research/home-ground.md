# Does an inherited response help a family on familiar ground?

[Artificial Life](../README.md) · [Study 106 in the research log](README.md#106--does-an-inherited-response-help-a-family-compete-on-familiar-ground) · [Glossary of evolution](../GLOSSARY.md#evolution)

> Recognizing a food that helped your ancestors might matter most when you have to reach it before a rival does. We can change which materials cause injury and count how much time each family lives on the same ground.

Imagine two families living among the same four kinds of food. Two of the foods cause injuries. One family has inherited a slight tendency to approach certain colors. The other starts with that part of its brain disconnected. Both can learn from their own meals.

**The first family lost ground when we reversed which foods hurt.** The difference in its share of time alive was **3.16 percentage points** in the original worlds and **2.91 points** in a repeat with new family histories. It was harder to show that the family consistently beat its rival at home, or that the effect depended on its ancestors experiencing a reliable warning color.

[What a newborn can inherit](disposition.md) · [Plan, pilot and repeat](home-ground-design.md) · [How to read these numbers](../GLOSSARY.md#numbers) · [Try a simpler change of food in the population lab](../VIVARIUM.md)

![Families with the inherited connections contributed a larger share of decisions at home than after reversal. The comparison with ancestors that experienced random effects was inconclusive.](../results/home-ground/home-ground.png)

## What counts as winning?

Count one decision for each animal alive at the beginning of each step. Include the founding animals and every descendant. If the first family makes 520 decisions and the other makes 480, its share is 52%. A family can gain share through longer lives, more children, or both. A large share can occur even in a world where everybody eventually dies.

We repeated each contest with the starting positions exchanged. For example, a family that has 55% of decisions in the first arrangement and 49% in the second scores 52% for that world. A contest between two genetically identical sides always gave **50%** after this exchange. The family label was invisible to the animals.

## What did we change?

Start with a population that has already lived for 2,048 steps. When a child was born during that history, a small mutation could change how light from a surface affected its steering. This built on a shared, previously trained brain. In one set of populations each appearance had a predictable effect. In the other, effects varied randomly.

For each surviving population, choose six donors, allowing repeats. Use each donor twice to start a new contest. One copy gets its inherited set of 18 connections. Its rival gets zeros in those places. Each side has six founders. They share a world with room for sixteen animals and can have children that inherit their connections exactly. Everyone starts without personal memories. Both sides see the same kinds of objects and can learn from contact.

Let them compete for **512 steps** in three settings.

- **Home.** The four appearances and their effects match the stable ancestral environment. The positions and movements are new.
- **Reversed.** The same four appearances return. Every previously safe food now causes injury and every previously harmful one is safe. We checked that the animals’ actions agreed with the home run until a consequence could differ.
- **Unfamiliar.** We draw four new appearances and keep the original assignment of effects.

## Do they win at home?

These shares compare the family carrying inherited connections with its relatives whose connections were set to zero. The ancestors experienced stable effects. Each interval summarizes uncertainty across seven separately trained brains.

| Where they compete | Original histories | Fresh histories |
| --- | ---: | ---: |
| Home | 51.61% [49.20, 53.88] | 52.55% [50.26, 54.67] |
| Reversed | 47.72% [44.99, 50.54] | 48.87% [45.47, 52.35] |
| Unfamiliar | 46.99% [44.79, 49.33] | 47.28% [44.38, 49.97] |

The original interval at home includes an even split. Unfamiliar food put the inherited family below half in both sets of worlds. This is consistent with a response that is useful under particular visual conditions and costly elsewhere.

Why might a family grow despite taking damage? In the fresh home contests its members accounted for **156.4 births** per source world versus **140.3** for their rivals. They also suffered **281.4 injuries** versus **244.2**. These are totals over whole families. More animals have more opportunities to eat or be hurt. The figures alone cannot say which decisions caused the family to grow.

## Does reversing the effects make a difference?

The main test compares **the same family at home and after reversal**. The shares above use worlds with surviving donors. The differences below include all 96 sources per brain. A source with no survivors cannot start a contest and contributes zero to the difference. That is why subtracting the first two rows above gives a slightly larger number.

| Inherited family’s share at home minus its share after reversal | Original, percentage points | Fresh, percentage points |
| --- | ---: | ---: |
| Stable ancestors, against zeros | **+3.16 [0.21, 6.36]** | **+2.91 [0.87, 5.29]** |
| Random effects during ancestry, against zeros | −0.67 [−2.75, 1.43] | +1.25 [−0.41, 3.09] |
| Difference between those two tests | +3.83 [−0.90, 8.85] | +1.66 [−1.03, 4.23] |
| Stable ancestors, against silent connections | +1.35 [−1.71, 4.28] | +3.01 [1.42, 4.83] |
| Random effects during ancestry, against silent connections | −1.20 [−4.09, 1.38] | +2.71 [0.91, 4.42] |

**The last row is a warning.** Each animal also carried a second set of connections that could mutate but never affected movement while the family evolved. We switched those silent connections on in the rival family for this check. With random ancestral effects the labels “home” and “reversed” are arbitrary. Yet the repeat gave a difference nearly as large as the one for stable ancestors. The difference between the two tests against silent connections was just +0.30 points [−1.42, 2.09] in the repeat.

The reversal effect against zeros appeared again. Explaining it entirely through selection for particular warning colors would require stronger evidence. Familiar appearances themselves could matter. Even for random ancestral effects the inherited family did better on the arbitrarily designated home ground than with new colors, by 1.91 points originally and 2.49 in the repeat.

## Variation across trained brains

The two sets used **the same seven brains** with fresh populations and contests. The first brain used in development, 197011, is excluded. The table gives occupied sources out of 96 after stable histories and the main difference in percentage points across all 96. Six of seven differences were positive each time, with a different exception.

| Brain | Original sources | Original difference | Fresh sources | Fresh difference |
| --- | ---: | ---: | ---: | ---: |
| 197017 | 84 | +1.29 | 80 | +3.81 |
| 197029 | 73 | +9.09 | 72 | +8.90 |
| 197037 | 88 | +0.36 | 89 | −1.45 |
| 197049 | 86 | −2.43 | 81 | +2.46 |
| 197061 | 74 | +3.00 | 70 | +1.56 |
| 197071 | 89 | +9.50 | 85 | +1.23 |
| 197079 | 64 | +1.31 | 83 | +3.89 |

Of 672 sources per condition, 558 stable and 552 random histories supplied donors in the first set. In the repeat the counts were 560 and 551. Within a brain we average over sources, then weight the seven brains equally. The brackets show pointwise 95% intervals from 32,768 paired resamples of brains. With seven brains the intervals are descriptive. They do not account for looking at many comparisons.

## Check the result

The [original](../results/home-ground/summary.json) and [repeat](../results/home-ground-repeat/summary.json) summaries contain every time point. The [analysis](../alife/analysis/home_ground.py) reconstructs both starting arrangements, counts and actions before the first contact. The checks below use the [full repository and Python environment](../README.md#reproduce).

```bash
python -m unittest tests.test_home_ground
python -m alife.experiments.home_ground --out results/home-ground --audit
python -m alife.experiments.home_ground --seed-offset 300000 \
  --populations results/disposition-check/populations --out results/home-ground-repeat --audit
python -m tools.plot_home_ground
```

To rerun the contests on the original computing setup, replace `--audit` with `--reproduce --device cuda --capture 4`. We ran both sets again on the original GPU and compared every saved event, the recorded commands and the resulting estimates. The files contain the [contest design and source history](../alife/experiments/home_ground.py) associated with each run.

---

**Related experiment** · [Can a newborn avoid something that hurt its ancestors?](disposition.md)
