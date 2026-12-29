# Does a warning help the first baby in a family?

[**Meet three generations →**](https://26medias.github.io/artificial-life/vivarium.html?family=Dew) · [How the pond works](../POND.md#watch-a-family-grow) · [Plan](firstborn-design.md) · [Research log](README.md) · [Glossary](../GLOSSARY.md)

Moss has just had a baby. A red biter is already on the way. Moss remembers being hurt. Dew has never seen a biter. **What if we give Dew just that one memory?**

<a href="https://26medias.github.io/artificial-life/vivarium.html?family=Dew">
  <picture>
    <source media="(max-width: 680px)" srcset="../results/firstborn/narrow/dew.png">
    <img src="../results/firstborn/dew.png" alt="Three generations in the opening pond. At the moment Dew hatches, Moss has two memories including one of a bite. Dew has none.">
  </picture>
</a>

Choose **Try a warning**. Watch the purple baby in each pond. Dew gets bitten at the age of 1½ seconds. With a copy of Moss’s bite memory, Dew moves out of the way. Everyone escapes.

We noticed this grandchild in the opening pond. We then [wrote down a test](https://github.com/26medias/artificial-life/commit/bfbcc94) for new families. To avoid picking the most dramatic birth in each pond, we took **the first child**, even when no biter was in sight.

## What happened in other families?

We ran 1,609 families through the next attack twice. Once with a newborn’s usual empty memory. Once with a copy of its parent’s bite memory. Each time we counted who finished the attack alive and unbitten.

| Who made it through? | Empty memory | With a warning | Helped | Hurt |
| --- | ---: | ---: | ---: | ---: |
| Baby | 635 | 962 | 345 | 18 |
| Parent | 1,422 | 1,370 | 25 | 77 |
| Both animals | 448 | 723 | 302 | 27 |

A baby was **helped** if it only made it through with the warning. A baby was **hurt** if it only made it through without it. For the other 1,246 babies the answer stayed the same. A warning helped most often by preventing a bite altogether. **In 61 families, it shifted the bite from the baby to the parent.**

<a href="https://26medias.github.io/artificial-life/vivarium.html?family=Moss&amp;pond=47091">
  <picture>
    <source media="(max-width: 680px)" srcset="../results/firstborn/narrow/transfer.png">
    <img src="../results/firstborn/transfer.png" alt="One parent and child face the same attack twice. With an empty memory, Moss gets bitten. With a warning, Moss escapes and the biter catches Pip.">
  </picture>
</a>

[**Watch the bite switch swimmers →**](https://26medias.github.io/artificial-life/vivarium.html?family=Moss&pond=47091) Choose **Try a warning**. The red ring marks who gets hurt. This illustration uses the development brain, the same one as the opening pond. The numbers in the table come from seven **other** brains.

[**Try a warning that backfires →**](https://26medias.github.io/artificial-life/vivarium.html?family=Moss&pond=47115&net=F) This is one of the 18. Both animals use brain F. We still call them Pip and Moss so you can follow the parent and child. Choose **From birth** to see the time between hatching and the attack.

## Why let a family grow first?

In our [earlier experiment](two-swimmers.md) we put a second swimmer in a predator’s path. The warning helped that swimmer on average with four brains and hurt it with three. Here the animals determine where the family is when a baby hatches. **All seven brains helped more firstborns than they hurt.** A test that starts at the chase can miss much of what happens before it.

| When did the baby hatch? | Families | Baby made it through without a warning | With a warning | Change |
| --- | ---: | ---: | ---: | ---: |
| During an attack | 211 | 145 | 156 | +5.2 points |
| Between attacks | 1,398 | 490 | 806 | +22.6 points |

The two groups experienced different circumstances. Time to move, parent health, appetite, where the biter aimed and who managed to reproduce can all differ. The table alone cannot tell us which of those explains the gap. The timing comparison was exploratory.

One practical lesson for a simulation designer is to check the cost to other animals. Test the behavior in a running world as well as in situations you arrange. Neither experiment shows an animal deciding to warn anyone. **We copied the memory.** Whether a useful way of sharing it can evolve is an open question.

<details>
<summary>How we selected families and counted outcomes</summary>

We used all eight saved swimming networks in ponds 47001 through 47256. We set the development network aside. In the other seven groups of 256 starts, 89 founders died before having a baby and 94 had no child within two minutes. Every one of the remaining 1,609 parents had the required record. They are a selected group that reproduced early after an injury.

The same [world](../docs/pond-world.js) runs in a browser and in the test. Automatic fruit and attacks stay on. The brain receives light, touch and body state. It has no family labels. When a baby hatches it gets its own memory, internal state and two swimming traits that can vary from those of its parent.

At the end of the birth stroke we make two copies of the whole world. We add the parent’s record of a biter’s surface and injury to one newborn. Both copies continue without player input until the current attack ends, or until the next one ends if the baby was born between attacks. All attacks resolved within 33 seconds. A biter stops at the first bite. There is no second birth within this interval.

| Who was bitten without a warning? | Neither with a warning | Baby with a warning | Parent with a warning |
| --- | ---: | ---: | ---: |
| Neither | 421 | 11 | 16 |
| Baby | 284 | 629 | 61 |
| Parent | 18 | 7 | 162 |

The rows and columns refer to the same families. Read across the baby row. Of the 974 cases where a baby was bitten with empty memory, 284 ended without a bite after the warning, 629 still ended with a bite to the baby and 61 ended with a bite to the parent. Seven bites shifted the other way. These are injuries. **They are not counts of lives saved.** Across the 1,609 families there were 11 deaths with empty memory and 13 with the warning.

</details>

<details>
<summary>Results for each trained brain and why there are two averages</summary>

Each brain trained separately. We used one network for both generations in any given pond. The same 256 pond numbers were used with every brain.

| Brain | Families | Baby made it through with empty memory | With a warning | Change in percentage points |
| --- | ---: | ---: | ---: | ---: |
| Pip, development | 256 | 60 | 142 | +32.0 |
| A | 248 | 57 | 87 | +12.1 |
| B | 254 | 122 | 220 | +38.6 |
| C | 203 | 105 | 142 | +18.2 |
| D | 153 | 78 | 121 | +28.1 |
| E | 256 | 81 | 159 | +30.5 |
| F | 254 | 102 | 120 | +7.1 |
| G | 241 | 90 | 113 | +9.5 |

The planned result gives each of A through G equal weight. The mean improvement was **20.6 percentage points**. Resampling the seven networks with replacement 32,768 times gave a descriptive 95% interval from 12.7 to 29.1 points. It describes variation among these networks with the ponds held fixed. They share a training method and a world.

Pooling the families instead gives slightly more weight to brains with more early births. That gives 635/1,609 to 962/1,609, or **39.5% to 59.8%**, an increase of 20.3 points. The parent’s rate fell 3.2 points. The fraction where **both** finished alive and unbitten rose 17.1 points.

</details>

## Reproduce it

Run the first three commands in the [creature kit](https://26medias.github.io/artificial-life/creature-kit.zip) or a checkout with Node 24. The last two require a [Python checkout](../README.md#reproduce). The first reads all saved measurements and checks the calculations. The second repeats the simulations.

```sh
node examples/pond-family.cjs
node examples/pond-family.cjs 47091 Pip 2
node examples/pond-family.cjs 47115 F 2
python -m tools.firstborn_report --check
python -m tools.firstborn_report --replay --workers 8 --check
```

Both runs of all 2,048 ponds agreed on every recorded outcome, including birth times. The browser and the [measurement code](../tools/firstborn.cjs) use the same [comparison](../docs/pond-lab.js). A different computer can disagree on a close collision.

[Individual records](../results/firstborn/trials.json.gz) · [Families by network](../results/firstborn/families.csv) · [Timing](../results/firstborn/timing.csv) · [Summary](../results/firstborn/summary.json) · [Analysis](../tools/firstborn_report.py)

In the individual records, `bite` is 0 for neither, 1 for the parent or 2 for the baby. `survivors` adds 1 for a living parent and 2 for a living baby. The clock runs at 12 strokes per second. `tick` counts strokes from the beginning. `start` and `elapsed` count strokes from birth to the start and end of the attack. A zero start means the biter was already present.
