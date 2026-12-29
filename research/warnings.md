# Would a parent's warning help a newborn?

[Watch Pebble](https://26medias.github.io/artificial-life/colony.html) · [Artificial Life](../README.md) · [Study 112 in the log](README.md#112--would-a-parents-warning-help-a-newborn) · [Plan](warnings-design.md) · [Glossary](../GLOSSARY.md)

A coral visitor bit a parent. We gave its newborn a copy of that warning, then let it live for 100 steps in a crowded pond. We also ran the same newborn in the same pond with an empty memory.

**When coral was still dangerous, the warning reduced the chance of a bite from 15.29% to 5.64%. When danger switched to blue, the same warning raised it from 5.59% to 8.21%.** This is a test of giving a newborn a piece of information. We chose what to copy.

## Watch one family

<a href="https://26medias.github.io/artificial-life/colony.html">
  <picture>
    <source media="(max-width: 680px)" srcset="../results/guide/narrow/family.png">
    <img src="../results/guide/family.png" alt="A coral visitor bites a parent. Its newborn Pebble inherits a movement network and a slightly different sight range. The parent&#x27;s alarm and memory stay private.">
  </picture>
</a>

Try [switching danger to blue](https://26medias.github.io/artificial-life/colony.html?danger=blue). Pebble on the right starts with the warning. The visitor that hurts it changes, and so does which copy gets hurt.

We searched for an example that would make this easy to see. **Only 12 of 1,949 newborns in the independent test showed the entire reversal in this direction.** For most, being given the warning made no difference to whether they were bitten. A different path through a crowd can still lead to the same outcome.

## What changed?

We started 2,048 colonies. At the earliest possible birth time, 1,949 had a baby whose parent had already been bitten. We chose one qualifying baby per colony by its number, before seeing its future. The other 99 colonies had no such baby. This selects families that managed to have offspring early despite at least one injury.

We made six copies of each colony at that instant. Only the selected baby's warning and the color that could inflict injury varied. A visitor of either color can approach and touch the baby. Only the dangerous color can bite, and even then the bite is uncertain.

| Who could bite after birth? | No warning | Warn about coral, as the parent would | Warn about blue instead |
| --- | ---: | ---: | ---: |
| Coral | 298 babies bitten (15.29%) | **110 (5.64%)** | 397 (20.37%) |
| Blue | 109 babies bitten (5.59%) | 160 (8.21%) | **40 (2.05%)** |

Each cell follows the same 1,949 newborns for 100 decisions. We count each baby at most once, even if bitten repeatedly. Read across a row. The two rows start with different exposure to danger. Parents had already met coral visitors, and their babies were born nearby. We did not balance how often a baby would encounter each color.

Warning about blue instead helps under the opposite circumstances. This makes it hard to explain the result by a general increase in caution alone. The color in memory matters.

## Who gained and who lost?

Net changes can hide a cost to some families. Here we compare each baby with its own copy. “Helped” means the ordinary baby was bitten and the one with the parent's warning was spared. “Hurt” means the reverse.

| Which color could bite? | Helped | Hurt | Both bitten | Neither bitten | Reduction in babies bitten |
| --- | ---: | ---: | ---: | ---: | ---: |
| Coral | 220 | 32 | 78 | 1,619 | 9.65 percentage points [8.11, 11.24] |
| Blue | 40 | 91 | 69 | 1,749 | −2.62 points [−3.75, −1.44] |

The [planned comparison](warnings-design.md#what-will-count) asks how much of the benefit disappears when the environment changes. The difference was **12.26 percentage points** [10.42, 14.16]. We calculated this before rounding either row. Brackets show descriptive 95% intervals from resampling entire colonies, keeping the six outcomes together. The same five movement networks power all the worlds. These intervals describe variation across worlds with these brains.

We also compared the blue warning with an empty memory. It increased injuries by 5.08 points [3.69, 6.46] while coral remained dangerous and reduced them by 3.54 points [2.57, 4.52] after the switch.

### What did the warning cost?

All focal babies survived these 100 steps. When coral remained dangerous, the average baby spent 22.07 steps feeding without a warning and 21.06 with the parent's warning. After the switch it spent 22.29 and 20.98 steps feeding, respectively. Feeding time counts any intake, including a small amount of poorer food. We have no evidence here of a lifetime survival or reproductive gain.

<details>
<summary>See all five movement networks and counts of repeated bites</summary>

Each entry below counts babies with at least one bite, in the order **empty / coral warning / blue warning**. The network names identify different training runs from the [original conditioning study](../METHODS.md).

| Movement network | Babies | Coral dangerous | Blue dangerous |
| --- | ---: | ---: | ---: |
| cost4, seed 1 | 123 | 6 / 4 / 20 | 1 / 9 / 3 |
| cost4, seed 2 | 725 | 145 / 50 / 185 | 57 / 67 / 18 |
| cost4, seed 5 | 634 | 127 / 45 / 149 | 45 / 67 / 16 |
| varied speed, seed 1 | 260 | 6 / 5 / 19 | 4 / 7 / 2 |
| varied speed, seed 3 | 207 | 14 / 6 / 24 | 2 / 10 / 1 |

Most of the reduction came from the two most common networks. We did not randomly assign brains to newborns. The founder identities, early births and parent injuries affect the mix.

Counting every bite, including repeats, gives 323 / 122 / 431 when coral was dangerous and 118 / 169 / 45 after the switch. The [complete summary](../results/warnings/summary.json) includes feeding totals and the paired changes under the opposite warning.

</details>

## What a warning does in this model

The [colony's attention rule](../docs/ecology.js) ranks visible visitors using their distance and whether their color matches the warning. A [trained steering network](../docs/controller.js) receives measurements for a selected visitor, plus information about food, the body and the recalled cue. A different warning can change both which visitor the creature tracks and how it swims. All babies can acquire new memories after birth. The visitor's pursuit, birth timing and the way contacts update memory follow rules we wrote.

Every qualifying parent was bitten by coral. A programmer who gave **every** baby a coral warning would reproduce the copying treatment for these newborns. We have not established any advantage of learning from a particular parent, a mechanism for teaching offspring, or evolution of that mechanism. [A separate study](disposition.md) lets inherited connections change through selection while personal memories stay private.

The six worlds start from identical random generator states. Once a path diverges, visitor targets, meals and the order of subsequent random draws can all change. The measurements include those effects of living in a shared world.

## Reproduce

The [selected family](../ECOSYSTEM.md#pebbles-family) and the [first 512 colonies](../results/warnings/pilot.csv) helped design the study. They are excluded from the [fresh test](../results/warnings/replication.csv). The plan was published [before running the fresh colonies](https://github.com/26medias/artificial-life/commit/483c6d2).

We ran all 2,048 test colonies a second time with the same starting conditions. Every recorded outcome and the rebuilt summary matched exactly. That checks reproducibility. It doesn’t add any new families to the estimate.

With Node.js 24 and Python with NumPy available, run from the repository root. The first command runs a single family. The two larger batches can take several minutes each.

```bash
mkdir -p runs/warnings
node examples/colony-family.cjs 95 1 36
node examples/colony-family.cjs 20001 512 > runs/warnings/pilot.json
node examples/colony-family.cjs 30001 2048 --control > runs/warnings/test.json
python -m tools.warnings_report --pilot runs/warnings/pilot.json \
  --replication runs/warnings/test.json --out runs/warnings
```

To recompute the estimates directly from the saved CSV files, run `python -m tools.warnings_report`. Each row gives the world number, the newborn's identifier, the parent and the movement policy. A missing newborn means no eligible birth. A blank `firstBite` in an eligible row means no injury. `feeding` counts steps, `bites` counts individual injuries and `alive` is one if the baby survived. The report used NumPy 2.5.5 and 32,768 resamples with seed 112095.
