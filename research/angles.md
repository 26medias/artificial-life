# Can a useful body shape become a trap for its descendants?

[Watch the third bite](https://26medias.github.io/artificial-life/lineage.html) · [Pick an ancestor](https://26medias.github.io/artificial-life/lineage.html#families) · [Original plan](angles-design.md) · [Measurements](../results/angles/) · [Glossary](../GLOSSARY.md)

**A little animal takes thirteen harmless meals in a row. It dies of hunger with perfect health.**

Its body has two arms. At the end of each is a mouth that can feel the surface underneath. A bite pulls the animal to that patch. With the arms pointing opposite ways, switching mouths brings the creature straight back to its previous meal.

The brain can remember that a patch was harmless. It has no sense for how much food has grown back. What happens to families with this body when we slow the regrowth of food?

<a href="https://26medias.github.io/artificial-life/lineage.html">
  <picture>
    <source media="(max-width: 680px)" srcset="../results/guide/narrow/inheritance.png">
    <img src="../results/guide/inheritance.png" alt="The same brain controls two opposite arms. At the third bite, one patch has regrown 2.19 food and the other 1.17. Each step costs two. Longer lives give an animal more chances to pass on its arm angle.">
  </picture>
</a>

## How to see it happen

1. [Watch two copies on shore 21.](https://26medias.github.io/artificial-life/lineage.html) The first two bites each bring in five food. On step 3, both return to the first patch. Look at the energy bars.
2. On the fast shore **2.19 food** has grown back. That covers the cost of the step. On the slow shore there’s **1.17 food**. The animals make the same thirteen choices. The creature on the right exhausts its reserves. The one on the left lives through all 48 steps.
3. Choose **Move the food**. Keep slow regrowth but add a current. Food now moves across the ground. The animal can revisit the same patch and find a new meal. Both survive.
4. [Follow the descendants.](https://26medias.github.io/artificial-life/lineage.html#families) Choose **Replay**. Gold marks the bodies with opposite arms. Pick any creature to see its family and watch recorded meals.

This shore was picked for clarity. The two lives explain how the effect could happen. To find out how often, we have to count whole populations.

## What survives across generations?

The creatures start with one of four angles between their arms. **Only this angle is inherited.** Every animal gets the same trained [feeding brain](hunger.md) within a run, an empty contact memory and a fresh shore of its own. It can wait or bite with either arm. Its brain receives local surface readings, the result of its last meal and two internal measurements, energy and health.

Each group starts with 64 animals, 16 of each shape. We pick 64 parents with replacement. A creature that lived 40 steps has twice the chance of being picked as one that lived 20. A child copies the angle, with a 4% chance of switching to one of the other three. Repeat 24 times. The final generation is counted at birth.

After the pilot and the brain used in the browser, we repeated this procedure with **six more independently trained brains**, 16 groups per brain. At the last count, **39.0%** of the animals on fast shores had straight arms. On slow shores, only **3.4%** did. The gap went in the same direction for all six brains.

![The straight shape starts at 25 percent in every group. Its share falls below 5 percent when food returns slowly. The fast-shore results vary from about 25 to 78 percent.](../results/angles/inheritance.png)

That wide spread matters. In two runs the straight shape barely changed in frequency on the fast shore. Even when we gave all parents equal chances, ignoring lifetime, some families grew and others disappeared. **The clearest result is the loss of straight bodies on slow shores.** Fast regrowth alone gives less certain evidence for a general advantage over chance.

## One family can change the picture

[Watch baby 55](https://26medias.github.io/artificial-life/lineage.html?group=1&tree=quarter&born=1&member=55#families) in the first group with Nori’s brain. Its parent, number 57, had arms at 90°. A mutation gave the baby opposite arms. It lived 48 steps and left four children.

[Trace its family in two worlds.](https://26medias.github.io/artificial-life/lineage.html?group=1&setting=drift&follow=both&born=1&member=55#families) The white line counts relatives. The gold line counts bodies with opposite arms.

| What happened to baby 55? | Fast regrowth | Slow with a current |
| --- | ---: | ---: |
| Decisions lived | 48 | 48 |
| Children | 4 | 2 |
| Descendants alive at the final count | 51 | 3 |
| Of those, how many still had opposite arms? | 44 | 3 |
| All straight bodies in the group, including other families | 54 | 51 |

The very same sequence of 48 actions led to two very different family histories. A parent’s odds depend on everyone else’s lifetimes, and there’s chance in every birth. Later generations also face different food supplies. This branch was selected after looking through the records. It illustrates why counting a **trait** and counting a **lineage** answer different questions. It cannot tell us how much of the difference came from luck.

## Was the shape itself responsible?

A family that happened to receive good starting places could look successful for the wrong reason. So we took the four shapes out of their family trees and tried each one on the **same 2,048 fresh shores** per brain, with the same orientation, materials, noise and draws for selecting actions. These tests include all four shapes, even if a group had already lost one.

![Straight arms often bring a body back to a recent patch. Moving the food keeps the number of returns high and restores most of the lost lifetime. Bent bodies live about 33 steps under all three conditions.](../results/angles/returns.png)

For straight bodies the average fell from **34.18 steps to 19.57** when regrowth slowed. The change for each bent shape was less than 0.05 steps. On slow ground, 75.1% of straight bodies died of hunger alone. With a current, that fell to 12.8%, even though they often repeated the trip.

The return measure asks whether a meal came from the same grid cell as the meal two bites earlier. It includes trips with a wait in between. For example, the six follow-up brains on fast shores returned on 228,416 of 281,611 eligible meals. Longer lives contribute more meals. The measure says nothing by itself about a mental map.

| Opposite arms on fresh shores | Mean steps | Alive after 48 | Hunger alone | Injury alone | Repeat visits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fast | 34.18 | 60.0% | 12.5% | 27.5% | 81.1% |
| Slow | 19.57 | 6.5% | 75.1% | 18.4% | 71.8% |
| Slow with moving food | 33.82 | 59.9% | 12.8% | 27.3% | 81.5% |
| Slow with roots | 9.04 | 0.0% | 87.9% | 12.1% | 74.0% |
| Slow with recall hidden | 26.51 | 24.3% | 48.2% | 27.5% | 51.0% |

One animal in the last row reached zero in both health and energy at once. The [per-brain measurements](../results/angles/fresh.csv) count those deaths separately. All settings repair one health unit per step. A harmful surface costs as much health as the food taken from it.

**Keep the body still.** Now the two feeding tips stay over the same two spots. Every shape lasts about nine steps. The selective disadvantage of opposite arms largely vanishes.

**Block access to remembered contacts.** The animal still gets the last bite’s feedback. With opposite arms it returns less often and lives longer on average. The bent bodies live a little less long. The gap between shapes narrows but persists. Geometry can set up a return trip even if no memory directs it.

## All the groups

The table gives the percentage of bodies with opposite arms in generation 24, pooled over 16 groups of 64 per brain. The first two runs helped develop the experiment. The averages and intervals below exclude them.

| Brain | Fast | Slow | Moving food | Rooted | Recall hidden |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pilot 187101 | 27.25 | 3.52 | 20.41 | 34.67 | 2.64 |
| Browser 187102 | 75.29 | 3.91 | 76.76 | 24.51 | 7.03 |
| 187103 | 78.42 | 3.81 | 84.38 | 23.34 | 8.01 |
| 187104 | 27.25 | 4.10 | 26.76 | 30.18 | 7.42 |
| 187105 | 47.27 | 2.64 | 26.37 | 28.71 | 8.69 |
| 187106 | 24.71 | 4.10 | 23.63 | 20.12 | 9.18 |
| 187107 | 25.39 | 1.95 | 26.07 | 26.27 | 13.09 |
| 187108 | 30.96 | 3.81 | 21.00 | 22.46 | 4.59 |
| **Six follow-ups** | **39.00** | **3.40** | **34.70** | **25.18** | **8.50** |

Each angle started at 25%. The final shares below are percentages. [Follow every shape over time](../results/angles/history.csv) or [see each group’s final counts](../results/angles/populations.csv). Network 0 in those files denotes the single equal-chance comparison. That comparison requires no brain or simulated meals.

| Final composition | 45° | 90° | 135° | 180° |
| --- | ---: | ---: | ---: | ---: |
| Fast | 17.30 | 21.37 | 22.33 | 39.00 |
| Slow | 29.41 | 38.00 | 29.18 | 3.40 |
| Moving food | 19.51 | 25.10 | 20.69 | 34.70 |
| Rooted | 20.39 | 29.59 | 24.84 | 25.18 |
| Recall hidden | 30.58 | 29.82 | 31.10 | 8.50 |
| Equal chance | 27.34 | 26.17 | 20.02 | 26.46 |

### How far can we take the result?

The [planned comparison](angles-design.md#what-would-count) was the percentage with opposite arms on the fast shore minus the percentage on the slow shore. The difference was **35.60 percentage points**. The descriptive 95% interval was **23.01 to 52.51**. We sampled sets of six follow-up brains with replacement 32,768 times, keeping both treatments and all groups together for each brain. The limits are the 2.5th and 97.5th percentiles. The groups share the starting worlds and random streams across brains, so this estimates variation across the trained brains conditional on those worlds.

Against the common equal-chance result of 26.46%, the fast condition differed by +12.53 points (−0.07 to +29.39), and the slow condition by −23.06 (−23.73 to −22.46). These intervals hold the neutral comparison fixed. They omit uncertainty from drawing another set of neutral families. [All planned comparisons](../results/angles/summary.json) include the individual differences.

The cells form an eight-by-eight wrapping grid. Tips reach 1.2 cell widths and the body keeps its orientation. A full cell holds five units. After two refills a depleted patch contains `5 × (1 − (1 − r)²)` food. For `r = ¼` that’s 2.1875. For `r = ⅛` it’s 1.171875. The cost is two per decision, including a wait. The calculation explains the selected example exactly. It does not dictate which arm the brain opens. Moving food can also change later choices.

We supplied the four possible angles, the energy rule, the training procedure and the way lifetime determines reproduction. Animals never meet, share a patch, choose a mate or pass on memories. No angle, map, remaining supply or instruction to return goes into the brain. The changing frequencies show selection under these rules. They leave open whether a different nervous system would learn to avoid revisiting an empty patch.

## Reproduce it

For the short version, [download the kit](https://26medias.github.io/artificial-life/creature-kit.zip), unzip it and run `node examples/lineage.cjs`. The example traces the two histories above and runs the neural network on shore 21. [Read the JavaScript.](../examples/lineage.cjs)

For the full experiment, use the [project setup](../README.md) with PyTorch, NumPy and Matplotlib. Run from the repository root. All eight trained networks are included. The run uses one CPU thread per process.

```sh
python -m alife.experiments.angles
python -m alife.experiments.angles --mode replay
python -m alife.experiments.angles --mode repeat
python -m tools.angles_report --root runs/angles
python -m tools.plot_angles --root runs/angles
```

The [runner](../alife/experiments/angles.py) simulates 983,040 individual lives in the family trees and 327,680 fixed-body tests. The recorded [commands and parent links](../results/angles/generations/) reproduced the observed lifetimes, repeat visits, deaths and final groups. A second run including the neural decisions reproduced all 40 network and environment records. The [analysis](../tools/angles_report.py) independently reconstructs the parent draws and mutations from the lifetimes.

To check the browser against the published records, run `python -m tools.export_angles --check` and `node tools/check_angles.cjs`. The browser uses the first 32 fresh shores for all four angles and five conditions. Its 14,945 decisions across 640 lives matched the Python actions. The family viewer replays 2,874,195 recorded actions from 122,880 lives with one trained brain, preserving the original physical outcomes. The colors distinguish materials for the viewer. The replay never feeds those drawing colors back into a network.

[Research log](README.md#116--can-a-useful-body-shape-become-a-trap-for-its-descendants) · [What adding an arm changes](arms.md) · [Why memory can hurt](roaming.md) · [Build a different body](../BODY_PLAN.md)
