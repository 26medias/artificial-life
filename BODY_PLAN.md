# Can an unused arm change a life?

[**Build a creature**](https://26medias.github.io/artificial-life/build.html) · [The original animal](BLOOM.md) · [Download the kit](https://26medias.github.io/artificial-life/creature-kit.zip) · [Glossary](GLOSSARY.md)

Nori is a little animal that feeds through the tips of its arms. A tip can feel the surface under it. It can’t tell whether a patch is safe or how much food is left. Opening one arm is a gamble.

We gave a copy of Nori a fifth arm. On one shore **it never ate through that arm, yet it lived 34 steps longer**. Give it the very same arm on [the next shore](https://26medias.github.io/artificial-life/build.html?shore=2) and it dies on its first bite.

<a href="https://26medias.github.io/artificial-life/build.html">
  <picture>
    <source media="(max-width: 680px)" srcset="results/guide/narrow/build.png">
    <img src="results/guide/build.png" alt="Body editor and two runs on shore 3. The four-arm animal opens G. Its five-arm twin opens E. The new arm B never opens.">
  </picture>
</a>

## Try the change yourself

1. On [shore 3](https://26medias.github.io/artificial-life/build.html), tap the orange arm **B** to remove it. Both copies now have four arms. Watch them eat through G again and again. They starve on step 14.
2. Tap **5**. The extra arm B grows back. Press **Play**. Your copy feeds through E, then C. It lives until the test ends at step 48.
3. Choose **Try shore 2**. The new body picks C instead of E. That patch has enough food to deal five damage. Nori only has four health before this meal and heals one point each step. One bite is fatal.
4. Change the reach or let the body move. [Compare all sixteen shores](https://26medias.github.io/artificial-life/build.html#shores). Tap any pair of bars to watch both lives.

Letters keep each arm’s identity when you add or remove another. Nori’s original arms 1, 2, 3 and 4 are A, C, E and G. The animal’s orientation can change between shores. Gold beads show what an observer can see. Two tips over the same patch display the same supply. They have to share it.

## Why did the meal change?

On shore 3, B and A reach **the same patch**. The new arm adds a slightly different reading of that surface and a new action. The brain scores every arm with the same trained network. The total probability has to fit in one bar, so even a new option that goes unused can shift which other arm gets picked.

<a href="https://26medias.github.io/artificial-life/build.html?step=4#chance">
  <picture>
    <source media="(max-width: 680px)" srcset="results/guide/narrow/draw.png">
    <img src="results/guide/draw.png" alt="Five local receptors feed a system with bodily readings and contact memory. The brain scores six options. The same draw at 70.33% falls in the G segment in the original and the E segment in the edited copy.">
  </picture>
</a>

On step 4 the host draws a number from zero to one. Think of it as a mark **70.33%** along the bar.

| Body | Where the line lands | What follows |
| --- | --- | --- |
| Four arms | G covers 67.90% to 100% | G gives five food. On the next visit it has regrown only 1.25. Repeated visits can’t cover the cost of two per step. |
| Five arms | E covers 54.30% to 73.15% | E gives five. On step 7 the animal eats through C. Visiting two harmless patches gives the other one time to recover. |

This particular draw tells a good story. **How lucky was it?** [Move the line to 58%](https://26medias.github.io/artificial-life/build.html?draw=5800#chance) and both animals survive. At [95%](https://26medias.github.io/artificial-life/build.html?draw=9500#chance) neither does. We can check every possible draw at this decision by running one future for each segment. The widths of the surviving segments add up to the chance of survival if we change only that draw. Earlier history, later random numbers and the noise on each shared sensor stay fixed.

| Shore | Original | Five arms | Difference |
| --- | ---: | ---: | ---: |
| 3 | 65.1% | 70.7% | +5.6 percentage points |
| 2 | 33.6% | 25.3% | −8.3 percentage points |

These percentages describe one decision on two selected shores. With the original draws on all 16 shores, the five-arm body lived longer on five, less time on two and exactly as long on nine. Seven of the original bodies and eight of the edited ones were alive at the end. Rearranging the order in which options appear in the bar can change an individual paired story even with identical probabilities. Each body’s chance over the whole bar is independent of that display order.

This is an exploratory example. The fifth arm changes both the sensory input and the list of available actions. A single pair of runs can’t separate those effects. Extra arms and walking have no added energetic cost in this world. The network was [trained to survive with two openings](research/hunger.md). We designed these bodies ourselves. We haven’t shown that five arms are better in general or that a lineage would evolve a fifth arm.

**How much do extra arms actually help?** In a [larger test](research/arms.md) we gave four arms twice as many ways to open. That produced almost the same initial chance of eating as eight arms. The eight-arm animals still lived six steps longer on slowly regrowing ground when they couldn’t move.

## What does a body file contain?

Choose **Save body** and open `body.json` in a text editor. The example below is the five-arm animal.

```json
{
  "arms": "11101010",
  "reach": 1.2,
  "walk": false,
  "recall": true,
  "version": 1
}
```

| Setting | Meaning |
| --- | --- |
| `arms` | Eight possible attachments, A through H in order. A 1 adds both a receptor and a way to take food. At least one arm is necessary. |
| `reach` | Distance from center to tip in widths of one patch. Choose 0.8, 1.2 or 1.8. |
| `walk` | If true, eating also pulls the animal onto the sampled patch. Otherwise it stays rooted. |
| `recall` | If false, memories are still written, but the brain cannot look them up. |
| `version` | This file format uses version 1. |

The file holds the design. Each new life gets the same trained weights and its own empty memory. **Copy link** also preserves the selected shore, the decision under inspection and an edited draw. The draw changes the choice diagram only. The two original lives stay available for comparison.

## Use it in another project

In the unzipped [creature kit](https://26medias.github.io/artificial-life/creature-kit.zip), place `body.json` beside the README. With Node 24 you can compare the lives without opening a browser.

```sh
node examples/body-plan.cjs body.json
```

To inspect the actual inputs and the next movement, run the following from the kit directory or the repository root.

```js
const { test } = require("./examples/body-plan.cjs");
const plan = require("./body.json");
const animal = test(plan).runs[2];       // shore 3
const step = animal.rows[3];            // fourth decision with the example plan
console.log(step.sites);                // six readings for each attached tip
console.log(step.probabilities);        // wait, A, B, C, E, G
console.log(step.action);               // 4 selects the fourth arm, E
console.log(step.next.position);        // after the body applies the command
```

With the full repository and [Python setup](README.md#reproduce), use the same file to construct an organism in the main simulation engine.

```sh
python -m examples.body_plan body.json
python -m examples.body_plan body.json --seed 189302
```

The second command changes the starting worlds and random numbers. If you used a sparse checkout, include `results/hunger/policies`. The [Python example](examples/body_plan.py) assembles an ordinary [habitat and feeding body](alife/habitats/roaming.py), attaches the selected receptors and uses the original trained controller. To supply your own world instead, see [the input and action format](BLOOM.md#try-it-outside-the-browser).

## Check the two implementations

The browser loads [starting fields and random numbers](docs/bloom-data.json), [extra mount positions and noise](docs/body-data.json) and [shared weights](docs/feeding-brain.json). The [host](docs/body-plan.js) computes all choices and later outcomes locally.

```sh
node --test tests/body-plan.test.cjs
python -m unittest tests.test_body_plan
python -m tools.export_anatomy --check
```

The last command compares 27 plans across 16 shores with the Python engine. The 432 lives included 14,024 decisions. Both hosts agreed on every tip reading, action, contact, meal, injury, change of reserves and survival outcome. The largest difference in action probability was below 0.000002. This check covers selected plans. A separate test checks the sensory channels for all 255 nonempty arm arrangements.

[How Nori’s network works](BLOOM.md#what-is-inside-the-brain) · [Build another kind of animal](BUILD_A_CREATURE.md) · [Research log](research/README.md)

## Can a body shape run in the family?

[**Give two arms to 64 creatures →**](https://26medias.github.io/artificial-life/lineage.html#families) Keep the number of arms fixed this time. The angle between them is the only trait children inherit. At birth they have a 4% chance of growing a different shape.

<a href="https://26medias.github.io/artificial-life/lineage.html">
  <picture>
    <source media="(max-width: 680px)" srcset="results/guide/narrow/inheritance.png">
    <img src="results/guide/inheritance.png" alt="One inheritance cycle. A body determines where its tips can sample. The trained brain alternates arms, and changing the regrowth rate changes how long the body lives. Each step lived gives the parent another chance to pass on its angle.">
  </picture>
</a>

One child of a 90° parent grew opposite arms. You can [watch its first life](https://26medias.github.io/artificial-life/lineage.html?tree=quarter&born=1&member=55#families), then choose **Follow descendants**. Count the white rings. Do all its relatives have the same shape?

[Run the family history in JavaScript](examples/lineage.cjs) · [See the other brains and groups](research/angles.md)
