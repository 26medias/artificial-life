# One feeding brain, two bodies

A hungry creature has four arms. Each arm can taste the surface beneath it before it opens. Yesterday one of those surfaces gave a good meal. Today it feels exactly the same. **Is there any food left?**

[Watch Nori](https://26medias.github.io/artificial-life/bloom.html) · [Change one choice](https://26medias.github.io/artificial-life/bloom.html?step=5#fork) · [Try a different shore](https://26medias.github.io/artificial-life/bloom.html?shore=2) · [Creature kit](https://26medias.github.io/artificial-life/creature-kit.zip) · [Glossary](GLOSSARY.md)

## What to watch

On shore 3 both copies start with ten energy and four health. Each step costs two energy and heals one point. Zero in either store ends a life. The yellow beads are units of food. You see them because you’re watching the whole simulation. Nori can only feel the material at the end of each arm, sense its own reserves and remember what happened after a meal.

1. **Wait.** Nori spends the first three steps waiting. Health rises to seven. Energy falls to four.
2. **Eat.** Both copies open arm 4. A full patch gives five food. After paying two they have seven energy. The walking body pulls itself onto the patch. The rooted body stays still.
3. **Try again.** The rooted copy opens arm 4 again. Just 1.25 food has grown back. It keeps choosing that arm even as it loses energy. The walker opens arm 3 on a fresh patch. That meal gives five food and causes five damage.
4. **Watch the walker recover.** Later it feeds back and forth between two harmless patches. Each step restores a quarter of the missing food. After two steps a patch holds 1.25 + 0.25 × 3.75 = 2.1875 food. That is just enough to cover the cost of a step.

At step 14 the rooted copy has full health and no energy. The walker is still alive at step 48. The walker has no map and gets no instruction to give a patch time to recover. This path alone cannot tell us whether it learned a regular pattern or planned ahead.

## A memory can change more than one choice

[Open step 5](https://26medias.github.io/artificial-life/bloom.html?step=5#choice) and look at arm 4. The chance of opening it is **97.75%**. Hide the memory readout and that drops to **7.56%**. With the same draw, Nori uses arm 2 instead. Move the slider under **Change one decision** to test the timing.

| What we change for the rooted copy | Next action | Consequence on shore 3 |
| --- | --- | --- |
| Nothing | Returns to arm 4 on step 5 | Starves on step 14 |
| Hide memories only on step 5 | Opens arm 2, gets five food | Alive at the 48-step limit |
| Hide memories only on step 6 | Waits, then returns to arm 4 | Starves on step 13 |

During a one-step change the brain can still write new memories. The next choice uses the normal rules. A changed meal affects the next memory, health and energy, so that one decision can change every subsequent experience. **Hide memories** above the chart switches recall off for both bodies for a whole life. **Refill faster** changes the ground so all the food returns after one step.

These are selected examples. Shore 3 is the first world in an extra batch where a rooted animal lived more than five steps, starved with recall and lived at least twelve steps longer without it. We noticed the timing effect while exploring that example. On shore 2 the walker starves first. For a wider test see [seven trained networks](research/roaming.md) and [different rates of regrowth](research/depletion.md).

## Make your own body

[Open the body diagram](https://26medias.github.io/artificial-life/build.html). Nori’s four arms are A, C, E and G. Add B between the first two. It never eats on shore 3, but its presence shifts the brain’s choices. [See why and save the body](BODY_PLAN.md) to run in your own world.

## Try it outside the browser

Unzip the [creature kit](https://26medias.github.io/artificial-life/creature-kit.zip). The [example](examples/bloom.cjs) uses Node and requires no packages. The first number is the shore, the second is the step when the rooted copy loses access to memory.

```sh
node examples/bloom.cjs 3 5
node examples/bloom.cjs 3 6
node examples/bloom.cjs 2 5
```

Each digit is the arm Nori opened. A dot means wait. The host and the brain are separate. You can run the same network without the four-arm body or the shore.

```js
const FeedingBrain = require("./docs/feeding-brain.js");
const brain = FeedingBrain.compile(require("./docs/feeding-brain.json"));
let privateState = brain.initial();

const readings = {
  sites: [
    [0.2, -0.1, 0.9, 0, 0.7, -0.3],
    [-0.1, 0.4, 0, 0.8, -0.6, 0.1]
  ],
  internal: [4 / 12, 7 / 12],
  feedback: [0, 0]
};
const reply = brain.step(privateState, readings, 0.62);
privateState = reply.state;
console.log(reply.action, reply.probabilities);
```

Each site supplies six simultaneous readings in the range of the original materials, roughly −1 to 1. The example uses invented measurements to demonstrate the interface. Each site can represent an inlet, a feeler or another point of contact. The original training used two. The [transfer experiment](research/roaming.md) tested four. You can supply more, but check behavior again when you change the body.

| Value | Meaning for a host |
| --- | --- |
| `sites` | One row per tip. Measure all of them before the animal acts. Omit supply and safety labels. |
| `internal` | Energy and health as fractions of full capacity. |
| `feedback` | Last meal. Use `[1,0]` for harmless, `[0,1]` for harmful and `[0,0]` without a meal. |
| Third argument | A fresh uniform draw in [0, 1). Reuse the draw across copies for a matched comparison. |
| `reply.action` | Zero means wait. A positive number selects a row, starting at one. The host decides whether taking food also moves the body. |
| `reply.state` | Save it separately for each animal. Use `brain.initial()` at birth. To suppress the readout for a step, pass `{recall: false}` as the fourth argument. |

## What is inside the brain?

The [network](docs/feeding-brain.js) learned through [training in a flowing current](research/hunger.md). The same trained weights score every arm. No weight changes during a browser visit.

- An **encoder** turns six surface measurements into ten numbers. Similar patterns can recall similar meals.
- A private **memory** keeps up to four associations between those patterns and the effects of contact. It stores the type of outcome, so it cannot tell a small harmless meal from a large one.
- A **regulator** uses the last three frames, including bodily readings, and two previous internal signals. It produces two new signals. This version updates them immediately. Other experiments give signals a separate decay rate.
- The **action network** scores every arm from its current pattern, the evidence recalled for that pattern and the two signals. A draw selects one arm or waiting. [The host](docs/bloom-world.js) then resolves the meal, movement, regrowth and feedback.

## Check the implementation

The browser loads the [trained weights](docs/feeding-brain.json) and [16 starting worlds](docs/bloom-data.json) with the same sensor noise and random draws as the Python simulation. It calculates each choice. Training run 187102 and batch 189301 come from the [recording example](examples/record_roaming.py). The picture in the README rotates the body so arm 4 points right.

In the full repository with the CPU dependencies installed, run the following.

```sh
node --test tests/bloom.test.cjs
python -m tools.export_bloom --check
```

The second check compares the two hosts over both bodies, slow and full regrowth, two memory settings and three schedules (unchanged, switch only at step 5 or switch only at step 6). Across 384 runs the 15,346 actions, sensor readings, contacts, food, damage, stores and survival outcomes matched. The largest absolute difference in an action probability was below 0.000002. Different starting conditions can still expose rounding differences near a decision threshold.
