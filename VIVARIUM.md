# Population lab · What happens when food becomes dangerous?

Start with [Pip in the pond](POND.md) to see how one animal remembers a bite. This guide takes you to the larger population experiment. Here you can watch what happens to whole families when the world changes. The two worlds use different bodies and save formats.

An animal can **learn** which foods cause injury through its own encounters. A family can **evolve** if heritable differences change who leaves offspring. A newborn inherits a starting brain and gets no list of the meals that hurt its parent. [A guide to the terms](https://26medias.github.io/artificial-life/glossary.html#evolution) explains how to tell these processes apart.

[Open the population lab](https://26medias.github.io/artificial-life/nursery.html) · [Start paused with the example seed](https://26medias.github.io/artificial-life/nursery.html?seed=31415&brain=197011&paused=1) · [Run the same host without a browser](examples/vivarium.cjs) · [Use these brains in another game](HOSTING.md)

**If yesterday’s food becomes poisonous, will a good memory help or hurt?** In this population experiment you can split the same world in two, make the switch in one copy and watch which families survive. Computation and save files stay on your device.

## Follow one family

[Meet Mica](https://26medias.github.io/artificial-life/nursery.html), the first of twelve swimmers. In the family tree, every branch is a birth. Each face is a living swimmer and each cross marks a death. Choose **Trace a life** or tap a face or cross. Try swimmer #14, Mica’s first child. One inherited connection changed. It had a child on step 24 and ran out of energy on step 30.

Now go back to step 32. Three members of Mica’s family are alive. We recorded four continuations of this exact pond, including the memories and injuries of every animal. Choose one to see how the tree grows.

| Change on step 32 | Mica’s family on step 160 | Whole pond on step 160 |
| --- | ---: | ---: |
| [Leave the food alone](https://26medias.github.io/artificial-life/nursery.html?family=leave#measurements) | 0 | 16 |
| [Replace food faster](https://26medias.github.io/artificial-life/nursery.html?family=rich#measurements) | 7 | 15 |
| [Swap which food hurts](https://26medias.github.io/artificial-life/nursery.html?family=swap#measurements) | 0 | 14 |
| [Stop replacing food](https://26medias.github.io/artificial-life/nursery.html?family=stop#measurements) | 0 | 0 |

**A full pond can hide the loss of a family.** With the usual food supply, every one of the sixteen places was occupied on step 80, but Mica’s last child had died two steps earlier. With faster replacement, a single great-grandchild was still alive on step 80. All seven survivors from the family on step 160 descended from that swimmer.

This is one starting world. Both safe and harmful foods return faster in the second case. It changes who eats, who gets hurt and which pairs of animals compete for space. It doesn’t tell us that a particular mutation saved the family or that adding food generally improves survival.

**Try your own change.** Each link in the table opens a live pair of ponds, paused at step 32. The first keeps its original settings. Change the food in the second or use **Visit** to feed an individual. Press **Play**. The peach faces mark Mica’s family in both ponds. They have the same kind of body as the other swimmers. When both ponds pause at step 160, compare the family counts. Press **Play** to continue or **Retry** to go back to the moment before the change.

The tree above the lab is a recording. Its portraits and connecting lines show kinship. Below it, the lab computes each choice as you play. The creatures see local light patterns, with no access to your family chart. [Regenerate the tree](examples/family-tree.cjs) with `node examples/family-tree.cjs` to get the birth and death records and counts at every step.

## Read the live scene

Start [paused](https://26medias.github.io/artificial-life/nursery.html?seed=31415&brain=197011&paused=1). The twelve little swimmers are the first inhabitants. Find **#1** with its white ring. Press the single-step button six times and look at its memory. It has eaten one kind of food. It can use that experience the next time it sees something similar.

- A **round green fruit** gives energy. A **red spike** gives just as much energy but also hurts. Only the viewer gets these warning colors. The creatures see four different patterns of light and have to experience the consequences.
- Running out of either energy or health kills a creature. With enough energy it can have a child. The child inherits some of its parent's wiring and starts with an empty memory.
- Each strip in the population chart is a family. A strip grows thicker as the family grows. When a strip disappears, the last member has died.

This deliberately crowded world turns over quickly. Food drifts past faster than a swimmer can move. Use half speed and **Follow** to track one individual. A death can change who you are following, so check the number above the ring.

## Three things to try

**Be a visitor.** Choose **Visit**. Move the diamond with a click, tap, drag or the arrow keys while the habitat has focus. **Feed** gives energy. **Sting** costs health without adding energy. **Pass by** offers only a visible surface. After touching a creature, move completely clear of the population to make another contact. Look for a gold or violet association in its memory. A creature can die before its next choice. When several contacts coincide it senses a mixture.

Visit again with the same appearance, then change it. Movement depends on other surfaces, recent experience, current bodily needs and chance. The creature sees a pattern of light. It has no input for your identity, goal or selected action. We study [responses to two returning visitors](research/visitors-design.md) separately from these free interactions.

**Watch a family.** Pause and select a creature. Use the arrows above its portrait to cycle through living residents. **Follow** magnifies the selected body. If it dies, selection moves to a surviving child, a member of the same founding family, or another resident. **Families** colors the population by founder. The chart samples the last 100 four-step counts plus the current state. The vertical range is zero to sixteen bodies. Top generation is the greatest number of parent links among living residents.

- **Memory** shows up to four of the eight most recent associations. Similar contacts can overwrite an earlier record. A meal or injury becomes available to memory on the next decision. Switching recall off blocks its use while allowing further writes.
- **Genes** shows eighteen inherited numbers. The three rows feed the same inputs as the three channels of an association lookup. Each column corresponds to a light measurement. A zero has no effect. Mutations can strengthen or weaken a response.
- **Signals** displays four internal concentrations driven by a neural regulator. **Attention** marks the bearings used to steer on the last decision. Ray lengths come from the observer's intersection calculation. The policy receives the six light values per ray. The highlighted location is from before the movement. A large weight alone cannot demonstrate that a surface caused the action.

**Change one thing.** Choose **Fork world**. The left copy continues with the existing settings. The right copy receives your edits. Reverse which materials cause injury, or move the supply slider to **Off**. Press Play. A visitor already present at the fork continues toward its last target in the left copy. **Retry** restores both copies to the exact fork and removes subsequent edits. **Keep a world** ends the comparison. Save first to retain both.

## Test the next move

Select a living creature and choose **Test next move**. This pauses the simulation. The left grid shows the chances of moving in each direction or staying still in the center. The right grid changes one input to the same decision. The outlined cells indicate the choices for this world's actual random draw. **Step world** takes the original step. Closing the comparison leaves the world paused.

During a visit, **Hide the visitor** lets light through to any surfaces behind the visitor. **Switch the visitor’s color** keeps the position fixed. Both report how many of the 64 rays changed. Zero means the visitor was out of view or obscured. No previous view, memory or pending contact is removed.

You can also switch recall, remove inherited optical weights, refill both reserves, reset regulatory levels or replace the last three images with the current view. When the visitor is absent, the panel opens on the largest change in the nine movement probabilities by total variation. You can inspect every test using the menu. The displayed percentage measures the share of random draws for which the two choices would differ. It does not predict the share of future steps that would change.

**Save decision** downloads the inputs for this one choice and all the comparisons. Use the regular **Save** control to keep playing later. The [creature kit](https://26medias.github.io/artificial-life/creature-kit.zip) includes [a command-line replay](HOSTING.md#inspect-a-decision).

## One reproducible example

Run `node examples/vivarium.cjs` from the repository with Node 24. The program checks identical continuations before an edit. Then, from the same step 32 fork, it stops replenishment on one side. Each entry gives the number alive, remaining founding families and births since the fork.

| Step | Unchanged | Replenishment off |
|---:|---:|---:|
| 32 | 16 / 7 / 0 | 16 / 7 / 0 |
| 64 | 16 / 7 / 17 | 14 / 6 / 20 |
| 96 | 16 / 6 / 33 | 1 / 1 / 24 |
| 128 | 16 / 4 / 53 | 0 / 0 / 24 |
| 160 | 16 / 4 / 74 | 0 / 0 / 24 |

There were initially more births on the side that later went extinct. The existing supply took time to disappear. This example uses one seed and the development controller. Treat it as a replay. Repeated runs of this same seed do not give independent evidence.

## How the population changes

| Mechanism | What happens here |
|---|---|
| Designed physics | A periodic square of side 5.2, 144 material slots, 16 body slots, continuous motion and exclusive swept contact. Bodies can pass through one another. The earliest contact wins a material. |
| Offline training | Choose one of eight [buffered steering networks](research/risk.md) under New world. All residents use the same frozen visual encoder, recurrent regulator and movement readout. |
| Personal experience | Each body sees 64 bearings and keeps the last three images for a four-image encoder. It hears nothing and has no map. The organism remembers sensory signatures and intake or injury. Other private state includes regulatory history and concentrations. |
| Inheritance | Founders have zero optical weights. Offspring inherit the parent's weights. Each of eighteen entries independently has probability 1/18 of a Gaussian change with standard deviation .16, clipped to ±1.5 after addition. An independently mutating silent set is saved for comparison. |
| Selection | Energy falls by one per step. A meal adds 14. Health (called integrity in code) recovers by one. Harm subtracts 18. Capacities are 24 and 28. Emptying either store ends life, as does reaching 128 steps. Survivors at least eight steps old with at least 18 energy can reproduce. Only a successful parent pays the child's 12 energy. Newborns have full health and blank private state. |

At each step 1.25% of active materials turn over in addition to consumption. Each previously empty slot has a 0%, 4%, 20% or 50% chance to propose a replacement according to the slider. A proposal overlapping a surviving body fails. **Add food** inserts one currently safe material, replacing a random material if all slots are in use. **Introduce** adds a new founder when space is available. Neither action depends on the creature's decisions.

The appearance of a visitor is another six-band material, independent of its consequences. Both visitor coatings are drawn together as an orthogonal pair. A visitor can affect at most one body on each continuous encounter. The controller was originally trained with injury paired with a meal. Pure stings test it outside those training conditions.

## Interpretation and reproducibility

The [headless JavaScript world](docs/living-world.js) implements the rules of the [research nursery](alife/habitats/nursery.py) with an additional visitor, editing controls and its own random number generator. In a fork, random draws depend on the same seed, event type, step and slot. Diverging populations can assign those draws to different individuals. Different hosts and floating-point libraries can produce different lives. A numbered browser seed does not identify a PyTorch trial.

The visible colors, cell-like shapes and cilia are illustrations. Family colors, IDs, surface effects, distances, the inspector and the cursor never enter the brain. Selection can change which optical weights remain in the population. Changes can also reflect genetic drift, chance mortality and a small population. A winning family alone cannot demonstrate adaptive evolution. The [newborn experiments](research/disposition.md) and [reciprocal family contests](research/home-ground.md) separate these possibilities.

Save downloads the evolving world, including private memories, recent history and, when comparing, the other copy and the original fork. Open restores a compatible file paused. A URL with a seed and brain restarts the founding population. Use a file for later steps. Starts and interactions require no account. Closing the page ends the simulation.

## Run locally

Serve `docs` over HTTP so the worker can load the neural parameters. Open [the local page](http://127.0.0.1:8713/nursery.html).

```bash
python -m http.server 8713 --bind 127.0.0.1 --directory docs
```

From another shell, run `node examples/vivarium.cjs` in the kit or repository. The last two checks below require the full repository. The browser check also uses Python Playwright and Chrome or Chromium.

```bash
node examples/vivarium.cjs
node --test tests/creature.test.cjs tests/living-world.test.cjs
python tools/check_vivarium.py
```

[Controller parity checks](HOSTING.md#check-the-implementation) · [Worker](docs/vivarium-worker.js) · [Renderer](docs/vivarium-art.js) · [Research mission](MISSION.md)
