# Artificial Life

**Can a virtual creature learn what danger looks like from a single bite?**

Artificial Life is a **research framework for building simulated organisms**. We give them senses, bodies and brains, then ask what they can learn in one life and what their descendants inherit. To find out why a creature acted as it did, we can rewind its life, change one memory and watch it choose again.

[**Meet Pip in the live pond →**](https://26medias.github.io/artificial-life/vivarium.html) · [Architecture](#how-a-creature-works) · [Build a creature](https://26medias.github.io/artificial-life/build.html) · [Run locally](#reproduce) · [Research log](research/README.md) · [Glossary](GLOSSARY.md)

[![Two copies of Pip face the same returning predator. The one that remembers a bite moves out of the way. The one missing only that memory gets bitten again.](results/guide/one-bite.gif)](https://26medias.github.io/artificial-life/vivarium.html)

### Try it in 20 seconds

Watch Pip eat the green fruit. The red biter strikes. When it returns, choose **Test the memory**. Both copies of Pip have the same brain, hunger, injury and starting view. We erase just the record of the bite from one.

In [256 fresh ponds](POND.md#does-it-repeat), Pip escaped **227 times with the memory and zero times without it**. One trained brain powered all 256 tests. [Watch a time both copies get caught.](https://26medias.github.io/artificial-life/vivarium.html?pond=10014)

## Why build this?

A player feeds a creature, then hurts it. Next time, the creature keeps its distance. Did it recognize the player, learn to avoid a color, or grow wary of everything after the injury?

In our [visitor experiment](research/visitors.md), two visitors traded appearances. The creatures usually followed the disguise. **A convincing behavior can have a surprising cause.**

[**Be the visitor →**](https://26medias.github.io/artificial-life/vivarium.html?firefly=Pip) You fed one swimmer and stung the other. Only the one you fed comes close. Set **Energy** to **22%**. Now both come back. [Try a different brain.](https://26medias.github.io/artificial-life/vivarium.html?firefly=B&energy=22)

| What would you like to do? | Start here |
| --- | --- |
| Experiment with learning or evolution | [Choose an experiment](https://26medias.github.io/artificial-life/#experiments) or [follow a discovery](research/README.md#follow-one-discovery). |
| Give game characters individual histories | [Download the creature kit](https://26medias.github.io/artificial-life/creature-kit.zip) and [connect a brain to your world](HOSTING.md). |
| Evaluate another AI system | [Test whether an agent remembers a place](PROBES.md) or succeeds just by going straight. |

## How a creature works

[**Explore the diagram →**](https://26medias.github.io/artificial-life/anatomy.html) A beetle can steer. A rooted feeder can open a mouth. A hopper can choose between five pads. All three use the same four steps.

<a href="https://26medias.github.io/artificial-life/anatomy.html">
  <picture>
    <source media="(max-width: 680px), (min-width: 768px) and (max-width: 940px)" width="540" srcset="results/guide/narrow/organism.png">
    <img src="results/guide/organism.png" alt="Architecture of a creature. The world supplies local measurements to senses. The brain reads and updates private state and requests an action. The body applies inherited limits. The shared world resolves the consequences for every creature before the next observation.">
  </picture>
</a>

The world knows where everything is. An animal gets only what its own receptors can measure. A new object can look distinctive without giving away whether it helps or hurts. A closer object can block the view.

We can change the [senses](research/rewiring.md), [body](research/mosaic.md) or [world](research/README.md#01--can-the-same-lifecycle-support-unlike-bodies-and-worlds) independently. The [Python engine](alife/core/) runs many worlds together on a CPU or GPU. The [pond](POND.md) runs in your browser.

| Follow one part | Look inside |
| --- | --- |
| One swimmer’s brain | [Brain diagram](#inside-pips-brain) · [The eye](#what-can-pip-see) · [Training](#how-did-pip-learn-to-swim) · [Internal signals](#can-four-quiet-seconds-change-a-life) |
| Different ways to live | [A beetle’s steering](#how-does-a-beetle-choose-a-direction) · [Two kinds of memory](#can-one-miss-change-the-next-trip) · [One brain in two bodies](#one-brain-two-bodies) |
| Groups and generations | [Birth](#what-does-a-baby-inherit) · [Evolution](#can-a-body-shape-disappear) · [Flocking](#can-they-discover-flocking) |
| Build one yourself | [Python example](#build-a-different-creature) · [Software architecture](#where-does-the-code-run) · [Reproduce the results](#reproduce) |

<details>
<summary>Open the component diagram for three creatures built in Python</summary>

Follow one animal from sensor to habitat, then compare the same step in all three animals. The bold names are classes you can find in the code.

<a href="https://26medias.github.io/artificial-life/anatomy.html#build">
  <picture>
    <source media="(max-width: 680px), (min-width: 768px) and (max-width: 940px)" width="540" srcset="results/guide/narrow/engine.png">
    <img src="results/guide/engine.png" alt="One Python Engine step per animal. Follow the sensor, controller, body and habitat that turn a beetle, feed Nori or move a hopper. The step contains both a record of the decision and a new state.">
  </picture>
</a>

[**Compare the actual inputs and outputs →**](https://26medias.github.io/artificial-life/anatomy.html?animal=feeder&part=body#inside) Both copies of Nori open arm 4. Look at `velocity` to see which body moves. The [same engine](alife/core/runtime.py) records both steps. Run `python -m examples.anatomy` to [reproduce all three comparisons](examples/anatomy.py).

</details>

## Inside Pip’s brain

Pip sees light in 64 directions. A **visual encoder** turns four recent pictures into a compact description of motion. **Contact memory** answers a different question. Has something that looked like this touched me before, and what happened?

<a href="https://26medias.github.io/artificial-life/brain.html#measurements">
  <picture>
    <source media="(max-width: 680px), (min-width: 768px) and (max-width: 940px)" width="540" srcset="results/guide/narrow/brain.png">
    <img src="results/guide/brain.png" alt="Pip’s neural controller. A visual encoder and contact memory provide information for each direction. A neural regulator uses recent sensory and body signals to adjust four slowly changing concentrations. These influence the steering network together with the view and recalled contacts.">
  </picture>
</a>

[**Step through the working brain →**](https://26medias.github.io/artificial-life/brain.html#measurements) On decision 13, choose **Hide it** to hide a memory. The same light reaches the eye. The requested direction swings about 150°. Select **Body** to see why Pip can’t turn that far in one stroke. [Try decision 1](https://26medias.github.io/artificial-life/brain.html?step=1#measurements). The two copies barely differ.

Four internal signals work a little like hormones. A neural network adjusts them and each fades over time. They help decide which sights get attention on the next stroke. Hunger can change how the swimmer responds to the same sight.

| Where does the behavior come from? | In the pond |
| --- | --- |
| **We programmed** | How light reaches the eye, how a touch becomes a memory, how bodies move and how the biter attacks. |
| **[Survival training](research/risk.md)** | The brain learns how to use sight, contact history and internal signals to choose movement. Its connections stay fixed during a visit. |
| **Each individual learns** | Which unfamiliar appearances led to food or injury in this life. The memories belong to that swimmer. |
| **Children inherit** | Traits such as swimming speed and turning ability, with small variations. A baby has to learn its own lessons about the biter. |

Some [other creatures](research/motor-learning.md) also change their neural connections as they live.

### What can Pip see?

[**Move Moss, the blue swimmer →**](https://26medias.github.io/artificial-life/vivarium.html?eye=0) Choose **A little aside**, then **Farther aside**. The same three red rays reach Pip from the biter. Watch the gold arrow reverse as the brain asks to swim away.

[**Let both animals move →**](https://26medias.github.io/artificial-life/vivarium.html?chase=4&case=46135) A copy of Pip’s bite memory saves Moss. Choose **Farther aside**. Now Moss gets bitten only with the warning.

<details>
<summary>See the eye diagram and find out who gets bitten across thousands of chases</summary>

<a href="https://26medias.github.io/artificial-life/vivarium.html?eye=4">
  <picture>
    <source media="(max-width: 680px), (min-width: 768px) and (max-width: 940px)" width="540" srcset="results/guide/narrow/sight.png">
    <img src="results/guide/sight.png" alt="Pip sees the biter in the same three directions. With Moss nearby those directions get 4% of the steering attention and Pip requests a push toward the biter. Farther aside they get 67% and Pip asks to swim away.">
  </picture>
</a>

Moving Moss changes how the brain weighs the light from the biter. The arrow shows the request, even when the body is still traveling the other way. Try **Take the biter away**. In [seven other brains](research/line-of-sight.md), moving a neighbor farther aside strengthened the response in four brains and weakened it in three.

[**Watch a bite switch swimmers →**](https://26medias.github.io/artificial-life/vivarium.html?chase=0&case=46002&net=B) The warning saves Moss. The biter keeps going and catches Pip. In [8,960 paired chases](research/two-swimmers.md), the warned animals took 320 fewer bites but the other swimmers took 193 more. One trained brain accounted for 192 of those extra bites.

[**Inspect your own animal →**](https://26medias.github.io/artificial-life/vivarium.html) Choose **Pip’s view**. Tap a fruit, visitor or neighbor. Removing it changes a copy of the next decision. Close the view to return to your pond.

</details>

### How did Pip learn to swim?

[**Rewind training →**](https://26medias.github.io/artificial-life/brain.html#training) Two swimmers feel a bite. We erase the warning from one. With the first brain both get caught. Choose **Halfway**. Now both escape. Choose **Near the end**. This time only the one with the warning gets away.

<details>
<summary>See the training curves and follow the brain from Python to JavaScript</summary>

<a href="https://26medias.github.io/artificial-life/brain.html#training">
  <picture>
    <source media="(max-width: 680px), (min-width: 768px) and (max-width: 940px)" width="540" srcset="results/guide/narrow/swim.png">
    <img src="results/guide/swim.png" alt="Pip’s two training stages. A visual network learns to reconstruct a scene and predict touch. With that eye fixed, a second network learns to regulate internal signals and steer. Python exports a network file. At birth each swimmer gets its own empty memory. A bite changes that memory during life.">
  </picture>
</a>

The curves show how Pip learned. First, the eye gets better at predicting a touch from four pictures. Then the swimmers learn to live longer in a world of moving food. Some meals also hurt them. The [browser](docs/creature-brain.js) loads the trained connections from [one file](docs/brains/197011.json). Each new life starts with a fresh set of internal signals and memories.

| Stage | What changes? | Where to look |
| --- | --- | --- |
| 1. Learn to see | Across 256,000 short scenes, an encoder turns the readings into a compact description. A decoder tries to recreate them. A second output predicts future contact. | [Eye training](alife/experiments/looming.py) · [Try the eye](https://26medias.github.io/artificial-life/vision.html) |
| 2. Learn to move | We freeze the eye. Each update uses 128 new lives of up to 64 steps. Reinforcement learning favors survival. A small extra reward encourages trying different moves. | [Brain](alife/neural/risk.py) · [Training loop](alife/learning/risk.py) |
| 3. Save a brain | Keep the parts used to make decisions. Leave the image decoder and the training score estimator behind. | [Exporter](tools/export_creatures.py) · [Recover all 13 stages](tools/swim_checkpoints.py) |
| 4. Start a life | Use the same weights for many swimmers. Give each its own history, body, memory and internal signals. | [JavaScript host](docs/pond-world.js) · [Build your own](HOSTING.md) |
| 5. Change an experience | Copy the world at the return. Erase one stored touch. Let each swimmer use its next view to decide again. | [Replay](docs/pond-decision.js) · [Run without graphics](examples/swimming.cjs) |

The first plot shows the prediction error averaged over groups of 50 updates. A lower number means better predictions. The second shows mean steps alive in groups of 25 updates. Those are training scores. In the [separate test](research/swimming.md), the biter can hurt without feeding, and the swimmer has to turn its body before it can swim away.

</details>

### Can four quiet seconds change a life?

[**Try the same bite twice →**](https://26medias.github.io/artificial-life/brain.html#signals) With a different brain, a swimmer escaped 256 times in [256 tests](research/second-chances.md). Give its brain four quiet seconds **before** the first bite and it escapes only 35 times. Why should waiting matter if the memory is just as fresh?

<details>
<summary>Follow the four internal signals and try changing one</summary>

<a href="https://26medias.github.io/artificial-life/brain.html?restore=4#signals">
  <picture>
    <source media="(max-width: 680px), (min-width: 768px) and (max-width: 940px)" width="540" srcset="results/guide/narrow/endocrine.png">
    <img src="results/guide/endocrine.png" alt="A neural regulator reads three recent frames and four internal signals. Both swimmers wait four seconds. Giving one the fourth signal from a quick start increases its speed at the charge from 0.27 to 1.02 units per second. Only that swimmer escapes.">
  </picture>
</a>

While the body is still, the brain keeps working. Each signal starts at zero and builds up at its own pace. Choose **Restore signal 4** and [**pause at the charge**](https://26medias.github.io/artificial-life/brain.html?restore=4&move=13#signals). Compare the speed of each swimmer when the biter starts to charge.

Replacing that one value at the start of the chase restored all 256 escapes. [Try Pip](https://26medias.github.io/artificial-life/brain.html?network=197011#signals). Pip and six other brains escaped every time either way. Testing only freshly started brains would have hidden the problem.

</details>

## How does a beetle choose a direction?

A berry lies just beyond a log. Bean can smell it through the wood. The only way out is behind Bean. **Can a brain with just 49 adjustable numbers learn to walk away from food to reach it?**

<a href="https://26medias.github.io/artificial-life/detour.html#inside">
  <picture>
    <source media="(max-width: 680px), (min-width: 768px) and (max-width: 940px)" width="540" srcset="results/guide/narrow/detour.png">
    <img src="results/guide/detour.png" alt="A diagram of the beetle at step nine. Six readings and four values saved at step eight feed four neurons. A final neuron requests a turn 27.5 degrees left. Without touch it requests 2.4 degrees right.">
  </picture>
</a>

The two gold readings show both feelers touching wood. **Δ** is how much stronger the scent is at each tip than at the body. Four neurons combine the six readings with their four previous values. One more neuron requests a turn.

[**Hide touch for one decision →**](https://26medias.github.io/artificial-life/detour.html#inside) The scent and recent history stay the same. A sharp left becomes a slight right.

### What happens when one route is too long?

[![Two real walks with the same logs and berry. Bean follows the long top barrier and runs out of energy. Fig takes the short bottom route and eats on step 72.](results/guide/forest.gif)](https://26medias.github.io/artificial-life/detour.html?layout=lower)

[**Move the logs →**](https://26medias.github.io/artificial-life/detour.html) Choose **Long top**, then **Fig**. Bean runs out of energy. Fig reaches the berry. [Rewind training](https://26medias.github.io/artificial-life/detour.html#training) or tap the moss to move the food.

Training rewarded quick meals. We measured [24 other brains’ preferred sides](research/detours.md) before testing them. When that side was short they reached **12,288 of 12,288 meals**. When only the other side was short they reached **zero**. A perfect score had hidden a habit.

[Build a ground animal](DETOUR.md) · [Python](examples/detour.py) · [JavaScript](examples/detour.cjs)

### Can one miss change the next trip?

[**Give Hazel another try →**](https://26medias.github.io/artificial-life/again.html) Four meals in a row, all by the bottom path. Swap the logs. Hazel follows the old route and runs out of energy. We return the beetle to the start. Which way will it go now?

<details>
<summary>Compare two types of memory in Hazel’s brain</summary>

Hazel has two kinds of memory. Four neurons carry information **between steps**. Three more values survive **between trips**. A small network updates them when the body reports a meal or a miss. The three values then adjust the sum inside each steering neuron on every step of the next walk.

<a href="https://26medias.github.io/artificial-life/again.html#memory">
  <picture>
    <source media="(max-width: 680px), (min-width: 768px) and (max-width: 940px)" width="540" srcset="results/guide/narrow/hazel.png">
    <img src="results/guide/hazel.png" alt="Two copies of Hazel after trip five. The real miss and a false meal produce different memory values. The resulting first turns are 5.6 and 26.7 degrees left. The first copy walks around the top and eats. The other follows the long log and misses.">
  </picture>
</a>

[**Watch both copies →**](https://26medias.github.io/artificial-life/again.html#memory) We picked Hazel because the difference is easy to see. In [24 other pairs of brains](research/return-trips.md), training with occasional changes helped after a swap. They reached **62%** of meals on trips 6–8, compared with **33%** for brains trained on steady ground. Leave the logs alone and steady training wins, **84% to 66%**.

[Try a beetle where forgetting changes no meals](https://26medias.github.io/artificial-life/again.html?pair=361002&trip=6#memory) · [How to wire the second memory](DETOUR.md#carry-a-result-into-another-trip)

</details>

## One brain, two bodies

Nori’s brain learned to feed through two openings as food drifted past. We give the same network four arms and change what happens when one opens.

<a href="https://26medias.github.io/artificial-life/bloom.html">
  <picture>
    <source media="(max-width: 680px), (min-width: 768px) and (max-width: 940px)" width="540" srcset="results/guide/narrow/bodies.png">
    <img src="results/guide/bodies.png" alt="The same neural network opens arm 4. One body stays rooted and touches the depleted patch again. The other pulls itself to the patch, bringing fresh ground within reach.">
  </picture>
</a>

[**Watch both bodies →**](https://26medias.github.io/artificial-life/bloom.html) Nori recognizes a food patch but can’t sense how much is left. The rooted copy keeps returning until it starves.

<details>
<summary>Change one decision, then compare seven brains on fresh ground</summary>

[**Change just step 5 →**](https://26medias.github.io/artificial-life/bloom.html?step=5#fork) Hide the memory for one decision and this copy survives all 48 steps. Choose **Later** once. Hiding it on step 6 instead costs Nori a step of life.

This is a selected example. In [seven trained brains tested on fresh ground](research/roaming.md), access to memory cost rooted animals about six steps on average and helped walkers live about seven steps longer. [Try a shore where the walker dies first](https://26medias.github.io/artificial-life/bloom.html?shore=2) or [put the feeding network in your own simulation](BLOOM.md).

</details>

### Can an unused arm change a life?

[**Edit the body diagram →**](https://26medias.github.io/artificial-life/build.html) Tap the gold arm B to remove it. Both creatures now starve on step 14. Grow it back and one survives to step 48, even though it never opens B.

The extra arm changes the odds of using the others. [Change the draw](https://26medias.github.io/artificial-life/build.html?step=4#chance), [try another shore](https://26medias.github.io/artificial-life/build.html?shore=2) or [save your design and run it in Python or JavaScript](BODY_PLAN.md).

## What does a baby inherit?

[**Meet Pip’s grandchild →**](https://26medias.github.io/artificial-life/vivarium.html?family=Dew) A biter is already charging when Dew hatches. Dew inherits a slightly different swimming speed and **none of the parent’s memories**. Choose **Try a warning**. We give one copy of Dew the parent’s memory of being bitten. Watch the purple baby.

[Try another family.](https://26medias.github.io/artificial-life/vivarium.html?family=Moss&pond=47091) The warning saves the baby, but the parent takes the bite. We saw that trade in [61 of 1,609 families](research/firstborn.md).

**Which parts get passed on?** Here’s Pebble at birth in [a different world, the colony](https://26medias.github.io/artificial-life/colony.html). Five traits can vary, including sight range and swimming speed.

<a href="https://26medias.github.io/artificial-life/colony.html">
  <picture>
    <source media="(max-width: 680px), (min-width: 768px) and (max-width: 940px)" width="540" srcset="results/guide/narrow/family.png">
    <img src="results/guide/family.png" alt="At birth Pebble shares the parent’s movement network, can see slightly farther, starts at full health and has no memory of the coral visitor that bit its parent.">
  </picture>
</a>

**What if we pass on one warning?** [Give Pebble the parent's memory](https://26medias.github.io/artificial-life/colony.html), then switch which visitor can bite. The same warning that helped the first time can now lead Pebble into trouble.

<details>
<summary>Does a parent’s memory help a newborn in other families?</summary>

Across [1,949 other families](research/warnings.md), copying the warning cut the share of newborns bitten from **15.29% to 5.64%** when danger stayed the same. After a switch, it rose from **5.59% to 8.21%**. We copied the memory ourselves. Whether a way of passing on warnings could evolve is a separate question.

</details>

To see what happens over generations, [follow Mica’s family tree](https://26medias.github.io/artificial-life/nursery.html). Try changing the food supply. Even a pond that stays full can lose a whole family.

### Can a body shape disappear?

A creature eats **thirteen times in a row and dies of hunger**. Its arms point opposite ways. One bite pulls it to a meal. The other takes it straight back. [Change how fast the food grows back](https://26medias.github.io/artificial-life/lineage.html) and [watch 24 generations](https://26medias.github.io/artificial-life/lineage.html#families).

<details>
<summary>Trace the path from arm angle to the next generation</summary>

<a href="https://26medias.github.io/artificial-life/lineage.html">
  <picture>
    <source media="(max-width: 680px), (min-width: 768px) and (max-width: 940px)" width="540" srcset="results/guide/narrow/inheritance.png">
    <img src="results/guide/inheritance.png" alt="A loop from an inherited arm angle to surface readings, a trained brain, feeding and reproduction. The same return trip brings in either 2.19 or 1.17 food. Each step costs two. Longer lives give a parent more chances to pass on its angle.">
  </picture>
</a>

Each group starts with 16 straight bodies out of 64. In the first group, that grows to 54 on the fast shore and falls to zero on the slow one.

With [six other trained brains](research/angles.md), straight bodies accounted for **39%** of descendants with fast regrowth and **3.4%** with slow regrowth. We designed the way parents are chosen. The only inherited trait here is the angle between the arms.

</details>

## What surprised us?

**Forgetting can help.** After [a reversal of movement controls](research/motor-learning.md), only 12 of 1,024 creatures gained more energy than they spent when they kept all their old habits. When those habits faded by 1% each step, 1,017 did.

**Finding food again can look like remembering a place.** In a repeating landscape, [82.79% of later meals](research/tiles.md) came from a different copy of the original meal. [Change the direction of arrival](https://26medias.github.io/artificial-life/returns.html) to expose a hidden preference.

### Can they discover flocking?

[![Fourteen swimmers start in identical positions. With neighboring swimmers visible, they form a traveling group. With the same brains but their neighbors hidden, they scatter.](results/guide/flock.gif)](https://26medias.github.io/artificial-life/flock.html)

[**Scatter the flock →**](https://26medias.github.io/artificial-life/flock.html) · [How the 50-weight brain works](FLOCKING.md#follow-a-turn)

Sometimes. We selected groups for surviving hunger and pursuit, with no reward for lining up. In [one experiment](research/pressures.md), groups traveled close together in the same direction on **53.65%** of measured steps. [Scrambling the motion they saw](FLOCKING.md#how-often-does-it-happen) broke up the flocks.

Did flocking help them survive? In [a separate experiment](research/turnover.md), descendants lived longer while traveling together **less** than comparison groups.

[Explore the findings by question](FINDINGS.md) · [See what the evidence supports](RESEARCH.md) · [Read the long-term mission](MISSION.md)

These are experiments with simplified organisms. An escape is observable. Subjective fear, general intelligence and open-ended evolution remain open questions.

## Build a different creature

Imagine a hopper on a chain of lily pads. Its entire world is a network of 43 places. It can sense the food on five reachable pads, including the one under its feet. We can follow its first decision all the way through the [Python code](examples/hopper.py).

<a href="BUILD_A_CREATURE.md">
  <picture>
    <source media="(max-width: 680px), (min-width: 768px) and (max-width: 940px)" width="540" srcset="results/guide/narrow/hopper.png">
    <img src="results/guide/hopper.png" alt="A real first step. The world connects site 11 to sites 9 through 13. Five food readings become five weights. The body chooses the second connection and lands at site 10. When the food there is removed it stays where it is.">
  </picture>
</a>

With the [Python setup](#reproduce), run this from the repository root. Change the connections in `links` to change where the animal can hop.

```python
from alife.core import Engine, Organism, SensorArray
from alife.habitats import Hopper, Network, PortReceptors, links
from alife.spatial.sensors import Internal
from examples.transfer import LocalResponse

world = Network(links(43, (-2, -1, 0, 1, 2)), {"population": 1})
senses = SensorArray(local=PortReceptors(), internal=Internal("energy"))
animal = Organism(
    capacity=1, sensor=senses, controller=LocalResponse(), body=Hopper()
)
engine = Engine(world, {"population": animal})
step = engine.step(engine.start(seed=1171))
print(step.state.groups["population"].body["node"].item())  # 10
```

[The engine](alife/core/runtime.py) asks for each animal’s move before it changes the world. `step.records` tells you what just happened. `step.state` is the starting point for the next decision.

The hopper uses a rule we wrote so you can check every number. A body with thrusters can use the **same controller** and combine the weights into a push. The body determines what the signals can actually do.

[**Build it, change its brain and compare two lives →**](BUILD_A_CREATURE.md) · [See the shared interfaces](FRAMEWORK.md#what-belongs-where)

## Where does the code run?

The [interactive anatomy diagram](https://26medias.github.io/artificial-life/anatomy.html) opens a recording of decisions made in Python. In the [live pond](https://26medias.github.io/artificial-life/vivarium.html), your browser runs the neural network again for every animal on every stroke. Both work without a GPU on your device.

<a href="FRAMEWORK.md#where-does-the-code-run">
  <picture>
    <source media="(max-width: 680px), (min-width: 768px) and (max-width: 940px)" width="540" srcset="results/guide/narrow/code-map.png">
    <img src="results/guide/code-map.png" alt="Software architecture. Python’s Engine records paired beetle decisions for the anatomy viewer. A separate training loop learns a swimming brain and exports its weights. The JavaScript pond sends new readings to that brain, then applies its movement requests.">
  </picture>
</a>

[Follow both paths through the code](FRAMEWORK.md#where-does-the-code-run) · [Use a trained brain in your own world](HOSTING.md)

## Build or test a mechanism

| Goal | Where to look |
| --- | --- |
| Assemble a body, senses and a brain | [Interactive body diagram](https://26medias.github.io/artificial-life/build.html) · [Body files](BODY_PLAN.md) · [Hopper walkthrough](BUILD_A_CREATURE.md) · [Component interfaces](alife/core/components.py) |
| Use a trained brain in another simulation | [Python](examples/hosted.py) · [JavaScript](examples/visitor.cjs) · [Integration guide](HOSTING.md) |
| Branch a life at a decision | [Change a memory](examples/experience.py) · [Pond comparison code](docs/pond-lab.js) |
| Study a population | [Fork a living population](VIVARIUM.md) · [Run a headless colony](examples/community.py) · [Inheritance](alife/core/genetics.py) |
| Read a technical report for the first time | [Guide and glossary](GLOSSARY.md) · [Research log](research/README.md) |

## Reproduce

To try the bite experiment without a browser, unzip the [creature kit](https://26medias.github.io/artificial-life/creature-kit.zip) and run `node examples/pond.cjs 87` with Node 24. [Repeat it in 256 ponds](POND.md#repeat-the-check) or change the starting number to explore another setting.

<details>
<summary>Run the Python framework and examples locally</summary>

For the examples below, a sparse checkout fetches the code and the fitted networks they use. Skip this step if you already have the repository.

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/26medias/artificial-life.git
cd artificial-life
git sparse-checkout set alife examples results/navigation/policies results/adaptation/policies \
  results/origin/policies results/nocturnal/policies results/coincidence/encoders results/hunger/policies \
  results/detours/controllers results/return-trips/controllers
```

On Linux with Python 3.12, install the CPU build and run the three decisions in the [architecture walkthrough](https://26medias.github.io/artificial-life/anatomy.html).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . --no-deps
python -m examples.anatomy
```

Each animal makes one decision twice. With both feelers touching wood, Bean turns **27.5° left**. Hide that touch for one step and Bean turns **2.4° right**. Add `--raw` to see what each brain requested and what its body proposed.

To watch a population grow, run `python -m examples.community`. Choose **Open JSON** near the bottom of the [trajectory inspector](https://26medias.github.io/artificial-life/inspect.html) and select `runs/community.json`. The viewer reads your file locally. You can also [open the recorded run](https://26medias.github.io/artificial-life/inspect.html?record=community-503.json&tick=0).

Choose **Founders** to see the same nine animals in each world. The red diamonds look alike to us. The animals sense differences in their surfaces. In the first world, those differences predict which ones help or hurt. In the second, the effects are random. Choose **Final census**, then select an animal to trace its family.

```bash
python -m examples.anatomy --out runs/steps.json  # save the six decisions behind the diagrams
python -m examples.detour                     # replay the first touch with and without its signal
python -m examples.return_trips                # change the signal from a missed meal
python -m examples.hopper                      # follow a single choice, then change one patch
python -m examples.body_plan                   # try a different body on 16 shores
python -m examples.experience                  # branch one individual's memory
python -m examples.hosted                      # run a trained brain in an external world
python -m examples.branch_senses               # learn a link between two senses in motion
python -m examples.branch_memory               # remove a preference, keep the learned routes
python -m examples.inheritance                # rebuild two lives from genes
python -m examples.transfer --worlds 32        # switch bodies and world geometry
```

For the full test suite, data and plotting tools, run `git sparse-checkout disable` if you used the sparse checkout.

```bash
python -m unittest discover -q                 # Python suite
node --test tests/*.cjs                       # optional browser runtime tests
```

The [framework guide](FRAMEWORK.md) describes the runtime, sensing, learned modules, custom bodies, checkpoints and replay. The [research log](research/README.md) links to protocols, training commands, fitted parameters, measurements and limits on the findings. Recorded runs use PyTorch 2.7.1 and Node.js 24. CUDA is optional for these examples.

To regenerate study figures, also run `python -m pip install -r requirements-figures.txt`. Run each study's plotting command from the repository root. The headless simulations can run without Matplotlib. The [overview plot](results/overview.png) reads the three archived summaries. Regenerate it with `python -m tools.plot_overview`.

</details>
