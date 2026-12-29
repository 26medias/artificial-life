# Artificial Life

**Can a virtual creature learn to avoid something that hurt it, even if nobody taught it what danger looks like?**

Artificial Life is a research framework for building simulated organisms and finding out **why they behave the way they do**. Give a creature senses, a body that needs energy, and a brain that can learn from contact. Let it live. Then rewind to a decision and change one memory.

[**Meet Pip in the live pond →**](https://26medias.github.io/artificial-life/vivarium.html) · [Take a beetle around a log](https://26medias.github.io/artificial-life/detour.html) · [Build a creature](https://26medias.github.io/artificial-life/build.html) · [Architecture](#how-a-creature-works) · [Try more experiments](https://26medias.github.io/artificial-life/#experiments) · [Research log](research/README.md) · [Glossary](GLOSSARY.md)

[![Two copies of Pip face the same returning predator. The one that remembers a bite moves out of the way. The one missing only that memory gets bitten again.](results/guide/one-bite.gif)](https://26medias.github.io/artificial-life/vivarium.html)

### Try it in 20 seconds

Open the pond and watch Pip eat the green fruit. The red biter strikes. When it comes back, watch which way Pip turns. Choose **Test the memory** to replay the encounter with two copies of Pip. Tap either pond to move the biter.

Both copies have the same brain, hunger, injury and starting view. We remove just the record of the bite from one. In [256 fresh ponds](POND.md#does-it-repeat), the swimmer with that memory escaped **227 times**. The one without it never escaped. In the remaining 29, both were caught. [Watch a failure.](https://26medias.github.io/artificial-life/vivarium.html?pond=10014)

One network powered all those ponds. This tells us something specific about that brain in this setting. It leaves open whether a different brain, a faster predator or a much hungrier swimmer would react the same way.

## Why build this?

Imagine a player who feeds an animal, then chases it. On the next visit the animal keeps its distance. Did it recognize the player? Is it avoiding everything because it’s injured? Or was it already heading somewhere else?

In a simulation we can separate those explanations. Give the player a different appearance. Heal the animal. Exchange two animals’ memories. Repeat the encounter after each change. In our [visitor experiment](research/visitors.md), swapping two visitors’ appearances largely reversed which one made contact first. The creatures learned a visible cue. They could be fooled.

[**Be the visitor →**](https://26medias.github.io/artificial-life/vivarium.html?firefly=Pip) You’re a firefly. You fed one swimmer and stung the other. When you return, only the one you fed comes close. Change **Energy** to **22%**. Now both come back. Watch who gets there first, then [try a brain that keeps its distance](https://26medias.github.io/artificial-life/vivarium.html?firefly=B&energy=22).

That ability to **change one cause and replay the consequences** makes this useful in three ways.

| If you want to… | You can start here |
| --- | --- |
| Experiment with learning and evolution | [Follow a research question](research/README.md) from a surprising behavior to the test that challenged it. |
| Give animals in a game their own history | [Download the creature kit](https://26medias.github.io/artificial-life/creature-kit.zip). Supply sights and physical contact from your world, and [use the resulting movement](HOSTING.md). |
| Evaluate another AI system | [Try the navigation test](PROBES.md). Change what an agent needs and see whether it can return to the right place or just keep going straight. |

## How a creature works

[**Explore the diagram →**](https://26medias.github.io/artificial-life/anatomy.html) Pick a beetle, a feeder or a hopper. A beetle can steer. A rooted feeder can open one of its mouths. The hopper chooses between five places. All three run through the same cycle.

[![Architecture of a creature. The world supplies local measurements to senses. The brain reads and updates private state and requests an action. The body applies inherited limits. The shared world resolves the consequences for every creature before the next observation.](results/guide/organism.png)](https://26medias.github.io/artificial-life/anatomy.html)

The world knows where everything is. Each creature has to sense its surroundings. Something nearby can block its view of something farther away. An unfamiliar object can look distinctive without giving away whether it helps or hurts.

The [Python framework](alife/core/) runs many worlds together using PyTorch, a library for training neural networks. An experiment can run on a CPU or a GPU without drawing anything. The pond is a small JavaScript world that runs a trained brain in your browser. Other experiments use [smell](research/rewiring.md), [different bodies](research/mosaic.md) or [a network of connected places](research/README.md#01--can-the-same-lifecycle-support-unlike-bodies-and-worlds).

| Follow one part | Look inside |
| --- | --- |
| One swimmer’s brain | [Brain diagram](#inside-pips-brain) · [The eye](#what-can-pip-see) · [Training](#how-did-pip-learn-to-swim) · [Internal signals](#can-four-quiet-seconds-change-a-life) |
| Different ways to live | [A beetle’s steering](#how-does-a-beetle-choose-a-direction) · [Two kinds of memory](#can-one-miss-change-the-next-trip) · [One brain in two bodies](#one-brain-two-bodies) |
| The next generation | [Birth](#what-does-a-baby-inherit) · [Evolution](#can-a-body-shape-disappear) · [Flocking](#can-they-discover-flocking) |
| Build one yourself | [Python example](#build-a-different-creature) · [Use a brain in a game](HOSTING.md) · [Reproduce the results](#reproduce) |

<details>
<summary>See how three organisms fit together in Python</summary>

Read down a column for one animal’s decision. Read across a row for different ways to build the same part. Each bold name is a class in the repository.

[![Each column shows one Python Engine step. Read down to see which sensor, controller, body and habitat turn a beetle, feed Nori or move a hopper. The step contains both a record of the decision and a new state.](results/guide/engine.png)](https://26medias.github.io/artificial-life/anatomy.html#build)

[**Compare the actual inputs and outputs →**](https://26medias.github.io/artificial-life/anatomy.html?animal=feeder&part=body#inside) Both copies of Nori open arm 4. Look at `velocity` to see which body moves. The [same engine](alife/core/runtime.py) records both steps. Run `python -m examples.anatomy` to [reproduce all three comparisons](examples/anatomy.py).

</details>

## Inside Pip’s brain

Pip’s eye measures light in 64 directions. A **visual encoder** turns four recent images into a compact description of motion. **Contact memory** supplies a different kind of information. Has anything that looked like this touched me before? What happened?

[![Pip’s neural controller. A visual encoder and contact memory provide information for each direction. A neural regulator uses recent sensory and body signals to adjust four slowly changing concentrations. These influence the steering network together with the view and recalled contacts.](results/guide/brain.png)](https://26medias.github.io/artificial-life/brain.html#measurements)

[**Step through the working brain →**](https://26medias.github.io/artificial-life/brain.html#measurements) Start on decision 13, when the biter charges. Choose **Hide it**. The same light reaches the eye, yet the brain’s steering request swings about 150°. Select **Body** to see why the swimmer can’t turn that far in one stroke. On [the first decision](https://26medias.github.io/artificial-life/brain.html?step=1#measurements), both versions aim almost exactly the same way.

The internal signals work a little like hormones. A small neural network adjusts them, and each fades over time. A change in hunger can therefore influence how the swimmer responds to the same sight. The [training experiment](research/risk.md) rewarded survival. We didn’t tell the network which way to turn when it saw a particular color.

| Where does the behavior come from? | In the pond |
| --- | --- |
| **We programmed** | How light reaches the eye, how a touch becomes a memory, how bodies move and how the biter attacks. |
| **Training taught the brain** | How to use sights, past contacts and internal signals to choose movement. The network’s weights stay fixed during a visit. |
| **Each individual learns** | Which unfamiliar appearances led to food or injury in this life. The memories belong to that swimmer. |
| **Children inherit** | Traits such as swimming speed and turning ability, with small variations. A baby has to learn its own lessons about the biter. |

Some [other creatures](research/motor-learning.md) also update the connections in their brains as they live. Each study spells out which parts can change.

### What can Pip see?

[**Move Moss, the blue swimmer →**](https://26medias.github.io/artificial-life/vivarium.html?eye=0) At first Moss blocks the biter. Choose **A little aside**, then **Farther aside**. Watch the three red lines and the gold arrow.

[![Pip sees the biter in the same three directions. With Moss nearby those directions get 4% of the steering attention and Pip requests a push toward the biter. Farther aside they get 67% and Pip asks to swim away.](results/guide/sight.png)](https://26medias.github.io/artificial-life/vivarium.html?eye=4)

The same three parts of the eye receive exactly the same light from the biter. Moving Moss changes how the brain weighs that light. The gold arrow shows what the brain asks for, even when the body is still traveling the other way. Try **Take the biter away** to see how much difference its presence makes.

That’s one selected stroke. In [seven other brains](research/line-of-sight.md) we could change the response to a fully visible biter by moving a neighbor. A wider gap strengthened the response in four brains and weakened it in three.

[**Let both animals move →**](https://26medias.github.io/artificial-life/vivarium.html?chase=4&case=46135) The biter aims at Pip. We give Moss a copy of Pip’s bite memory. It saves Moss. Choose **Farther aside**. Now Moss gets bitten only with the warning. [How often does that happen?](research/two-swimmers.md)

[**Inspect your own animal →**](https://26medias.github.io/artificial-life/vivarium.html) Choose **Pip’s view** on the pond. Tap a fruit, visitor or neighbor. Removing it here changes a copy of the next decision. Close the view to return to the animal you were watching.

### How did Pip learn to swim?

[**Rewind training →**](https://26medias.github.io/artificial-life/brain.html#training) Two swimmers feel a bite. We erase the warning from one. With the first brain both get caught. Choose **Halfway**. Now both escape. Choose **Near the end**. This time only the one with the warning gets away.

[![Pip’s two training stages. A visual network learns to reconstruct a scene and predict touch. With that eye fixed, a second network learns to regulate internal signals and steer. Python exports a network file. At birth each swimmer gets its own empty memory. A bite changes that memory during life.](results/guide/swim.png)](https://26medias.github.io/artificial-life/brain.html#training)

The two curves come from Pip’s actual training run. On the left, the eye gets better at predicting a touch from four pictures. On the right, swimmers live longer in a world of moving food. Some meals also hurt them. The [browser](docs/creature-brain.js) loads the trained connections from [one file](docs/brains/197011.json). Each new life starts with a fresh set of internal signals and memories.

<details>
<summary>Follow the training through Python and JavaScript</summary>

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

[**Try the same bite twice →**](https://26medias.github.io/artificial-life/brain.html#signals) This swimmer has a different brain from Pip’s. Let it wait four seconds **before** the first bite and it struggles to escape the second. How can the wait matter if the memory is just as fresh?

[![A neural regulator reads three recent frames and four internal signals. Both swimmers wait four seconds. Giving one the fourth signal from a quick start increases its speed at the charge from 0.27 to 1.02 units per second. Only that swimmer escapes.](results/guide/endocrine.png)](https://26medias.github.io/artificial-life/brain.html?restore=4#signals)

While the body is still, the brain keeps working. Each signal starts at zero and builds up at its own pace. Choose **Restore signal 4** and [**Pause at the charge**](https://26medias.github.io/artificial-life/brain.html?restore=4&move=13#signals). We changed one number at the start of the chase. Watch how much faster the swimmer on the right is moving by the time the biter lunges.

In [256 fresh tests](research/second-chances.md) this brain escaped **256 times** with a quick start, **35** after the wait and **256** with that one change. [Try Pip](https://26medias.github.io/artificial-life/brain.html?network=197011#signals). Pip and six other brains escaped every time either way. Testing only freshly started brains would have hidden this difference.

## How does a beetle choose a direction?

A berry lies just beyond a log. Bean can smell it through the wood. The only way out is behind Bean. **Can a brain with just 49 adjustable numbers learn to walk away from food to reach it?**

[![A diagram of the beetle at step nine. Six readings and four values saved at step eight feed four neurons. A final neuron requests a turn 27.5 degrees left. Without touch it requests 2.4 degrees right.](results/guide/detour.png)](https://26medias.github.io/artificial-life/detour.html#inside)

Follow the two gold readings. Both feelers touch wood. Each neuron combines the six readings with its own copy of the four previous values. The green lines carry positive weights and the rust lines carry negative weights. The four new values go to the legs through one steering neuron. They also become the memory for step 10.

**Δ** is the change in scent from the body to each tip. The right tip smells more food. [Hide touch for one decision →](https://26medias.github.io/artificial-life/detour.html#inside) The dotted arrow shows the turn that the scent and the same recent history would have produced.

### What happens when one route is too long?

[![Two real walks with the same logs and berry. Bean follows the long top barrier and runs out of energy. Fig takes the short bottom route and eats on step 72.](results/guide/forest.gif)](https://26medias.github.io/artificial-life/detour.html?layout=lower)

[**Move the logs →**](https://26medias.github.io/artificial-life/detour.html) With short logs, both beetles get around the wood. Try **Long top**, then **Fig**. Tap the moss to move the berry, or [rewind training](https://26medias.github.io/artificial-life/detour.html#training) to see where these two ways of steering came from.

Training rewarded finding a meal quickly. We gave the beetles no map, directions or points for following walls. In a [separate test with 24 new brains](research/detours.md), we identified each brain’s favorite side beforehand. When that side was short they reached **12,288 of 12,288 meals**. When only the other side was short they reached **zero**. A perfect score had hidden a habit. Each walk starts with fresh memory.

[Build a ground animal](DETOUR.md) · [Python](examples/detour.py) · [JavaScript](examples/detour.cjs)

### Can one miss change the next trip?

[**Give Hazel another try →**](https://26medias.github.io/artificial-life/again.html) Four meals in a row, all by the bottom path. Swap the logs. Hazel follows the old route and runs out of energy. We return the beetle to the start. Which way will it go now?

Hazel has two kinds of memory. Four neurons carry information **between steps**. Three more values survive **between trips**. A small network updates them when the body reports a meal or a miss. The three values then adjust the sum inside each steering neuron on every step of the next walk.

[![Two copies of Hazel after trip five. The real miss and a false meal produce different memory values. The resulting first turns are 5.6 and 26.7 degrees left. The first copy walks around the top and eats. The other follows the long log and misses.](results/guide/hazel.png)](https://26medias.github.io/artificial-life/again.html#memory)

[**Watch both copies →**](https://26medias.github.io/artificial-life/again.html#memory) We picked Hazel because the difference is easy to see. In [24 other pairs of brains](research/return-trips.md), training with occasional changes helped after a swap. They reached **62%** of meals on trips 6–8, compared with **33%** for brains trained on steady ground. Leave the logs alone and steady training wins, **84% to 66%**.

[Try a beetle where forgetting changes no meals](https://26medias.github.io/artificial-life/again.html?pair=361002&trip=6#memory) · [How to wire the second memory](DETOUR.md#carry-a-result-into-another-trip)

## One brain, two bodies

Meet Nori. Its brain learned to feed through two openings as food drifted past. We gave the same network four feeding arms and changed what happens when one opens. **Can the body turn a useful memory into a trap?**

[![The same neural network opens arm 4. One body stays rooted and touches the depleted patch again. The other pulls itself to the patch, bringing fresh ground within reach.](results/guide/bodies.png)](https://26medias.github.io/artificial-life/bloom.html)

[**Watch both bodies →**](https://26medias.github.io/artificial-life/bloom.html) Nori can recognize the surface of a patch but can’t sense how much food is left. The rooted copy keeps returning to a harmless meal until it starves with full health.

[**Change just step 5 →**](https://26medias.github.io/artificial-life/bloom.html?step=5#fork) Hide the memory for one decision and this copy survives all 48 steps. Choose **Later** once. Hiding it on step 6 instead costs Nori a step of life.

This is a selected example. In [seven trained brains tested on fresh ground](research/roaming.md), access to memory cost rooted animals about six steps on average and helped walkers live about seven steps longer. [Try a shore where the walker dies first](https://26medias.github.io/artificial-life/bloom.html?shore=2) or [put the feeding network in your own simulation](BLOOM.md).

### Can an unused arm change a life?

[**Edit the body diagram →**](https://26medias.github.io/artificial-life/build.html) Tap the gold arm B to remove it. Both creatures now starve on step 14. Grow it back and one survives to step 48, even though it never opens B.

The extra arm changes the odds of using the others. [Move the line through the possible choices](https://26medias.github.io/artificial-life/build.html?step=4#chance) and both can survive. On [shore 2](https://26medias.github.io/artificial-life/build.html?shore=2), the same new arm leads to a fatal first meal. [Save your design and run it in Python or JavaScript.](BODY_PLAN.md)

## What does a baby inherit?

Meet Pebble, born in a different experiment called [the colony](https://26medias.github.io/artificial-life/colony.html). The picture below uses the parent's and newborn's actual readings at birth. Five traits can vary, including sight range and swimming speed. Pebble gets a fresh body and an empty memory.

[![At birth Pebble shares the parent’s movement network, can see slightly farther, starts at full health and has no memory of the coral visitor that bit its parent.](results/guide/family.png)](https://26medias.github.io/artificial-life/colony.html)

**What if we pass on one warning?** [Give Pebble the parent's memory](https://26medias.github.io/artificial-life/colony.html), then switch which visitor can bite. The same warning that helped the first time can now lead Pebble into trouble.

Across [1,949 other families](research/warnings.md), copying the warning cut the share of newborns bitten from **15.29% to 5.64%** when danger stayed the same. After a switch, it rose from **5.59% to 8.21%**. We copied the memory ourselves. Whether a way of passing on warnings could evolve is a separate question.

To see what happens over generations, [follow Mica’s family tree](https://26medias.github.io/artificial-life/nursery.html). Try changing the food supply. Even a pond that stays full can lose a whole family.

### Can a body shape disappear?

A creature eats **thirteen times in a row and dies of hunger**. Its two arms point opposite ways. One bite pulls the animal to a meal. The other arm takes it straight back. The problem starts on the third bite.

[![A loop from an inherited arm angle to surface readings, a trained brain, feeding and reproduction. The same return trip brings in either 2.19 or 1.17 food. Each step costs two. Longer lives give a parent more chances to pass on its angle.](results/guide/inheritance.png)](https://26medias.github.io/artificial-life/lineage.html)

[**Try moving the food →**](https://26medias.github.io/artificial-life/lineage.html) Then [watch 24 generations](https://26medias.github.io/artificial-life/lineage.html#families). Each group starts with 16 straight bodies out of 64. In the first group, that grows to 54 on the fast shore and falls to zero on the slow one.

Is that typical? With [six other trained brains](research/angles.md), straight bodies accounted for **39%** of descendants with fast regrowth and **3.4%** with slow regrowth. We designed the way parents are chosen. The only inherited trait here is the angle between the arms.

## What surprised us?

**Forgetting can help.** Imagine waking up with your left and right controls reversed. In [one movement task](research/motor-learning.md), only 12 of 1,024 creatures gained more energy than they spent when they kept everything they had learned about moving. When those old habits faded by 1% each step, 1,017 did.

**Finding food again can look like remembering a place.** In a landscape made of identical repeating tiles, a creature can reach another copy of a meal by continuing forward. [Tracking the actual locations](research/tiles.md) showed that 82.79% of later meals came from a different copy. [Change the direction of arrival](https://26medias.github.io/artificial-life/returns.html) to see how a turn can reveal a hidden preference.

### Can they discover flocking?

[![Fourteen swimmers start in identical positions. With neighboring swimmers visible, they form a traveling group. With the same brains but their neighbors hidden, they scatter.](results/guide/flock.gif)](https://26medias.github.io/artificial-life/flock.html)

[**Scatter the flock →**](https://26medias.github.io/artificial-life/flock.html) · [How the 50-weight brain works](FLOCKING.md#follow-a-turn)

Sometimes. The swimmers above have a much simpler brain than Pip’s. We selected groups for surviving hunger and pursuit. There was no reward for lining up. In [the original study](research/pressures.md), they traveled close together in the same direction on **53.65%** of measured steps. [Scrambling the motion they saw](FLOCKING.md#how-often-does-it-happen) was enough to break up the flocks.

Did flocking itself help them survive? That’s harder to establish. In [a separate experiment with competing families](research/turnover.md), descendants lived longer while traveling together **less** than comparison groups.

[Explore the findings by question](FINDINGS.md) · [See what the evidence supports](RESEARCH.md) · [Read the long-term mission](MISSION.md)

These are experiments with simplified organisms. An escape is observable. Subjective fear, general intelligence and open-ended evolution remain open questions.

## Build a different creature

Imagine a hopper on a chain of lily pads. Its entire world is a network of 43 places. It can sense the food on five reachable pads, including the one under its feet. We can follow its first decision all the way through the [Python code](examples/hopper.py).

[![A real first step. The world connects site 11 to sites 9 through 13. Five food readings become five weights. The body chooses the second connection and lands at site 10. When the food there is removed it stays where it is.](results/guide/hopper.png)](BUILD_A_CREATURE.md)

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

On Linux with Python 3.12, install the CPU build and run the paired population example.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . --no-deps
python -m examples.community
```

Open `runs/community.json` in the [trajectory inspector](https://26medias.github.io/artificial-life/inspect.html). The viewer reads the file locally. The same simulation works without a renderer.

```bash
python -m examples.anatomy                    # compare three bodies step by step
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
