# Building organisms with the Python framework

Artificial Life lets you give an organism senses, a body and a way to make decisions, then run it in a world you can change. **Headless** means the simulation works without drawing a picture. You can replay the same morning with one memory removed or run a thousand different worlds together.

[Start with one hopper](BUILD_A_CREATURE.md) · [Architecture diagrams](README.md#how-a-creature-works) · [Glossary](GLOSSARY.md) · [Mission](MISSION.md) · [Engine source](alife/core) · [Research log](research/README.md)

Try changing [a feeding animal’s anatomy](https://26medias.github.io/artificial-life/build.html). The [saved body plan](BODY_PLAN.md) selects receptors, movement and memory access. Its [Python host](examples/body_plan.py) assembles those parts with the same engine used below.

This page is a reference. If you’re new, run the first example below and follow one step. The table lets you jump to a particular change you want to make.

| I want to… | Start with |
|---|---|
| Build an organism | [First run](#run-a-first-experiment) · [Use my own simulator](#run-a-brain-in-another-simulator) · [Component boundaries](#what-belongs-where) · [Software map](#where-does-the-code-run) · [Training to deployment](#how-a-trained-brain-reaches-a-simulation) · [Energy](#reference-energy-accounting) · [Bodily needs](#sense-two-competing-needs) |
| Change what it can sense | [Encoders and attention](#local-encoders-and-attention) · [Active sensing](#let-each-body-learn-which-sensory-comparisons-to-trust) · [Optical history](#transfer-a-temporal-eye-from-one-body-to-a-population) · [Smell](#put-sight-and-smell-into-a-shared-habitat) |
| Change how it learns | [Recurrent state](#a-recurrent-brain-for-a-variable-number-of-sites) · [Lifetime learning](#learn-a-policy-inside-one-life) · [Routes](#learn-routes-from-sensory-changes) · [Regulation](#let-neural-signals-regulate-private-learning) · [Credit assignment](#regulate-which-private-weights-change) |
| Change what it can do | [Movement](#competing-populations-and-private-movement) · [Contact](#put-independently-controlled-bodies-in-physical-contact) · [Steering options](#learn-when-to-use-an-inherited-motor) · [Sensitivity](#adapt-a-private-feedback-scale) |
| Study inheritance | [Generations](#whole-generation-replacement) · [Training in a population](#learn-from-a-population-as-it-lives) · [Births and deaths](#give-a-feeding-population-a-life-cycle) · [Inherited synapses](#give-each-body-its-own-rule-for-choosing-a-motor) |
| Test an explanation | [Interventions](#temporary-interventions-on-a-controller) · [State and replay](#inspect-replay-and-intervene) · [Spatial histories](#compare-spatial-histories) · [Movement statistics](#measure-movement-across-births-and-deaths) |

## Run a first experiment

Use Python 3.12 and the pinned PyTorch version for the recorded runs. From the repository root on Linux, a CPU installation is sufficient for these examples.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . --no-deps
python -m examples.transfer --steps 400 --worlds 32
python -m unittest tests.test_runtime tests.test_spatial tests.test_habitats -v
```

The transfer example runs the **same hand-written response** through five configurations. It takes samples at an arbitrary number of local ports, favors larger readings and opens its intake more when its energy reserve falls. A rooted body can change intake only. An inertial body combines port outputs into local thrust. A rotor has a finite turning rate. An inertial body in a volume has three thrust axes. A graph hopper chooses an outgoing edge. There is no switch on the organism's name in the engine or controller.

### Follow one step

```python
import torch
from examples.transfer import build

engine = build("rotor", capacity=16, founders=6)
state = engine.start(worlds=8, seed=1171)
with torch.no_grad():
    step = engine.step(state)

record = step.records["population"]
print(record.observations["local.samples"].shape)  # [8, 16, 8, 1]
print(record.actions["ports"][0, 0])
print(step.state.groups["population"].size)
```

Run a set of worlds together by increasing `worlds`. Set `engine.to("cuda")` **before** calling `start` for GPU execution. The runtime does not need a graphical display, browser or game loop.

The four numbers in `[8, 16, 8, 1]` mean eight separate worlds, sixteen possible bodies per world, eight directions around each body and one food reading in each direction. To follow one creature, read the record at `[0, 0]` for the first world and first body. If it dies, a newborn can later take over that slot. Check `record.uid` before joining observations from different steps.

## Where does the code run?

<a href="README.md#where-does-the-code-run">
  <picture>
    <source media="(max-width: 680px)" srcset="results/guide/narrow/code-map.png">
    <img src="results/guide/code-map.png" alt="A beetle’s recorded decisions and a trained swimming network follow different paths from Python into the browser.">
  </picture>
</a>

**Follow a beetle through a recorded decision.** In [examples/anatomy.py](examples/anatomy.py), `record` asks [Engine.step](alife/core/runtime.py) to advance a world with one beetle. Its [antennae, legs and habitat](alife/habitats/detour.py) work with a steering controller. We run another copy with the touch readings hidden. [The file](docs/anatomy.json) contains both decisions, the resulting states and each next observation. The [viewer](docs/anatomy.js) reads the measurements and lets you compare the two cases. It also has recordings of a feeder and a hopper. To change the experiment, edit the example and run `python -m examples.anatomy --out docs/anatomy.json` in the full checkout.

**Follow a brain into a new world.** Pip’s [training loop](alife/learning/risk.py) uses a specialized simulator, `Course`, to run many short lives at once. Each step calls a sensor, the brain, the body and the habitat. The [exporter](tools/export_creatures.py) writes a [network file](docs/brains/197011.json). The [JavaScript controller](docs/creature-brain.js) loads those connections. On each stroke, [PondWorld](docs/pond-world.js) sends each animal’s input and private state, collects the requests, then settles movement and contact. [PondArt](docs/pond-art.js) only draws the result. You can [simulate a chase in Node](examples/two-swimmers.cjs) without drawing it.

To give an animal a new body, start with the [engine components](#what-belongs-where). To give an existing world a trained controller, start with [the Python host](#run-a-brain-in-another-simulator) or [the JavaScript kit](HOSTING.md). Keep the brain’s input format and units consistent. The host owns the world, including what the animal can sense and where a movement takes it.

## How a trained brain reaches a simulation

Consider Pip, the swimmer in the [pond](POND.md). Three programs cooperate. Python fits the network, an exporter keeps the parts needed for decisions, and a small JavaScript host runs the network inside each animal. Other experiments can stay in Python for the entire life.

<a href="https://26medias.github.io/artificial-life/brain.html#training">
  <picture>
    <source media="(max-width: 680px)" srcset="results/guide/narrow/swim.png">
    <img src="results/guide/swim.png" alt="The optical encoder learns from four images, then stays fixed during survival training. The final model is exported. The host allocates new internal state for each life.">
  </picture>
</a>

1. [Predict contact](alife/experiments/looming.py). At every decision, four panoramas of 64 directions with six light readings per direction pass through a circular convolutional network. Its 16 values per direction and five contact scores per direction carry forward. The image reconstruction and touch signature outputs helped train the eye. We leave them out of the browser.
2. [Learn to survive](alife/learning/risk.py). The [controller](alife/neural/risk.py) combines those 21 visual features and three recalled contact measurements for each direction. A neural regulator uses attention to pool information from the view. It receives three successive frames of pooled features, contact feedback and internal needs, together with the previous four concentrations. Its outputs drive [separate equations for accumulation and decay](alife/neural/regulation.py). Steering also gets direct access to the local features. The controller learns how to use these paths.
3. [Export a network](tools/export_creatures.py). Keep the trained encoder, contact predictor, attention, regulator and steering connections. Leave out the critic, which estimates the return during training. The host loads [197011.json](docs/brains/197011.json). It records checksums of the two training files that supplied these weights. The [saved stages](tools/swim_checkpoints.py) keep the same eye and substitute the changing parameters every 100 updates.
4. [Run a body](docs/pond-world.js). Each tick, the host gathers light, records the previous contact, asks for a movement distribution and retains the new state. The training body sampled one of nine choices. The pond body blends those choices into a push and has a turning limit. The host checks for contact along the intended paths before settling the bodies. A new swimmer calls `initial()` even if it shares the compiled brain with its parent.
5. [Intervene](docs/swimming.js). The host may copy the world before the predator returns, delete one learned association and continue both histories. [Try an early brain](https://26medias.github.io/artificial-life/brain.html?updates=600#training) and [a later one](https://26medias.github.io/artificial-life/brain.html?updates=1100#training). Each switch to a different training stage starts two fresh animals.

The curves average contact loss in groups of 50 updates and survival in groups of 25. See [the result and training records](research/swimming.md) for the exact measurements, validation and the limitations of this transfer.

**What can change when nothing moves?** In this swimmer, a neural regulator reads three snapshots of the senses and body and four old concentrations. It sets a release rate for each. The [update equation](research/second-chances.md#how-one-signal-changes) combines release with programmed decay, saturation and interaction. A new concentration influences both the current movement and the next update. [Change one signal in the working brain](https://26medias.github.io/artificial-life/brain.html?restore=4#signals) or see [how to copy one without changing the body or memories](docs/second-chances.js).

## Run a brain in another simulator

For Node and browser hosts, [load the trained visual controller](HOSTING.md) and run `node examples/visitor.cjs`. The JavaScript host computes a full circular image, receives a movement and decides contact using both trajectories.

Use [BrainBatch](alife/core/host.py) if your host already owns the scene, physics and life cycle. Send one frame of sensory measurements per individual. Receive motor requests in the same row order. Keep the returned state for the next frame.

The [working example](examples/hosted.py) connects a [trained controller](research/adaptation.md) to a circular track. Try `python -m examples.hosted`. Each body measures three surfaces with six channels each. It picks a site, moves there and feels the result at the next decision. The host reverses surface effects at tick 11. Both bodies sample the old location once more and change position at tick 12. This is one trace. The example verifies the wiring and does not estimate how often that behavior occurs.

```python
from pathlib import Path
import torch
from alife.core import BrainBatch
from alife.experiments.adaptation import restore

model, _ = restore(Path("results/adaptation/policies/hybrid-401.json.gz"))
brains = BrainBatch(model, capacity=4)
state = brains.start(worlds=1, seed=319)
ids = torch.tensor([[21, 52]])
senses = {"sites": torch.zeros(1, 2, 3, 6), "feedback": torch.zeros(1, 2, 2)}
with torch.inference_mode():
    step = brains(state, ids, senses)
    state = step.state
    print(step.actions["site"])    # zero-based, ordered like ids
    print(step.signals["levels"])  # four concentrations per body
```

Replace the zeros with measurements from your environment. This policy expects a one-hot contact result in the order gain, injury, or two zeros before its first contact. Other controllers define their own channels and motors. Route only information each body can sense. In particular keep the effect of an untried site out of its observations. Use one batch per controller and update the world after all bodies have proposed their actions.

- **Identity.** Submit the complete roster as `torch.long` IDs of shape `[world, row]`. Rows can change order or count up to capacity. Each living ID must be unique within its world. Use −1 for padding, including an empty world. A missing ID ends a life. A later return starts fresh. Give a direct replacement a new ID. An ID reused without an intervening absence looks like the same life.
- **State.** Each tensor in `senses` starts with the same two axes. Actions and signals are zero on padding. Private state uses stable internal slots. For an occupied input row `r` of world `w`, `step.slots[w, r]` indexes `state.memory` and `state.genes` in that world. The controller sees receptor channels, genes, private memory and a random stream. Host IDs and the roster remain outside it.
- **Birth.** Pass a `Genome` when constructing the batch. For an arrival, optionally give `parent=` a tensor shaped like the IDs, containing a parent ID from the previous frame. Give other entries −1. A parent may leave in the same transition. Only inherited genes pass to a child. The controller initializes all private state anew.
- **Execution.** Move the batch to the desired device before `start`. Keep the tensors there. ID validation synchronizes the device once per call. Use `torch.inference_mode()` during ordinary simulation. Retain the last state as read-only to branch a decision. Full replay also requires matching the host's world and randomness.

The [tests](tests/test_host.py) compare the host with the native engine using identical observations and matching slots. They follow a private learner with four probes in a plane and seven in a volume, including deaths and row permutations. The two simulators must implement compatible sensory and action semantics. Changing the number of worlds, slot capacity, roster or device can change random samples.

## What belongs where

<a href="https://26medias.github.io/artificial-life/anatomy.html#build">
  <picture>
    <source media="(max-width: 680px)" srcset="results/guide/narrow/engine.png">
    <img src="results/guide/engine.png" alt="One Python Engine step per animal. Follow the sensor, controller, body and habitat that turn a beetle, feed Nori or move a hopper. The step contains both a record of the decision and a new state.">
  </picture>
</a>

[Choose a component and follow one step.](https://26medias.github.io/artificial-life/anatomy.html) The examples show how different classes implement the same four interfaces. An `Organism` supplies the first three plus an optional genome. All the organisms in one world share a habitat. The engine holds their requests until every group has finished choosing.

Run `python -m examples.anatomy` for a short comparison. Add `--raw` to see the brain’s request and the body’s proposed movement side by side, or `--out runs/steps.json` to save all six decisions. [The example](examples/anatomy.py) uses `inspect_life` to retrieve the same individual before the action and at its next observation. See `before.observations` for what the brain saw, `before.actions` for its request, `before.intents` for the body’s proposal and `before.events` for what happened. The `after` entry holds the next body state, memory and readings. A beetle with touch muted for a single step can feel again in that next reading.

The [paired records](docs/anatomy.json) also include scene details and part names for the reader. These stay outside the controller. Use `python -m examples.anatomy --check` to compare a fresh run with the published values on the same software and hardware.

| Component | Inputs | Outputs and responsibility |
|---|---|---|
| [Genome](alife/core/genetics.py) | A layout or a batch of parents' genes | Founder traits, bounded mutation and offspring genes. Override the two methods for a different representation. |
| [Body](alife/core/components.py) | Placement, genes and motor requests | Develop the initial body. Convert subsequent requests to physically realizable intents. |
| [Sensor](alife/core/components.py) | The physical state of the world and a population key | Measure local channels. This adapter is a trusted boundary. Keep roles, hidden parameters, identities and future outcomes out of the observation. |
| [Controller](alife/core/components.py) | Measurements, previous private state, genes and a random stream | Return a `Decision` with actions, replacement private state and diagnostic signals. Parameters can be shared by all lives. |
| [Habitat](alife/core/components.py) | All populations' proposed intents in one frame | Resolve interactions, physiology, survival, replacement fields, reproduction requests and measured events. |
| [Engine](alife/core/runtime.py) | Habitat and named organism specifications | Keep time, allocate slots, apply inheritance, initialize newborns and return the next state and a per-population record. |

A habitat and a body must agree on intent and state keys. The runtime makes these dependencies explicit without imposing a universal body or action space. To add another organism to the landscape, specify its receptor geometry, action interpretation and cost model. To replace the landscape entirely, implement `Habitat.start` and `Habitat.forward`. The exchange test in [test_runtime.py](tests/test_runtime.py) is a minimal example with no geometry.

### Axes, ownership and timing

- Individual tensors begin with **[world, slot]**. Additional axes can describe channels, appendages, a sensory image, a memory bank or weights. World fields have one row per independent world.
- Treat the input state, its tensors and shared module parameters as read-only during a step. Components return new state. The engine masks empty slots and checks metadata. `debug=True` adds finite-value checks, which can synchronize a GPU.
- Each population has its own fixed capacity. A UID of −1 denotes a vacant slot. Use (population name, world index, UID) to follow an individual. A slot number is temporary.
- At tick t every sensor sees the same world. All organisms propose actions, then the habitat resolves interactions once. The record's UIDs, actions, events and deaths belong to tick t. Its newborn mask indexes tick t+1. Newborns act on the following tick.
- Birth bids are limited to one per active parent per tick. Death frees a slot immediately. The engine chooses randomly among excess bids within a world. Only accepted bids debit a surviving parent. The body receives a placement and inherited genes. The controller initializes fresh memory. Private learned state has no implicit route through inheritance.
- Engine state has no implicit running statistics. Keep each individual's recurrent state and acquired weights in its memory. Controllers remain ordinary PyTorch modules, so gradient computation is opt-in via the surrounding PyTorch context. Discrete survival and allocation steps are not differentiable.

### Perception

[Panorama](alife/spatial/sensors.py) resolves the nearest visible surface independently along each ray. All embodied populations participate. Static geometry can enter through the same material interface, including a surface absent from the organism designer's assumptions. The image contains proximity, presence, physical material channels, relative motion in a body frame and contact. Angular resolution belongs to the receptor. A panoramic eye, a narrow field or a 3D array can share the intersection code.

[Receptors](alife/spatial/sensors.py) sample continuous fields at body-relative locations. [Grid](alife/spatial/fields.py) implements interpolation, deposition, diffusion and simultaneous local competition. Closed boxes reflect at boundaries. Periodic ray casting uses the closest image of each object, so keep reach plus object radius below half the shortest side. The reference spatial bodies are permeable to one another. Visibility surfaces provide sensory geometry, not rigid-body collision mechanics. The graph adapter measures adjacent stores without returning node identities. The transfer baseline uses field samples and internal energy only.

### Save, fork and replay

```python
from alife.core import checkpoint

recipe = {"experiment": "rotor", "capacity": 16, "founders": 6}
checkpoint.save("runs/tick.pt", engine, step.state, recipe=recipe)
second = build("rotor", capacity=16, founders=6)
restored = checkpoint.load("runs/tick.pt", second, recipe=recipe)
branch = restored.clone()
```

Checkpoints include shared weights, dynamic world fields, bodies, genes, ages, identity counters, private memory, seed and tick. Supply the same experiment configuration and trusted implementation on load. Put all non-tensor configuration in the recipe. The format stores data with PyTorch's weights-only loader. It does not package arbitrary code or optimizer state.

The runtime gives each phase a named random stream derived from the seed and tick. Fork a stream for independent subcomponents. Keep stochastic behavior on those streams, avoid global random draws and batch-wide normalization across worlds. Replaying a branch requires the same shapes, implementation, software and device. Parallel floating-point reductions can give small differences, especially when several agents withdraw from the same cell on GPU. Do not assume bitwise agreement across devices.

### Walk around an obstacle

One ground animal is small enough to [see every neuron](DETOUR.md#follow-one-signal). Run `python -m examples.detour`. The example uses `build(world, weights, 120).double()` from [the clearing](alife/habitats/detour.py). The animal gets 120 attempts to turn and move. Every world has one starting position and one individual. Use `engine.start(worlds=n)` to run `n` independent fields together.

| Engine component | What reaches it |
| --- | --- |
| `Antennae` | The animal's pose and last blocked step, rectangles and scent sources. [Sample the summed field and test the full length of a feeler.](alife/spatial/barriers.py) |
| [`Turning`](alife/neural/turning.py) | Six readings plus four private values. The network requests one turn. The four new values stay with that animal. |
| `Legs` | The turn request and current heading. Set a new heading and propose a displacement. |
| `Clearing` | Resolve that displacement against solid wood. Spend energy, test the mouth against food locations and issue the `ate` and `blocked` events. A blocked step still turns the body. |

Pass `start[n, 3]` for x, y and heading, `wood[n, logs, 4]` for center x, center y and two half-extents, `air[n, sources, 3]` for x, y and emission and `meals[n, foods, 2]` for edible locations. Use one type and device for field tensors, network weights and the engine. `sample` in [the search code](alife/experiments/detours.py) produces single precision training fields and double precision extended fields. [Test fields](alife/experiments/evaluate_detours.py) use double precision throughout.

Stop reading an individual at its first `ate` or death. When a meal ends one trial ahead of others, the batch keeps its position, meal flag and remaining energy. An engine call still computes neural updates for living slots. The specialized search loop records first arrivals only. There are no interactions between parallel copies.

### Carry a private state between events

The [paired trip example](examples/return_trips.py) has two clocks. Four fast steering values update each step. A slower network updates once per meal or exhaustion. The host retains that second state across trials. This lets previous outcomes alter the next response while keeping a single set of trained weights.

[`feedback.update(private, signal, weights)`](alife/neural/feedback.py) accepts `[..., k]` private values, a scalar `[...]` per event and `[..., 2*k*(k+1)]` parameters. A shared set of weights can broadcast over individuals and worlds. For row `j`, store `A[j, :]`, `c[j]`, `b[j]`, `B[j, :]` in that order. Every output uses the same old state. `feedback.readout` takes a flattened row-major matrix of `p × k` weights to produce `p` signals.

```text
updated = tanh(A @ private + b + signal * (B @ private + c))
output  = W @ updated
```

The core update has no concept of eating, directions or trial numbers. [The adapter](alife/experiments/return_trips.py) supplies +1 for a meal, −1 for exhaustion and a blank vector for the first walk. The 85 learned weights consist of 49 for turning, 24 for the event update (`k = 3`) and 12 for readout (`p = 4`). The four outputs change the fast biases for one trip. `effective` clones the steering weights before adding the offsets. The internal steering activity starts at zero.

For `c` networks in `n` independent fields, store weights as `[c, 85]` and memory as `[n, c, 3]`. The effective steering weights have shape `[n, c, 49]`. Feed a boolean `[n, c]` meal result into `remember` after each trip. The [illustrated walk](DETOUR.md#carry-a-result-into-another-trip) uses a single individual. Try changing just one event in [the browser](https://26medias.github.io/artificial-life/again.html#brain) and follow the changed numbers into the next movement.

## Reference energy accounting

[ResourceWorld](alife/habitats/resource.py) replenishes a scalar stock, moves all participants and distributes available resources to competing bodies in proportion to requests at each site. Intake, metabolic loss, overflow and death are recorded separately from the allocation of offspring. An accepted birth transfers stores between bodies. The accounting test compares initial field plus body energy with final field plus body energy, adding external replenishment and subtracting losses. It exercises births, deaths, empty rows and full populations.

These rules are replaceable modeling choices. They are intentionally simpler than the conditions needed to infer natural evolution or animal physiology.

## Sense two competing needs

[Reserves](alife/physiology.py) carries energy and integrity in the last dimension of a tensor. Food, damage, effort and passive changes all take effect together. The body dies if either store runs out. A contact can save a hungry individual while killing a well-fed one that is close to losing its remaining integrity.

```python
import torch
from alife.physiology import Reserves

law = Reserves()
stores = torch.tensor([[2., 8.], [8., 2.]])
active = torch.ones(2, dtype=torch.bool)
for amount in (0., 5.):
    both = torch.full((2,), amount)
    after, alive = law.settle(stores, active, food=both, damage=both)
    print(after.tolist(), alive.tolist())
```

The first branch waits. Only the second individual survives. In the second branch both take the same risky meal. Only the first survives. Use `law.sense(stores)` for the fractions visible to an internal receptor. The simulator can keep physical quantities in other units.

The [feeding adapter](alife/habitats/reserves.py) couples this physiology to a stream of changing surfaces. The [controller](alife/neural/appraisal.py) puts the readings into the regulator's recent history. The motor can see its two concentrations alongside the embedded surface measurements and private recall. This example uses an untrained controller to trace a single step.

```python
import torch
from alife.habitats.reserves import build
from alife.neural.appraisal import Appraisal

torch.manual_seed(7)
brain = Appraisal(internal=2)
engine = build(brain, slots=2, debug=True)
with torch.inference_mode():
    state = engine.start(8, seed=187003)
    step = engine(state)
    record = step.records["bodies"]
    print(record.observations["internal"][0])
    print(record.signals["levels"][0])
    print(record.actions["intake"][0])
    print(record.events["after"][0])
```

Each row is one body in the first world. Action zero waits. Other actions open the corresponding inlet, starting at one. The observer can read the final amounts even on a fatal step. A survivor senses the result on its next decision. To keep the physical consequences while withholding the readings, pass `internal=False` to `build`. This feeds .5 for both readings throughout the life. The [experiment](research/hunger-design.md) also trains a controller under that restriction. [Tests](tests/test_hunger.py) compare the general engine with the faster training path through death.

### Move the same intake controller onto a surface

The [roaming adapter](alife/habitats/roaming.py) measures every tip on a body. An opening samples the chosen tip's cell. A mobile body also steps to the selected point. An anchored body samples without moving. A wait does neither. All residents using a cell share the available food. On an injurious cell, injury scales with the amount absorbed. The body feels the result and its remaining reserves. Only the observer sees the full map, the amount still present and the underlying effects.

```python
import torch
from alife.habitats.roaming import build
from alife.neural.appraisal import Appraisal

torch.manual_seed(7)
brain = Appraisal(internal=2)
for rooted in (True, False):
    sim = build(brain, slots=8, anchored=rooted, regrowth=0.25)
    with torch.inference_mode():
        state = sim.start(16, seed=189001)
        step = sim(state)
        rec = step.records["bodies"]
        print(rec.observations["sites"].shape)
        print(rec.actions["intake"][0])
        print(rec.events["received"][0])
```

This example starts both worlds with the same untrained network and first views. Each body has its own private state. For another geometry pass `grid` and `offsets` together. For instance, `Grid(Box((4., 4., 4.), True), (5, 5, 5))` and `sphere(7)` from `alife.spatial` give each body seven probes in a periodic volume. The [transfer experiment](research/roaming-design.md) uses four probes in a plane. The volume is an interface test.

### Bound the time lost to decisions

For a finite set of living states and a fixed external schedule, [hindsight](alife/analysis/survival.py) computes the greatest achievable survival at each decision on a recorded path. A transition table maps each state and action to the next state, using −1 for death. The action mask lists the opportunities at each time. It must remain valid even if earlier actions change. Each surviving step counts once.

```python
import torch
from alife.analysis.survival import hindsight

# State zero can rest safely. Action one takes it to state one.
# In state one a body must take action one to survive.
table = torch.tensor([[0, 1], [-1, 0]])
menu = torch.tensor([[True, True], [True, False]])
path = torch.tensor([0, 1, -1])
taken = torch.tensor([1, 0])
audit = hindsight(table, menu, path, taken)
assert audit.lost.tolist() == [1, 0]
assert not audit.avoidable.any()
```

The body survives its first decision. That decision leaves no way to survive the second one. The only lost step is assigned to the earlier action. The calculation sees the entire schedule. The organism does not. The [meal ledger](alife/analysis/meals.py) builds this table for two reserves and checks the total against measured survival. For a mobile body whose actions change the next scene, a schedule replay alone cannot establish this bound.

## Local encoders and attention

`alife.neural.encoding.PointCodec(channels, latent, hidden)` applies one shared function to all sensory sites. `code = codec.encode(samples)` preserves the site axis. Use `codec.decode(code)` for a reconstruction loss. `AttentionPool` computes location weights from a private context and local features. Include coordinates in those features when location matters. The optional `moments` reduction projects a field onto body directions. It discards angular detail, so it is an explicit architectural choice.

For a concrete 2D example, `alife.retina.Retina(grid, reach)` expects a scalar stock field and bodies with five material channels. `alife.retina.pretrained()` loads a small reference model for the instrument. The [compression study](research/perception.md) shows how to test new environments against raw and linear controls before attributing a behavior to cognition.

### Read a moving chemical trail

[Plume](alife/spatial/transport.py) samples a finite history of releases directly at any set of points in a periodic volume. Pass the newest release first, one tick old. The source positions have axes `[..., age, source, dimension]` and the amounts `[..., age, source, compound]`. Supply one steady flow per batch item to carry earlier deposits downstream. The result combines every source into one concentration per receptor and compound.

```python
import torch
from alife.spatial import Box
from alife.spatial.transport import Plume

plume = Plume(Box((8., 8.), periodic=True))
positions = torch.tensor([[[.4, .0]], [[.3, .0]]])
amounts = torch.tensor([[[.2, .8]], [[.2, .8]]])
sites = torch.tensor([[.1, .0], [-.1, .0]])
local = plume.sample(positions, amounts, sites, flow=torch.tensor([.02, .0]))
assert local.shape == (2, 2)
```

This approximation discards deposits outside the history and Gaussian tails beyond four standard deviations. The support must fit in half the shortest side of the box. Use `Grid` to maintain a persistent field with arbitrary deposits and withdrawals.

### Share memory keys between senses

[Concurrent](alife/neural/coincidence.py) holds an independent encoder and decoder per sensory array. Each input ends with `[frame, site, channel]`. Receptor counts can vary, while the number of frames and channels stay fixed per encoder. Pooling removes absolute direction. Use the local features separately if an action needs spatial detail.

```python
from alife.habitats.trails import Trails, environment, sense
from alife.neural.coincidence import Concurrent, coincidence

scene = Trails()
x = sense(scene, environment(scene, 16, 72))
model = Concurrent({"light": 6, "odor": 9})
z = model(x)
loss = coincidence(z["light"], z["odor"])
eye = model["light"]
reconstructed = eye.decode(eye.encode(x["light"]))
query = model({"odor": x["odor"]})["odor"]
assert query.shape == z["light"].shape == (16, 12)
```

These initial weights are random. The [paired sensory experiment](research/coincidence-design.md) trains on simultaneous observations, freezes the encoders and uses `Episodes` to associate a stored key with the effect of a contact. Matching uses other worlds only during training. The private reader works with one body's own sensory history.

### Learn a sensory association inside one life

[Pairing](alife/neural/pairing.py) learns to predict a vector from a second vector measured at the same time. Pass one reading per body, such as the outputs of two sensory encoders. The weights belong in the controller's private state. Each newborn starts from zero. No negative examples, labels or measurements from other organisms are needed.

```python
import torch
from alife.core import Layout
from alife.habitats.trails import Trails, environment, sense
from alife.neural.pairing import Pairing

layout = Layout(16, 1, torch.device("cpu"))
link = Pairing(9, 6, rate=0.1)
weights = link.initial(layout)
scene = Trails()
for i in range(8):
    both = sense(scene, environment(scene, 16, 73, i))
    light = both["light"].mean((1, 2))[:, None]
    odor = both["odor"].mean((1, 2))[:, None]
    odor = odor - odor.mean(-1, keepdim=True)
    weights = link.observe(weights, odor, light)
prediction = link(weights, odor)
assert prediction.shape == (16, 1, 6)
```

The inputs and predicted directions are normalized. The update skips a blank vector in either sense. Pass a boolean `valid` mask shaped like `[world, slot]` to limit updates to a subset of bodies. A probe can read any number of times without updating. The [private calibration test](research/calibration-design.md) changes the input wiring and uses entirely new materials for its probes.

### Branch a moving life at a decision

Run `python -m examples.branch_senses`. This [short example](examples/branch_senses.py) transfers a trained motor to a body that can measure light and odor together. The [private projection](alife/neural/twilight.py) updates only while both arrays are active. At tick 48, the example compares the next 48 decisions with and without the acquired link.

```python
import torch
from examples.branch_senses import compare

torch.set_num_threads(2)
day, learned, erased = compare()
gains = learned.contacts[..., 0].sum(0)
injuries = learned.contacts[..., 1].sum(0)
delta = (learned.rewards - erased.rewards).sum(0)
print(delta.mean().item())
```

In this small CPU example 127 of 128 individuals changed at least one action. Both versions lost net units in darkness. Use the [matched multi-controller experiment](research/twilight-design.md) for population estimates.

[Course.segment](alife/learning/encounters.py) accepts a decision boundary, an exclusive stop tick and the original schedule of action draws. It returns a trajectory and a new boundary containing fields, body and memory. To branch, replace just the tensors of interest in a fresh mapping. Keep the original tensors read-only. Reuse the same draw schedule in both branches. `earlier.followed_by(later)` joins consecutive trajectories with matching signals. The optional `observe(tick, readings, memory)` callback can record local evidence before a decision. The simulator ignores its return value.

## A recurrent brain for a variable number of sites

`alife.neural.sites.SiteBrain` implements the controller interface for a body that can address one local site per action. The receptor contract is a tensor called `sites` with axes [world, slot, site, measurement] and a tensor called `feedback` with axes [world, slot, effect]. The action is one integer `site` per organism. The decoder has shared weights across sites. The number and order of sites can change between steps. A spatial head can use a site to address a direction, a field sample or a nearby location. A controller for a different action space can reuse the components separately.

| Component | What persists privately | Update |
|---|---|---|
| Attention and working state | Recurrent state and previous local choice | Each decision |
| Predictor | Forecast for the last site | Updated after choosing, compared with the next bodily feedback |
| Episodic memory | A queue of local keys and sensed effects | Each experienced contact, with similarity and recency weighting |
| Plastic map | Matrix from local key to effect | Gated delta update on the last sampled key, then available for all current sites |
| Neural regulator | Recent frames, phase and previous secretion | Local clock. Held secretion between updates |
| Concentrations | Bounded pools | Each tick, with separate retention, uptake and inhibitory interactions |

The experiment trains the shared parameters. It passes no trainer loss or unchosen outcomes into the policy. Memory and fast weights reset in `initial`. A genome can provide a scalar `plasticity` trait with shape `(1,)` to shift the write gate before its sigmoid. The trait is a predisposition. Its presence does not pass down any association.

A site predictor and a history-dependent write mechanism are strong architectural assumptions. The [private learning study](research/adaptation.md) includes a parameter-matched recurrent alternative and quantifies the additional state.

### Remember a site before acting on it

[FieldMemory](alife/neural/field_memory.py) can attach a vector of recalled features to each local measurement. It has no input for a target, identity or outcome. Use it with a field of any size. The number and ordering of sites can change at the next observation. The matrix has fixed size per individual.

```python
import torch
from alife.core import Layout
from alife.neural.field_memory import FieldMemory, FieldSpec

layout = Layout(2, 1, torch.device("cpu"))
module = FieldMemory(FieldSpec(channels=7))
matrix = module.initial(layout)
for count in (4, 6):
    x = torch.rand(2, 1, count, 7)
    remembered, matrix, measurements = module(x, matrix)
    print(remembered.shape, measurements["field_write"].sum(-1))
```

The first read returns zeros. Each site queries the old matrix with a normalized key. A learned function of the embedding and its recalled vector produces a write priority and a target vector. A softmax distributes a total weight of at most one over the sites, with an extra option to skip writing. The update decays the old matrix, then adds all weighted corrections to the predicted targets simultaneously. An optional boolean `present` mask excludes absent readings from recall, writing and reconstruction loss. When all sites are absent, decay alone remains.

[FieldPolicy](alife/neural/sites.py) appends these features to the input of a `SiteBrain`. Specify the raw channel count in both `SiteSpec(features=7)` and `FieldSpec(channels=7)`. The private `field` entry in memory is independent of the selected site's history. The `field_write`, `field_recall` and `field_error` diagnostics report the allocation, recalled vectors and mean reconstruction error per body. Random initial weights demonstrate the interface. The [observation experiment](research/observation.md) trains the write mechanism and policy together.

## Inspect, replay and intervene

`alife.core.trace.Life(group, world, uid)` identifies a single life. Pass it to `inspect_life` with a pre-step state and its returned step. The trace pairs the old occupant's observations, signals, actions and events. A final record includes death and the IDs of any offspring. A recycled slot cannot become the old individual's next record. Optional fields include pre-decision memory, genes and motor intents. This inspection path synchronizes device tensors and is intended for selected histories.

```bash
python -m examples.experience --seed 7787 --tick 6
```

The example saves a checkpoint, continues, restores, and verifies every JSON line of the replay. It branches again with just the **perceived** result of the last action reversed at tick 6. See `prior.jsonl`, `actual.jsonl`, `replay.jsonl` and `counterfactual.jsonl` in `runs/experience/`. The two branches have the same action sampling quantiles and future offers. Different actions can subsequently cause different outcomes. A single trace is an illustration. Use paired populations to measure the average response to an intervention.

### Align events that happen at different times

Use [FirstEvents](alife/analysis/events.py) to capture one transition per world while continuing the source run. Supply a Boolean vector of length `state.worlds` on the state device. Additional measurements can be tensors or nested dictionaries with a leading world axis and stable shapes.

```python
from alife.analysis.events import FirstEvents

events = FirstEvents()
for _ in range(128):
    step = sim(state)
    record = step.records[group]
    hit = record.events["contacts"][:, 0] > 0
    events.observe(state, step.state, hit, intents=record.intents)
    state = step.state

pairs = events.finish(seed=129002)
```

This example uses a habitat with contact counts and follows slot zero. In a population with deaths, also check the original individual's ID. The observer stores the first hit only, in constant space with respect to run length. `pairs.worlds` and `pairs.ticks` identify qualifying source transitions. Check for an empty cohort before simulation. `pairs.before` and `pairs.after` start at ticks zero and one under the new seed. Use saved intents to resolve the event again. Rerunning the controller will draw different actions. When physics depends on absolute time or random draws, preserve those inputs too. The [single exchange study](research/first-exchange.md) validates exact settlement before changing one request.

## Separate what a body takes in from what it gains

In a `ResourceWorld`, every group submits demands simultaneously. The default `assimilate` hook treats the entire receipt as usable energy. To model an unusable or harmful material, return an `Assimilation` with the assimilated fraction, total cost, optional body channels and diagnostic events. The `received` event always records physical withdrawal. The energy ledger counts unassimilated stock, actual expenditure, overflow and unrecovered stores at death as losses. Birth transfers stay within the population.

The [Mosaic adapter](alife/habitats/mosaic.py) demonstrates this separation. Every tip in a radial receptor array measures the local substrate. The body can stay rooted, move to a tip or drift under momentum. The effects of the same intake depend on the contacted material. The sensor can move with current body velocity. Receptor placement can be programmed or inherited as a scalar, while the motor remains independent. The [transfer study](research/mosaic.md) uses exactly the same site policy in all these cases.

```bash
python -m alife.experiments.mosaic --seeds 401 --worlds 8 --kinds stride inertia
```

## Compare spatial histories

The [trajectory inspector](https://26medias.github.io/artificial-life/inspect.html) accepts a single paired JSON file. It displays real recorded states. It does not execute policies or infer the path between frames. The supplied pairs compare two steering controllers from the [collective motion study](research/collective.md). The format also accepts other 2D bodies, worlds and measurements.

```bash
python -m examples.record_movement --fit 3011 --view free
python -m http.server 8703 --bind 127.0.0.1 -d docs
```

Open [the local viewer](http://127.0.0.1:8703/inspect.html) and select **Open JSON** to load `runs/movement.json`. It also works by opening `docs/inspect.html` directly and selecting a JSON file. Browser catalog loading requires HTTP. The viewer reads a chosen file locally. A recording contains no checkpoint or optimizer state. The [checkpoint API](alife/core/checkpoint.py) is the right tool for an exact continuation.

For a first look at the included examples, choose [A rooted life](https://26medias.github.io/artificial-life/inspect.html?record=roaming.json) and press **Watch the moment**. One tip keeps opening after its food runs out. Each gold dot shows a unit of available food. The central ring shows energy. Switch to **Opening probability** and select 270° to compare how strongly the two copies favor tip 4. On the **Full field** map the red diamond marks the chosen tip.

The bundled recordings have a [question, playback start and caption](docs/recording-guide.js) for each comparison. For movement, the illustrations indicate the heading at each recorded center. Choose **Arrows** to see the original symbols. Radii are easier to compare in this view. Very small symbols have a minimum size so they stay visible. The [side-by-side previews](https://26medias.github.io/artificial-life/#groups) interpolate the group movement and return encounter for playback. The detailed viewer always steps between recorded samples. Imported files use the original symbols and their own text.

To adapt the instrument, use `alife.analysis.recording.observe` on a pre-decision state. Supply a population name, world index and list of scalar measurements. Optional properties are scalar tensors with [world, slot] shape. Attach the action request for this tick or a recorded internal variable. The helper reads position, radius and heading or velocity. Match two lists of frames with `comparison` and write the result with `save`. The [example](examples/record_movement.py) keeps both clips on the same timeline. Both start with the same coordinates, orientations and world seed. IDs are local to their respective worlds. Choosing one ID highlights that row in either recording when present.

The versioned format is `alife.xy.v1`. Its top-level fields are a name, a note, a two-element extent, a periodic flag, metric and property names and two panels. Each panel contains a title and frames. Each frame is an array of the tick, scalar metrics, bodies and markers. A body row holds UID, x, y, radius, heading in radians and the optional properties in order. A marker holds x, y, radius and heading. Coordinates increase rightward and downward. Historical tracks use the shortest wrapped displacement in periodic worlds. Capture frequently enough to avoid ambiguity after half-box crossings. Floating values round to five decimal places.

By default the viewer starts paused three quarters of the way through a recording. A recording can specify an existing frame with `startTick` and a body ID with `focusBody`. The [pursuit example](examples/record_pursuit.py) uses both options to compare two individuals when energy transfer becomes possible again. Drag to the beginning to compare initial conditions. Playback advances at twelve recorded frames per second at normal speed. `python tools/check_inspector.py` runs browser checks against a locally served catalog when Playwright and Chrome are installed.

To share a specific moment, add `tick` to a catalog link. [Tick 14 after a first contact](https://26medias.github.io/artificial-life/inspect.html?record=encounter-contact-503.json&tick=14) shows the same surface approaching again. The tick must match a recorded time. An unknown tick falls back to the recording's starting frame. Switching records clears the time.

### Browse studies locally

Run `python -m http.server 8703 --bind 127.0.0.1 -d docs` from the repository root and open [the study index](http://127.0.0.1:8703/). The previews and the full inspector use the same recorded frames and drawing code. Search terms and the topic can be shared through the URL. Each numbered entry also supports a direct link, such as [the moving crowd](https://26medias.github.io/artificial-life/#study-39).

The [index builder](tools/research_index.py) takes the questions, summaries and source links from the [research log](research/README.md). To publish another result, assign it a topic, optionally link a recording and run `python -m tools.research_index`. Use `--check` to check the generated page without changing it. With the server running, `python tools/check_research.py` tests the controls and the handoff to the inspector at desktop and mobile sizes.

The [browser glossary](https://26medias.github.io/artificial-life/glossary.html) reads from [GLOSSARY.md](GLOSSARY.md). After editing its tables, run `python -m tools.glossary` and `python -m unittest tests.test_research`. To rebuild the README diagrams, install the [figure dependencies](requirements-figures.txt), Playwright and Google Chrome, then run `python -m tools.render_guide`. Add `--movie --flock --forest --warning` to regenerate the four animations with FFmpeg.

### Inspect the surroundings and the receptor readings

Open [the motor comparison](https://26medias.github.io/artificial-life/inspect.html?record=motor-reversal.json). Jump to **Motor turns**, then choose **Receptors**. The two arrays still agree. Advance one tick to see the first new consequences. These are recorded local measurements. The full-field view is available to an observer. The controller never has access to that map.

Run `python -m examples.record_motor` and open a file from `runs/recordings/`. To add this information to a different recording, pass `layer=scalar_field(name, plane, limits=(low, high), samples=values, span=radius)` to `observe`. Supply one [x, y] field and one row per visible body in the same slot order, with the center reading first. Tips begin at +x and proceed toward +y at equal angles. Omit both `samples` and `span` for just a map.

A field adds top-level `field` metadata with `name`, `cells` as [width, height], `range` and optional `span` and `tips`. A panel's `layers` list aligns with its frames. Each entry contains a base64 string followed by the array of receptor rows. The display plane stores one byte per cell in rows along x, clipped to the declared range and rounded to the nearest of 256 levels. Values at receptors are saved separately to five decimal places. Reconstruction from the displayed map has quantization error. Record the actual physical readings before any neural processing.

### Compare several senses at the same moment

[Hide one outcome in a shared world](https://26medias.github.io/artificial-life/inspect.html?record=exchange-sensing.json) or run `python -m examples.record_exchange`. The **View** menu includes locally measured scent, surface presence, proximity, both components of relative motion and touch. Choose a body to see its readings. Each display scale is shared between both panels.

To include any set of directional channels, pass `rings=(receptor_ring("Pressure", readings, limits=(0, 1)),)` to `observe`. Supply [visible body, direction] readings from +x toward +y at equal angles. For an additional reading at the center, put it first and set `center=True`. The range affects colors only. Up to 16 uniquely named channels can coexist, with or without a global field. The [recording example](examples/record_exchange.py) saves observations before any learned processing and calculates control probes from copies of the private weights afterward.

The top-level `rings` list describes each channel's `name`, `range`, number of directional `tips` and Boolean `center`. Each panel's `rings` has axes [frame, channel, visible body, reading]. Optional `metricBody` identifies a fixed individual whose measurements remain on the timeline when the viewer inspects another body.

### Compare private memory mechanisms

A site controller can retain separate events or update a bounded dictionary of normalized sensory keys. Widths, similarity, discount and write threshold are part of its specification. Keys, experienced effects, occupancy and private fast weights belong to each life. Saving a trained policy and starting it again gives a fresh state. To preserve a specific life, save the engine checkpoint instead.

```python
from alife.experiments.adaptation import restore
from alife.experiments.retention import STORES, transplant
from alife.habitats.sampling import Trial, assay

original, _ = restore("results/adaptation/policies/hybrid-401.json.gz")
updated = transplant(original, STORES["merge16"])
engine = assay(updated, Trial(materials=24))
state = engine.start(worlds=8, seed=207071)
```

The [retention study](research/retention.md) shows why the number of entries and their replacement rules should be varied independently. A fresh transplant copies learned parameters and changes only the configured store.

### Replaying conditioned movement

[An individual after first contact](https://26medias.github.io/artificial-life/inspect.html?record=encounter-contact-503.json) · [Response to a new cue](https://26medias.github.io/artificial-life/inspect.html?record=encounter-novel-503.json) · [Block episodic retrieval](https://26medias.github.io/artificial-life/inspect.html?record=encounter-blocked-503.json)

Use the event buttons to move between contact and a new approach. At tick 14 both subjects see the same scene. The instrument panel shows the next motor request beside the body's previous velocity. Choose **Approach** under the shared timeline to plot the expected command toward the current surface. The first free command uses the same bearing as the paired statistical probe. Later frames recalculate that bearing as the subject and surface move.

These are fixed-seed CPU recordings, separate from the analysis worlds. To make another from the [physical encounter experiment](research/approach-design.md), run the following.

```bash
python -m examples.record_contact --fit 503 --scene contact
python -m alife.experiments.evaluate_navigation --root results/navigation/policies --seeds 503 --methods hybrid --primary --worlds 64
python -m tools.audit_navigation runs/navigation-eval
```

The inspector accepts optional record-specific reading instructions in `guide`, event links as `landmarks` containing pairs of tick and label, and `restProperty`, a zero-based index into `properties` whose value is zero when a stationary body should be drawn as a circle. All three fields are optional. A catalog can group recordings by study. Only filenames already in the catalog are eligible for direct links.

### Move a trained controller into an unfamiliar field

The [relative importance of hunger and injury](research/risk.md) can depend on how food approaches a body. The training habitat regularly launches new surfaces. The [scattered field](research/scatter.md) contains a finite supply, with no aiming or replacement. Both accept the same trained network.

```python
from pathlib import Path
import torch
from alife.analysis.scatter import conditions
from alife.experiments import risk as trained
from alife.habitats import risk, scatter

brain = trained.read(Path("results/risk/policies"), "buffered", 197011)
scene = conditions(trained.SCENE)["inertial"]
sim = risk.build(scene, trained.LAW, brain, schedule=scatter.plan)
state = sim.start(32, seed=555)
with torch.inference_mode():
    for _ in range(scene.steps):
        step = sim(state)
        state = step.state
print(state.groups[sim.habitat.group].alive.sum().item())
```

Select `"drift"` for a motor that can change velocity in one step or `"still"` to keep every surface fixed. To use the original habitat, pass `trained.SCENE` and omit `schedule`. This small run uses the ordinary engine and a fresh population seed. The comparison study uses matched CPU scene draws across conditions.

The controller receives `spectrum`, `last_touch`, `feedback` and `internal`. The image covers 64 bearings in six bands. The contact signals give food and damage from the last movement in units of one meal and one injury. Internal readings give the fractions of energy and integrity left. An unseen disc has no entry in the image. `step.records[sim.habitat.group]` contains observations, the action, learned signals and physical events for inspection. Use the [paired replay](https://26medias.github.io/artificial-life/inspect.html?record=risk.json&tick=11) to see how the regulator changes the action after an experimental shift in both reserves.

### Separate vision from competition

The [finite shared field](alife/habitats/visible_rivals.py) accepts the same learned controller. Eight bodies use their own reserves and contact histories. Try changing `appearance` from `"visible"` to `"transparent"` to let bodies see through one another. Switching to `"dark"` preserves occlusion but removes the reflected signal. The controller still receives a six-band image and its own three bodily measurements.

```python
from pathlib import Path
import torch
from alife.experiments import risk
from alife.habitats import visible_rivals

brain = risk.read(Path("results/risk/policies"), "buffered", 197011)
sim = visible_rivals.build(brain, supply="shared", appearance="visible")
state = sim.start(4, seed=211000)
with torch.inference_mode():
    for _ in range(16):
        state = sim(state).state
print(state.groups["residents"].size.tolist())
```

With `supply="private"` each body can consume each surface once. Each copy disappears only for the body that took it. An optical sensor can implement this with `Panorama.availability(state, group, objects)`. Return a boolean `[world, observer, surface]` array. The ray caster filters out unavailable objects before testing for the nearest intersection. Inactive surfaces and the observer's own surface stay excluded. The [control study](research/visible-rivals.md) crosses this intervention with the three appearances. The [isolation test](tests/test_visible_rivals.py) replays the same individuals on their own.

## Competing populations and private movement

The [shared habitat](alife/habitats/commons.py) uses the same controller and physical measurements as the [one-body encounter assay](research/approach-design.md). Moving materials and other bodies can all occlude a ray. The body translates a motor index into a velocity. A disc resolves at the first intersection of two paths, with random resolution of ties. Several contacts in one step provide separate counts of gains and injuries and one mean tactile reading.

```python
from pathlib import Path
import torch
from alife.experiments.capacity import MemoryGenome
from alife.experiments.navigation import read
from alife.habitats.commons import Commons, build

brain, report = read(Path("results/navigation/policies/hybrid-503.json.gz"))
engine = build(Commons(), brain, MemoryGenome(), capacity=18, founders=9)
state = engine.start(worlds=4, seed=620153)
with torch.inference_mode():
    for _ in range(40):
        transition = engine(state)
        state = transition.state
population = state.groups["residents"]
print(population.size)
print(population.genes["memory_capacity"][population.alive])
print(population.memory["occupied"].sum(-1)[population.alive])
```

A modular [Navigator](alife/neural/navigation.py) receives relative motion, spectral measurements, presence and proximity for every ray. Velocity, fatigue, the previous tactile measurement and sensed effects complete the observation. A spectral projection shared by contact and vision addresses a bounded store. The private plastic layer, regulator and recurrent state give other routes from a past outcome to future motor choices. A shared decoder emits coefficients for angular harmonics across all propulsion directions. Neither steering signs nor attention targets are supplied.

The optional scalar integer gene `memory_capacity` limits a store to its newest entries. Zero disables storage. An absent gene gives the full store. The [memory genome](alife/experiments/capacity.py) constrains expression to zero through eight. Its neutral marker and lineage affect neither movement nor maintenance. The habitat charges a cost per expressed entry. See the [selection protocol](research/capacity-design.md) for conditions, demography and conservation checks.

```bash
python -m examples.community --steps 400 --out runs/community.json
```

Load the file into the [inspector](https://26medias.github.io/artificial-life/inspect.html). Select a body or choose an ID. Family controls jump to its first and last recorded appearances and to the parent or a specific child in that panel. A recording can start after birth or end before death. To enable this feature include a `parentProperty` index in the paired file. It selects an integer property containing the parent's UID or −1 for a founder. Within each panel IDs must be stable across frames and never reused. After reproduction the same number on opposite sides may denote different lives. Changing measurements or looking at another individual affects only playback.

## Whole-generation replacement

Some populations have overlapping ages and use the engine's stepwise mortality and birth settlement. For a cohort that produces a new generation all at once, [parent sampling](alife/core/generations.py) accepts one nonnegative reproductive weight per individual in each world. The caller chooses how resources affect that weight. The function returns the offspring genes and a parent slot for every newborn. Supply genes separately from the body and private state. The caller initializes each new individual's other systems afresh.

```python
import torch
from alife.core import Genome, Layout, RandomStream, Trait
from alife.core.generations import offspring

layout = Layout(2, 8, torch.device("cpu"))
genome = Genome(radius=Trait(.08, spread=.02, mutation=.005, low=.04, high=.2))
parents = genome.founders(layout, RandomStream(7, "cpu"))
energy = RandomStream(8, "cpu").uniform(*layout.shape)
children, sources = offspring(
    parents, genome, energy, rng=RandomStream(9, "cpu"), shared_parent=.1
)
print(children["radius"], sources)
```

With `shared_parent=.1`, one in ten adjacent offspring pairs on average receives a second child of the first parent. Otherwise sampling is independent with replacement. Mutations remain independent after a shared draw. A zero total weight is undefined and requires a decision about extinction in the habitat. The faster binary implementation integrates over parent identities. It is valid only with one inherited binary trait, no mutation and no other family effect. The [signal maintenance experiment](research/signal-maintenance-design.md) uses it under exactly those restrictions.

For fixed-size broods, `litters(genes, genome, weights, rng=rng, size=14, disperse=True)` draws one parent per brood and mutates the offspring individually. With a matched random stream, dispersal changes only the assignment of newborns to slots. Its three outputs are the genes, parent slots, and a map back to birth order. The [pursuit design](research/dispersal-design.md) tests the survival consequences of this placement.

### Start a new life from archived genes

Pass `FounderGenome(genome, genes)` in place of the original genome to an `Organism`. Each inherited tensor has leading world and slot axes. Supply one world to place the same cohort in multiple experimental worlds, or match the whole layout. The wrapper copies the values, then delegates future inheritance to the original genome. Body development and controller initialization run as for any newborn. The [inherited recurrent cell](alife/neural/heredity.py) accepts arbitrary input and output widths, with its own synapses and activity per slot.

```bash
python -m examples.inheritance
python -m examples.inheritance --condition isolation --population 8 --pair 26 --out runs/isolated
```

[The example](examples/inheritance.py) loads two archived individuals, starts them in 32 environments and reruns them on the full diffusion grid. Compare `shared-0.jsonl` with `shared-16.jsonl` for a reversal of consequences. Compare `shared-0.jsonl` with `private-0.jsonl` for a switch in what reaches the receptors. Each file gives both individuals' observations, actions, neural activity and realized events at each tick. The first pair demonstrates one outcome. The [population design](research/origin-design.md) specifies how to evaluate all of them.

## Temporary interventions on a controller

[Intercept](alife/analysis/interventions.py) is a scoped PyTorch forward hook for modules that produce a dictionary of tensors. A callback can observe the outputs or supply replacements for selected keys. The first argument counts invocations. In the [regulation experiment](research/regulation.md) the module runs once on each tick. A new context starts at zero by default. Use `start=state.tick` if resuming a life.

```python
from alife.analysis.interventions import intercept

def suppress(tick, output):
    if 6 <= tick < 14:
        return {name: output[name] * 0 for name in ("pool", "drive")}

# Given a modular Navigator and a simulation that uses it
state = engine.start(worlds=4, seed=620153)
with intercept(brain.regulator, suppress, start=state.tick), torch.inference_mode():
    for _ in range(14):
        state = engine(state).state
```

Replacements must preserve type, shape and device. Leave the original tensors untouched. A hook can affect subsequent private states through the dynamics. The context removes the hook on exit, including after exceptions. Run these interventions in eager mode with exclusive use of the module. Captured graphs do not replay Python callbacks.

## Change what counts as familiar

An [Appraisal controller](alife/neural/appraisal.py) can use the same embedding to recognize a mark and to choose an action. Pass an optional pointwise `address_encoder` to give the memory a separate representation. It receives the same local site readings and returns a tensor with the same leading axes and latent width as the perceptual encoder. Matching uses the normalized vector. The controller stores the selected address until feedback arrives. Closing all ports leaves no pending key. The main sensory representation still goes to the action network and regulator.

```python
from torch import nn
from alife.neural.appraisal import Appraisal, AppraisalSpec
from alife.experiments.foraging import Life, build, observe

spec = AppraisalSpec()
addresses = nn.Sequential(nn.Linear(spec.channels, spec.latent), nn.Tanh())
brain = Appraisal(spec, mode="grounded", address_encoder=addresses)
life = Life(worlds=16, steps=48)
engine = build(brain, "walker", "usual", life)
history = observe(engine, life)
print(history["visited"], history["alive"])
```

These weights are random. To evaluate a trained controller, load its parameters with `alife.experiments.appraisal.read` and use the unmodified model, or [transplant](alife/experiments/addressing.py) an encoder from a matched model. The original compact `appraisal-1` weight format assumes one shared embedding. The transplant experiment stores the identities of both controllers so it can rebuild the changed network. The extra activation `previous_key` is private to an individual. Changing the address changes later recall and can affect the entire life.

The [body transfer experiment](research/foraging-design.md) uses four interchangeable pairs of receptors and actuators for this brain. A rooted reach samples without moving. A planar walker or a volumetric mover lands on the addressed tip. A graph body follows an outgoing edge. Command zero declines intake and costs maintenance in every body. `Grid.cell_index(points)` gives the same flat indices used in nearest-cell sampling and deposition. The experiment uses those indices for route measurement and motor interventions. None enter the observations.

## Put independently controlled bodies in physical contact

The [open field](alife/habitats/basin.py) uses a continuous periodic plane. Each group needs a `Membrane` body or an adapter with matching fields and intents. Its [surroundings receptor](alife/habitats/basin.py) casts rays against **every** body with positive radius, before attention. It measures the nearest physical surface on each ray. Further readings cover a central point and a ring of probes into the local resource and chemical fields. Contact, fatigue, stored energy and the pump's recovery time are private to the body. No target table, affiliation, planned movement or assigned consequence reaches the controller.

| Action | Effect if the body supports it |
|---|---|
| `thrust` | Planar vector limited to unit magnitude, scaled by speed and fatigue. Inertia acts on the resulting velocity. |
| `motor` | Alternative to the vector, with zero for rest and eight discrete directions in the same frame as the optical ring. |
| `open` | Fraction of the local uptake capacity requested from the destination cell. |
| `pump` | A positive fraction requests energy from bodies in contact. A negative fraction offers energy to them. The two limits are separate. |
| `emit` | One fraction per chemical, added to any continuous release produced by the body. |

Omitted commands default to zero. The choice of available actuators and the energetic cost of using them are part of the experiment. A body can also have an inherited `material` array or passive `trace`. The field has no predator or prey membership test.

[Contact settlement](alife/spatial/exchange.py) uses the swept paths over a whole tick. The boundaries are permeable, so a fast pass can create contact and the bodies can separate within the same step. Adjacent contact across several steps can create repeated transfers. Each request or offer is split evenly over all contacted bodies. Each payer funds competing transfers in proportion to their size from its opening energy after costs. Income and food obtained in the same step cannot be spent on those transfers. If the opening reserve fell short of the cost, the body spends incoming food and energy on that shortfall before the survival test. Even a body that obtains some food can starve. The recipient retains the configured fraction. The rest dissipates. A pump enters recovery only when it actually moves energy. A forced withdrawal counts as injury to the payer. An offer only changes its energy. Simultaneous contacts mix their material and relative velocity readings in proportion to the crossing energy.

For each world, the initial body energy plus replenished stock equals the new total plus the sum of `events["lost"]` across all individuals. Loss includes actual expenditure, transfer inefficiency, overflow and residual energy discarded on death. Accepted newborns receive a transfer from their parent. The tracer field separately conserves its mass up to explicit injection and decay. See the [multibody](tests/test_basin.py) and [settlement](tests/test_exchange.py) tests, including turnover, occlusion, swept contact and independent random worlds.

### Attribute a transfer to a particular body

For measurements, construct `OpenField(cfg, founders, record_pairs=True)`. The extra events report contact, outgoing energy and incoming energy for each pair. Both amounts are measured before transfer losses. The records describe the bodies present at the **start** of the step, including any that died. Slots can have new occupants on the next step. Use the old state's `uid` to follow an individual.

```python
partners = sim.habitat.partner_slices(state)
step = sim(state)
events = step.records[group].events
to_others = events["paid_by_slot"][..., partners[other_group]]
torch.testing.assert_close(events["paid_by_slot"].sum(-1), events["paid"])
```

The last axis of `contacts_by_slot`, `paid_by_slot` and `received_by_slot` covers all slots in sorted group order. Vacant slots and self-contact contribute zero. Pair records take space proportional to the square of the slot count. They stay outside the receptors, actions and inherited traits.

### Replay simultaneous field updates

When several bodies deposit into the same cell, floating point addition order can affect low bits. To reproduce a fixed sequence of deposits on CUDA, construct `Grid(box, shape, ordered_deposits=True)`. This processes sources in input order and avoids concurrent additions to one cell. In a periodic field with at least two cells per axis, corners of each source can be processed together. The extra operations scale with the number of sources. Use this option on the grid that **updates** the field. Sampling from the field is unchanged.

The [private interaction experiment](alife/experiments/exchange_learning.py) uses this option. Order matters if intentionally permuting source slots. Independent CPU and CUDA trajectories can still differ because of other numerical operations and random streams.

## Learn a policy inside one life

[PrivateActorCritic](alife/neural/reinforcement.py) holds learning rates in a module. All learned quantities are explicit tensors in a controller's memory. At a decision provide one feature vector for each possible action, one feature vector for the critic, the consequence measured since the preceding decision and one uniform draw per body. The first consequence is ignored. The new private tensors can be checkpointed, transplanted or erased using the same state operations as other controller memory.

[RingActions](alife/neural/ring.py) is one adapter from local receptor arrays to candidate action features. The intake learner uses it with a private motor offset sampled at birth. The following example changes the actuator after 320 decisions while keeping each body's state and environment intact.

```python
import torch
from alife.experiments.motor_learning import GROUP, build, transplant
from alife.neural.reinforcement import TraceRates

sim = build(rates=TraceRates(retention=0.99))
with torch.inference_mode():
    state = sim.start(32, seed=41)
    for _ in range(320):
        state = sim(state).state
    original = state.groups[GROUP]
    turned = transplant(state, mount=(original.body["mount"] + 4) % 8)
    for label, branch in (("stable", state), ("turned", turned)):
        for _ in range(320):
            branch = sim(branch).state
        body = branch.groups[GROUP].body
        print(label, (body["energy"] - original.body["energy"]).mean().item())
```

The controller can pass `prior` for shared action logits and `gain` or `retention` for a scalar per body. The latter two affect the current update. In the [population example](alife/experiments/learning_ecology.py) retention comes from an inherited gene. The runtime initializes each newborn's actor, critic and traces independently of its parent.

[Population tracking](alife/analysis/cohorts.py) records births, deaths and generation totals alongside scalar genes. `follow` archives the last living cohort in every world. `verify` checks histories for a closed population starting at full capacity, including extinction dates and the integrated contributions of births, deaths and transmission. `sample` draws from occupied slots at supplied quantiles. The [competition assay](alife/experiments/evaluate_learning_ecology.py) uses this to seed new bodies and reverses the allocation of genomes to starting slots.

### Learn from a copy of the last commands

An efference copy is an internal record of a command sent to a motor. [MotorHistory](alife/neural/motor_history.py) uses the last few commands as features of each available action. The same scalar weight applies to every action at a given lag. A positive first weight favors repeating the last action. A negative weight suppresses it. All weights start at zero. The next bodily measurement determines the update. This lets a body learn an individual preference even when different actions produce identical sensory images.

```python
import torch
from alife.core import Layout
from alife.neural.motor_history import MotorHistory

layout = Layout(1, 1, torch.device("cpu"))
layer = MotorHistory()
state = layer.initial(layout)
prior = layout.zeros(3)
for level, command in [(8, 2), (8, 2), (7, 1)]:
    bias, features, pending = layer.adapt(state, layout.full(level), 3)
    probability = (prior + bias).softmax(-1)
    print(probability[0, 0].tolist())
    chosen = layout.full(command, dtype=torch.long)
    state = layer.remember(state, pending, features, probability, chosen)
```

The example supplies a short sequence by hand. The first two choices have equal probabilities across the three actions. The third motor has lower probability after a decrease following its repetition. In a live policy, sample from the adjusted probabilities and pass the actual command to `remember`. Keep the action indices stable over time. Give each newborn a new state. The [Practice adapter](alife/neural/motor_history.py) does this with the learned intake policy, including the option to wait. Its [experiment design](research/motor-history-design.md) specifies the private measurement and the controls for timing.

### Inherit the measurement used for reinforcement

Changing an internal level and exporting part of a reserve are different signals. `InheritedMeasure` applies a signed scalar gene to each internal level. Its optional offset gene weights the current outward flow. The motor learner stores the weighted level for comparison at the next decision. The offset enters only the current update. This distinction prevents a fictitious loss one decision after a payment.

```python
import torch
from alife.neural.motor_history import InheritedMeasure

read = InheritedMeasure(("fuel", "integrity"), "export")
genes = {
    "fuel": torch.ones(1, 2),
    "integrity": torch.ones(1, 2),
    "export": torch.tensor([[0., 1.]]),
}
levels = torch.tensor([[[6., 5.], [6., 5.]]])
paid = torch.full_like(levels, 5.)
current, offset = read(levels, paid, genes)
previous = torch.tensor([[19., 19.]])
print((current - previous + offset).tolist())  # [[-8.0, 2.0]]
```

Both bodies now have eleven units total. For the second body, including the ten exported units changes which sign of feedback the preceding command receives before subtracting its baseline. In a simulation use `Practice(model, (12., 12.), measure=read, outflow_key="outflow")` for two fractional sensors with capacities of twelve. The adapter converts fractions to units and removes the outflow channel before invoking the shared model. Omitting the offset gene suppresses this input to the learner as well. The [two-reserve habitat](alife/habitats/brood.py) supplies it with `sense_outflow=True`. The [selection protocol](research/valuation-design.md) starts every coefficient at zero and changes them at birth.

### Change the value of an outcome during a life

What if the same loss of energy matters more after an internal signal rises? [RegulatedChange](alife/neural/valuation.py) lets each organism inherit a matrix connecting its own signals to feedback weights. This example uses one internal measurement and one signal. The first decision finds six units. A rise of one in the signal reverses the value of losing two units.

```python
import torch
from alife.core import Layout
from alife.neural.valuation import RegulatedChange

layout = Layout(1, 2, torch.device("cpu"))
read = RegulatedChange(("energy",), (("slope",),), context="level")
genes = {"energy": layout.full(1), "slope": layout.full(-2)}
start = {**read.initial(layout), "level": layout.zeros(1)}
first = read(layout.full(6, 1), None, genes, start)
decision = {**first.memory, "level": torch.tensor([[[0.], [1.]]])}
result = read(layout.full(4, 1), None, genes, decision)
print(result.signals["fixed_change"].tolist())  # [[-2.0, -2.0]]
print(result.signals["change"].tolist())        # [[-2.0, 2.0]]
```

The example assigns the slopes. [An evolution experiment](research/revaluation-design.md) starts them at zero. Use `Practice(..., transition=read)` with one row per internal level, one more row for optional outflow, and one column per component of the named vector in the controller's memory. That vector must store the signal when the body chose its last action. Keep a separate copy of earlier readings for each body. The module weights both ends of a transition with the same coefficients, so moving the signal while holding the reserves constant contributes zero. The initial decision has no previous action to reinforce.

Pass `regrowth=RenewalCycle(0.30, 0.50, 16)` from [the resource habitat](alife/habitats/roaming.py) to a meadow or nursery to change food renewal every 16 steps. Each world starts at a random phase. The phase lives in the physical state and survives snapshots. Only the effects on the ground reach the tips.

### Compare different individuals with copies of themselves

Use `mixed, copies = cyclic_groups(traits)` from [alife.analysis.cohorts](alife/analysis/cohorts.py) with a tensor of shape `[world, donor, ...]`. Each output has axes `[world, trial, slot, ...]`. In one trial of `mixed`, each slot uses a different donor. In one trial of `copies`, every slot uses the same donor. Over all trials each donor appears in each slot exactly once in both designs. Use `flatten(0, 1)` to make a batch of worlds with matched starts. Keep private memories separate. [Comparing relatives](research/relatives-design.md) uses this arrangement to test collective movement with the same set of inherited steering weights.

## Let neural signals regulate private learning

A [retention gate](alife/neural/consolidation.py) takes a local sensory vector and its own private state. At each step an encoder compresses the measurements. Three consecutive embeddings and the previous concentrations drive secretion. A bounded readout of the resulting concentrations supplies `retention` to the learner. The gate has no action outputs. Changing `width` and the vector construction adapts it to another sensory array. Learned weights apply to the original input ordering and scale.

In the previous example, replace `sim = build(...)` with the following lines before starting the world. Keep the loop and the branch at tick 320.

```python
from pathlib import Path
from alife.experiments import consolidation

policy = Path("results/consolidation/policies/leaky-119023.json.gz")
brain, source = consolidation.read(policy)
sim = build()
sim.groups[GROUP].controller = brain
```

For any decision `step = sim(state)`, read `step.records[GROUP].signals`. The keys `embedding`, `drive`, `pool`, `proposed` and `retention` describe the sensory representation, secretion, concentration, intended retention and actual retention. A replay intervention can replace the last quantity for some or all bodies. All gates still process the consequences of the real movement.

Run `python -m examples.record_motor --regulated` to generate a pair, or [inspect the archived recording](https://26medias.github.io/artificial-life/inspect.html?record=motor-regulated.json). Select **Motor turns** to see the same internal state in the two bodies. **12 steps later** shows a large disagreement in how much of their learned weights they keep. Follow **Actor norm** to see the size of the movement weights. A drop can also occur without any physical change to the motor.

## Learn more than one action at a time

Use [FactoredActorCritic](alife/neural/reinforcement.py) for simultaneous categorical choices. Declare a name and feature width for each actuator. Supply one array of action features and one independent uniform draw per actuator. Optional prior logits can be provided for a subset of the names. The distributions are independent given the sensory features and current private weights. Every action contributes to a common prediction error. A single critic, norm bound and retention signal apply to the whole private policy.

```python
import torch
from alife.experiments.exchange_learning import build, GROUP, probe

sim = build("intact", slots=6)
with torch.inference_mode():
    state = sim.start(8, seed=125)
    for _ in range(128):
        step = sim(state)
        state = step.state
    record = step.records[GROUP]
    print(record.signals["motor_probability"][0, 0])
    print(record.signals["pump_probability"][0, 0])
    actor = state.groups[GROUP].memory["actor"]
    parts = sim.groups[GROUP].controller.policy.parts(actor)
    print({k: v.shape for k, v in parts.items()})
    print(probe("intact", actor)[0, 0])
```

In this [experiment](research/exchange.md), pump probabilities are in the order idle, take, give. The body converts the last two requests to positive and negative flow. Each row of the probe gives the probability of taking, the probability of giving and the expected movement toward the other body at one distance. The probe copies an individual's learned weights into a standardized scene. There is no subsequent learning or change to the original world.

The factorization avoids enumerating all combinations. It assumes that seeing a sampled choice from one head is unnecessary for choosing the other. If the permitted combinations themselves matter, treat legal joint commands as a single categorical action or supply an adapter for conditional choices.

## Regulate which private weights change

[SynapticGain](alife/neural/plasticity.py) accepts an array of local measurements with shape [world, slot, site, channel] and a context vector per body. All sites pass through the same point encoder. Attention pools them before the controller processes several recent frames and the current internal concentrations. The decoder is an optional training aid. The output width is the number of actor blocks you want to regulate. There is no assumption about the shape of a site or the meaning of an action.

Call `gate(local, context, state)` to get the proposed gains, new private state and signals. Pass the proposals directly to the learner or use `gate.sample(proposed, draws)` to enable whole updates at random. In budgeted mode the proposals share a fixed total and a single uniform draw selects one block. Otherwise each actuator has an independent gain and requires a separate draw. `policy.expand_gains(gains)` repeats these scalars across the corresponding coefficients of a `FactoredActorCritic`. Pass that tensor as `actor_gain`. The two eligibility traces still advance. Only the amount of reinforcement reaching each actor block changes. The actor's overall norm bound can rescale all blocks.

The [credit experiment](research/credit-design.md) wires this into a six-body field. Every newborn gets its own actuator connections. An active pump command can mean either take or offer. The shared regulator was fitted across many lives. Movement and pump logits start at zero for each new body.

```python
from pathlib import Path
import torch
from alife.experiments.credit import GROUP, experiment
from alife.experiments.train_credit import read

brain, report = read(Path("results/credit/policies/leaky-131101.json.gz"))
sim = experiment(brain)
with torch.inference_mode():
    state = sim.start(8, seed=117)
    initial = brain.gate.initial(sim.layouts(state.worlds)[GROUP])
    frames = []
    for _ in range(40):
        step = sim(state)
        signals = step.records[GROUP].signals
        frames.append(signals["embedding"])
        state = step.state
    print(signals["attention"][0, 0])
    print(signals["proposed"][0, 0], signals["gain"][0, 0])
```

### Follow a single change through a recurrent module

[Input replay](alife/analysis/impulses.py) tests the persistence of a particular reading. A module must be functional, return its next named state and support an additional leading batch dimension. In this example each origin gets its own separate intervention. Only that frame comes from another world. All later frames follow the recorded sequence.

```python
from alife.analysis.impulses import record, replace_once

with torch.inference_mode():
    system = brain.gate.regulator
    tape = record(system, initial, torch.stack(frames))
    other = tape.frames.roll(-1, 1)
    for response in replace_once(system, tape, other, start=1, horizon=8):
        a = brain.gate.propose(response.reference["pool"])
        b = brain.gate.propose(response.changed["pool"])
        print(response.lag, (a - b).abs().mean().item())
```

Each output has a leading axis of intervention times, followed by the original world and slot axes. Lag zero measures the update that received the replacement. To restore a particular pathway, add `restore={3: ("pool",)}` to `replace_once`. This restores the reference concentrations just before processing the fourth frame. For a module with slower secretion, its stored drive may also carry information. The [follow-up protocol](research/credit-memory-design.md) separates the isolated signal test from experiments where changes in actions can alter future encounters.

## Replace a programmed hazard with an organism

[Predation](alife/habitats/predation.py) puts two populations in the same optical scene. Each has a separate genome, eye, steering policy, propulsion speed and maximum turn. The [builder](alife/experiments/hunt.py) accepts one matrix of steering parameters per population. Each row can control a block of repeated worlds. The weights in this example are random.

```python
from alife.core import RandomStream
from alife.experiments.hunt import build, habitat

rng = RandomStream(17, "cpu")
small, large = 0.55 * rng.normal(2, 1, 40)
engine = build(habitat("short"), small, large)
state = engine.start(32, seed=801)
step = engine(state)
for group, record in step.records.items():
    print(group, record.observations["present"].shape,
          record.actions["turn"][0], record.events.keys())
```

The eye casts rays through both populations, excluding only the body that owns it. The image has 24 bearings per body. The two observation shapes for `present` are `[32, 14, 24]` and `[32, 1, 24]`. The larger body has no shortcut to a target. The habitat resolves contact after both bodies move. Only that resolution uses their actual positions to decide which body is caught.

To study the influence of one kind of surface, call `build(..., eye="occluded")`. The smaller bodies receive blank readings on rays that hit a peer. The peer still blocks the view behind it. The other population keeps all its readings. [Tests](tests/test_hunt.py) check these boundaries and compare the accelerated search with ordinary simulation.

### Inspect the rays that affected a turn

[Short reach](https://26medias.github.io/artificial-life/inspect.html?record=optics-short.json) · [Long reach](https://26medias.github.io/artificial-life/inspect.html?record=optics-long.json) · [Generate the recordings](examples/record_hunt.py)

At tick zero of the short-range recording, choose **Traveler #0**. Five rays returned a signal on the left. After masking, all 24 rays read blank on the right. Bearing 30° contributed +.14417 to the left turn calculation. Sum the contributions at all bearings, then apply `tanh`. The resulting request is +.12965 on the left and zero on the right. A positive angle moves clockwise in screen coordinates. The motor multiplies the request by the turn limit before the habitat adds noise.

Select **Pursuer #0** at tick 50. It receives two measurements in each world. Bearing 345° contributes −1.20471 on the left. Select a bearing to see the value beyond the color scale. Uncheck **Show rays in world** to inspect a ring with the body's forward direction pointing right. Dotted rays indicate blank readings, including returns suppressed by the experiment. A blank reading cannot show whether the physical path is clear.

To build a recording for several populations, pass their names in a fixed order to `observe_populations`. Use matching display names in `comparison(..., populations=...)`. The file identifier is the local UID times the number of populations plus the population index. The inspector recovers the population name and local UID for each body. When recording parent relationships, pass the same property index to `observe_populations` as `parent_property` and declare it as `parentProperty` in the recording.

For full-circle optical readings, use `optics={"proximity": 1, "present": 2, "reach": 2}` in `comparison` if rings 1 and 2 contain normalized proximity and presence and body property 2 gives the optical reach. All rings use the same bearings with zero straight ahead and no central value. The inspector reconstructs the segment length from the recorded reach times one minus proximity. It does not recast a ray against the rendered scene. All values in a recording are rounded to five decimal places.

```bash
python -m examples.record_hunt --out runs/optics
```

Open either file beginning with `optics-` in the inspector. The example uses the first training fit. For clarity the illustrated trial starts with all bodies separated, using the first CPU seed from 148117 with no overlapping travelers and the pursuer more than .8 units from all of them. The statistical evaluation uses different, unrestricted starts.

### Compare a map with what one body senses

[Watch one controller on two surfaces](https://26medias.github.io/artificial-life/inspect.html?record=grazing-transfer.json) · [Record the measurements](examples/record_grazing.py) · [Surface dynamics](research/grazing-design.md)

The map gives the observer a view of remaining stock. A body gets 24 local samples of stock and access at a radius of .24. Try **Body #0** at tick 96. Choose **Remaining stock samples** and bearing **0°**. Straight ahead, the body on covered ground senses .99743 units of material. Switch to **Access** and keep that bearing. The access reading there is just .00619 on a scale from zero to one. On bare ground the access reading is always one. Neither body can see the full map.

The [field sensor](alife/spatial/sensors.py) samples along a ring oriented by the body. To export its actual readings alongside the display grid, use `scalar_field("Stock", plane, limits=(0, 1), samples=readings, span=.24, center=False, relative=True)`. Give the function a 2D plane and one row of readings per visible body. Use the same flags with `receptor_ring` for other directional channels. Zero degrees points forward in the ring and the orientation on the map follows the body. Older field recordings default to world axes with a center reading. Each pixel represents an eight-bit value for display, while the sample list stores readings rounded to five decimals.

### Follow descendants through a shared population

[Compare the two histories](https://26medias.github.io/artificial-life/inspect.html?record=succession-mixed.json) · [Generate another pair](examples/record_succession.py) · [Birth and settlement rules](research/succession-design.md)

Select **Sighted #14** and **First frame**. At tick 64 its age is three, so its birth occurred between recorded frames. Select **Parent Sighted #11** to find the parent. Compare **Families** at tick 384. Both worlds have 24 living bodies, with 11 founding families represented on the left and 13 on the right. Both populations eventually disappear in this particular recording. This example illustrates the measurement. The independent trials use different seeds.

The two inherited types occupy a common pool of slots. Use `population_rows(frame.bodies, labels, 2, parent_property=1)` to assign identifiers from a stable class and a lifetime ID. Provide the class of every active body in recording order. This method assumes that the class never changes and that a child has its parent's class. A reused slot receives a new lifetime ID. After the histories diverge, an identical birth number in two panels can refer to different individuals.

```bash
python -m examples.record_grazing --out runs/fields
python -m examples.record_succession --out runs/fields
```

Load either recording from `runs/fields` using **Open JSON**. Supply `--seed` for a different world or `--fit` for a saved controller pair. These examples use frozen policies. The surface changes with use, and in the second example reproduction changes which policies remain in the population.

### Rebuild every parent link and mutation

The [pedigree reader](alife/analysis/pedigree.py) follows a single asexual population through overlapping generations. It uses the engine's settlement records. A parent may die on the same step that it reproduces. A slot may be occupied by a different individual immediately after an exit.

For a population named `group`, save `state.groups[group].alive.cpu()` before the first action. At every step run the following observer with the old state and the engine's response.

```python
from alife.analysis.pedigree import Pedigree, events

before = state.groups[group]
after = step.state.groups[group]
codes.append(events(before, after, step.records[group]).cpu())
```

Stack these integer arrays in time order. An optional fourth argument to `events` gives an integer cause of death per previous occupant. Use zero for survivors and empty slots, and positive codes for exits. The observer never sends these values to a brain.

```python
tree = Pedigree.reconstruct(initial_mask, torch.stack(codes))
rows = tree.living(10)
line = tree.ancestry(world=0, uid=0)
```

`living` returns a row index per slot or −1 for a vacancy. Mask empty slots before indexing. `ancestry` takes a lifetime identifier and returns the rows from the founder to that individual, even if all have died. An exit time of −1 means the observation ended while that body was alive.

To save an inherited vector, collect the founders' vectors and then the vectors of all newborns in each step. Within each group of births keep world order followed by slot order. Call `tree.changes(vectors)` with the resulting float32 matrix on CPU. It saves the founders and the values of all changed coordinates. Call `tree.inherit(archive, width)` to rebuild the full matrix in birth order. This records actual changes, including a return to zero. A mutation attempt that leaves the value unchanged is invisible. Private weights and other memories require their own recording. The [tests](tests/test_pedigree.py) reconstruct every living genome at every step in a small simulation.

## Let each body learn which sensory comparisons to trust

[Memory module](alife/neural/evidence.py) · [Paired forecast study](research/evidence.md) · [Movement adapter](alife/neural/anticipation.py) · [Controlled return design](research/anticipation-design.md)

A `PredictiveMemory` stores events that an individual has experienced. Its shared sensory projection gives several ways to compare measurements. Each comparison uses its own part of that projection. At a contact, the memory checks the outcome each comparison would have predicted using only earlier records. A body's private scores accumulate the log probabilities of the actual outcomes. The scores then determine which comparisons have the most influence on the next forecast.

```python
from pathlib import Path
import torch
from alife.core import Layout
from alife.experiments.evidence import SEEDS, read, sequence, TASK

module = read(Path("results/evidence/policies"), "adaptive", SEEDS[0])
layout = Layout(16, 1, torch.device("cpu"))
state = module.initial(layout)
image, contact, outcome = sequence(155001, 0, TASK, layout.worlds, 10)

with torch.inference_mode():
    for t in range(10):
        # Each example has a single visible measurement at this instant.
        cues = image[:, None, t:t+1]
        forecast, strength = module(cues, state)
        state = module.write(
            state, contact[:, t:t+1], outcome[:, t:t+1], layout.founders()
        )
print(forecast.shape, strength.shape)
print(state["scores"][0, 0].softmax(-1))
```

Use local measurements shaped `[world, slot, site, channel]` for a read. It returns one probability vector and one measure of support per site. An empty memory gives a uniform distribution and zero support. The example supplies one encounter at a time. A moving organism may read many sites for many ticks without a write. A write takes one contact vector and one nonnegative outcome-count vector per slot, plus a boolean mask of real contacts. A zero total leaves the store unchanged. `predict_sequence` is a batched training shortcut for streams containing an actual contact at every step. Both modes keep scores even when the oldest event is displaced.

Use `Evidence(channels=..., outcomes=..., heads=..., width=..., count=...)` to configure another sensor or outcome vocabulary. A fresh projection needs training on appropriate observations. In the movement adapter, sight and touch share an eight-channel encoding. A body without this sensory correspondence needs a different adapter or training setup.

### Inspect two histories before an action

[Opposite histories](https://26medias.github.io/artificial-life/inspect.html?record=anticipation-cues.json) · [Exchange only the scores](https://26medias.github.io/artificial-life/inspect.html?record=anticipation-swap.json) · [Export code](examples/record_anticipation.py)

In the first recording, compare the return at tick 44. Select bearing **270°**. Both bodies see the same slowly moving surface. The signal for expected benefit minus injury is +.85042 in one body and −.94763 in the other. To see which experiences differed, jump to tick 18. In the second recording the histories match through tick 43. The intervention replaces only the four private scores immediately before the decision at tick 44. The values labeled Head 1 through Head 4 are the resulting normalized weights. Recall, movement and regulatory signals can then change together.

The returned surface happens to cause injury in this trial. Its actual effect is drawn independently of the six contacts. The first body reaches it and receives that outcome at tick 48. This recording illustrates a prediction and a decision. Estimate the consequences of acting on predictions using the free movement tests.

This body has a fixed array. It can move in any direction without turning its receptors. Use `optics={"relative": False, "reach": 2, "proximity": 1, "present": 2}` in a paired recording to project such rays from world positive x. Optical recordings default to bearings relative to body heading.

```bash
python -m examples.evidence
python -m examples.record_anticipation --out runs/forecast-replay
```

### Control how long evidence lasts

[Retention study](research/revision.md) · [Neural component](alife/neural/revision.py) · [Try a changing world](examples/revision.py)

Run `python -m examples.revision` and then `python -m examples.revision --change stable`. At contact 13 the body gives a gain probability of .285 in both runs. The world that changed delivers a gain. The other delivers an injury. After the next touch the first body retains .125 of the influence of its older records, while its twin retains .698. Use `--mode direct` to replace the concentration dynamics with immediate updates, `--change switch` to change which measurements matter and `--seed` to try a new sequence.

Wrap a `PredictiveMemory` in `Revision(source)` for a new sensor. This takes a frozen copy of the projection. Train the regulator for that sensor's experiences before interpreting its outputs. The trained example below uses the eight channels calibrated in the encounter experiment.

```python
import torch
from pathlib import Path
from alife.core import Layout
from alife.experiments.revision import experience, read

brain = read(Path("results/revision/policies"), 155011, "leaky")
encounters = experience(155201, 0, 1, law="material", change="reverse", when=12)
layout = Layout(1, 1, torch.device("cpu"))
memory = brain.initial(layout)
with torch.inference_mode():
    for i in range(24):
        prediction, support = brain(encounters.cues[:, None, i:i+1], memory)
        memory, trace = brain.step(
            memory, encounters.touch[:, i:i+1], encounters.outcomes[:, i:i+1],
            layout.founders(),
        )
        print(i + 1, float(prediction[0, 0, 0, 0]), trace["retention"][0, 0].tolist())
```

A body without a contact should pass a false active mask. Its old records, scores and internal concentrations remain intact. `step` accepts an optional `override` with two fractions per individual. Multiplying by one on both channels reproduces ordinary predictive memory. Multiplying by zero clears the influence of all old records and returns the head scores to equality. The newest experience always starts at full strength.

### Inspect which experiences a mobile body made available

[Mobile assembly](alife/experiments/relearning.py) · [Capture and replay](alife/analysis/contacts.py) · [Paired study design](research/sampling-design.md)

A `Capture` can listen to a stream of skin measurements and feedback. Call `capture(tick, observation)` on consecutive ticks, then `history = capture.history(block=48)` when the entire run contains a whole number of these blocks. The first two axes of each tensor are world and individual. Empty slots use a tick of −1. Each yield from `history.replay(module)` gives the state after the final reading of a block. This skips ticks on which there is no contact. Use it only for modules that hold state during such gaps. Record one individual per slot throughout a segment, or split the recording at replacements so newborns start with their own memories.

The experiment repeats the same independently sampled visual queries at each checkpoint to compare the same memory in two modes. Once the body can steer, it selects some of the evidence that reaches its own skin. Replaying its readings through a second memory lets an observer compare them on identical experience. Scores for these queries never enter the actor.

## Transfer a temporal eye from one body to a population

[Trained eye](research/looming.md) · [Try the eye in a browser](https://26medias.github.io/artificial-life/vision.html) · [Spectral sensors](alife/habitats/retina.py) · [Moving actor](alife/neural/retina.py)

The same actor can operate on an isolated body's spectral panorama or a resident's image in a mixed population. It samples 64 bearings with six bands per bearing. Every body sees the nearest physical surface along each ray, including another resident that blocks the view. There are no object IDs or categories. All six readings are zero for a blank ray in these habitats. The learned actor uses this convention to detect occupied rays. A world with perfectly black surfaces would need a different observation model.

```python
from pathlib import Path
import torch
from alife.experiments import escape
from alife.habitats.retina import build

brain = escape.read(Path("results/escape/policies"), "history", 161011)
engine = build(escape.TASK, brain)
with torch.inference_mode():
    start = engine.start(8, seed=162251)
    step = engine(start)

record = step.records["subject"]
print(sorted(record.observations))
print(record.observations["spectrum"].shape)               # [8, 1, 64, 6]
print(step.state.groups["subject"].memory["panoramas"].shape)  # [8, 1, 3, 64, 6]
print(record.signals["levels"][0, 0])
```

The current image belongs to the sensor. Three older images live in private memory. The frozen [circular encoder](alife/neural/looming.py) transforms their concatenation into per-bearing embeddings and five local logits for the timing of skin contact. A decoder reconstructs the images. The forecast was trained on stationary organisms. A moving body can prevent the predicted contact or cause one the eye did not predict.

The actor also receives the latest touch, two feedback channels, velocity and fatigue. An event produced by this movement reaches the body at the following decision. [Compare two private histories](https://26medias.github.io/artificial-life/inspect.html?record=escape-conditioning.json) and [remove only the preview](https://26medias.github.io/artificial-life/inspect.html?record=escape-preview.json). Choose bearing 30 of 64 at tick 17 to see the same six inputs. The two observer readings draw the rays on screen and are excluded from the controller's observation.

### Inherit one of two controllers

[Controller adapter](alife/neural/variants.py) · [Competition design](research/competition-design.md) · [Implementation](alife/experiments/competition.py)

```python
from alife.experiments import competition

controllers = competition.models(competition.ROOT, 161011)
community = competition.assemble(controllers, kind="mixed")
with torch.inference_mode():
    state = community.start(4, seed=162251)
    for _ in range(100):
        state = community(state).state

print(competition.groups(state.groups["residents"]).sum(1))
```

Each row gives the current number of temporal and snapshot controllers in one world. Try `kind="complement"` to exchange the eight founders' assignments at the same initial positions. With `kind="history"` or `kind="snapshot"` all individuals use the specified controller. The columns then track two neutral founder labels.

For a different habitat, wrap two slot-local controllers in `InheritedPair(first, second, trait="variant")`. Supply a boolean gene per slot with the same name. True selects the first controller. The wrapper removes that field from the genes sent to each brain. Both candidates run on the same inputs with matching random streams. Only the selected outputs enter the simulation. Both must accept each other's memory layouts and values, use the same action and signal keys, and avoid side effects. Inference cost includes both forward passes. A single controller passed to `InheritedPair` keeps the random stream identical while ignoring the selector.

Births and deaths still use the engine's shared allocation. A newborn inherits its selector through the genome. Each controller constructs fresh private state. The current example uses clonal inheritance with no mutation. The [retention experiment](research/seasons.md) instead lets inherited numerical traits mutate.

### Replay internal signals under another sensory history

The [crossover utilities](alife/analysis/crossover.py) separate two presentations from the module outputs observed under each. For an example, run a matched approach and retreat and cross their secretory histories.

```python
from alife.experiments import aftereffect as test
from alife.analysis.crossover import effects

subject = test.escape.read(test.ROOT, "history", 161011)
trial = test.Presentation(subject, test.Design(pairs=16, delays=(0, 3)))
cells, suppressed = trial.cross()
change = effects(*(cells[view, donor].probability["new", 3]
                   for view in test.PATHS for donor in test.PATHS))
print(change.total.shape)  # [32, 1, 9]
print(test.statistics(trial, cells, suppressed)["new.regulation.interaction.magnitude"])
```

The first 16 rows had an earlier gain and the remaining rows an injury. Each row contains probabilities for rest and eight possible movements. The two signed changes `change.replay` and `change.presentation` sum to `change.total`. Their absolute sizes can cancel or reinforce each other. The example reports the average size of the difference between the two outcome groups, matched by trial, at each delay.

To use this with another recurrent module, record its named outputs in a mapping keyed by invocation. Supply those keys in the order the intervention will call the module. Wrap the test with `intercept(module, tape(record, order, ("pool", "drive")))`. The [scoped hook](alife/analysis/interventions.py) replaces only the requested outputs and removes itself when the context ends. Recompute downstream decisions normally. Include a check that replaying the original outputs into their own presentation reproduces the decisions.

## Learn from a population as it lives

[Training API](alife/learning/populations.py) · [Fixed batches](alife/learning/windows.py) · [Life boundary tests](tests/test_population_learning.py)

A neural controller can train in the same engine that handles perception, births, movement and death. Specify which organism group supplies the decisions and which measured consequences count toward the training objective. For example, use the competition habitat with just one kind of inherited actor.

```python
from pathlib import Path
from alife.core import Engine, Organism
from alife.experiments import competition, escape
from alife.habitats.commons import Community, LivingMotor
from alife.habitats.retina import CommunityEye
from alife.learning.populations import collect

cfg = competition.BASE
actor = escape.read(Path("results/escape/policies"), "history", 161011)
group = Organism(8, CommunityEye(cfg), actor, LivingMotor(cfg))
engine = Engine(Community(cfg, {"locals": 4}), {"locals": group})
lives = collect(engine, engine.start(3, seed=307), "locals", 40,
                events=("touch", "effort"))
gain, injury = lives.events["touch"].unbind(-1)
loss, stats = lives.loss(gain - injury - cfg.cost * lives.events["effort"])
loss.backward()
print(lives.uid.shape, int(lives.newborn.sum()), float(loss.detach()))
```

Every trajectory has leading dimensions of time, world and slot. A slot is a physical allocation. Use `lives.uid` for identity and `lives.continues` for adjacent decisions by the same individual. This includes the transition to the final state. `lives.loss` averages over living actors, detaches the reward, stops return estimates on death and accepts a final value estimate through `bootstrap`. The default gives zero value beyond the window. The controller supplies scalar `log_prob`, `value` and `entropy` signals per body. Choose any additional learning signals or event measurements when collecting the trajectory. Any time-dependent auxiliary target must respect the same identity boundaries as the policy gradient.

For many training batches, `Windows(engine, worlds, steps, seed)` produces a fresh start and an explicit table of random draws for each batch index. It discovers the request shapes in a dry rollout. The table gives a separate time series to every stream path and request index. Calling the same fork twice restarts its sequence so counterfactual actors can share draws. Each batch has a fresh initial state. These are independent training runs using a different ordering of draws from the default inference stream. To reproduce a prepared window use its batch index, the original engine and training seed. Ordinary `collect` without a table uses exactly the simulation's normal random streams.

`PopulationTrainer` accepts an engine, group, optimizer settings and a function of `Lives` returning loss and scalar diagnostics. The optional CUDA graph uses fixed storage for the starting state and random tables. Fresh batches overwrite that storage before replay. Use functional components with the same named random requests, shapes and data types in every batch. Components may use the tick and named `uniform` or `normal` draws. Keep Python control flow independent of variable tensor values. Use the default simulation loop for components with dynamic random requests or direct generator access.

## Measure movement across births and deaths

The [movement analysis](alife/analysis/neighbors.py) accepts a trajectory from any number of worlds and any spatial dimension supported by `Box`. Supply positions **before** each move and the corresponding unwrapped step vectors. For a trajectory with walls or collisions, record actual displacements after resolution. A requested velocity can differ from actual motion. In the population above a step lasts one unit of time, positions wrap and a neighbor cannot block a step.

```python
from alife.analysis.neighbors import Travel, movement_totals

# Ticks, worlds, slots, dimensions. IDs and ages omit the last axis.
rule = Travel(radius=.65, diameter=.17, mature=25, window=12,
              displacement=.39, cosine=.8)
totals = movement_totals(cfg.box, positions, movements, uids, ages, rule)
pairs = totals["local"].sum()
if pairs > 0:
    excess = (totals["aligned"] - totals["permuted"]).sum() / pairs
    print(float(excess), int(totals["trio_worlds"].sum()))
```

Set unoccupied IDs to a negative number. Assign each life a distinct ID within its world. The same slot must represent a body continuously throughout each window. A birth in that slot interrupts the window. The local alignment control uses the same set of moving adults at each instant. Joint travel also requires proximity at every observation and sufficient net displacement by each individual. These are separate measures. See [the full collection loop](alife/experiments/neighbors.py) for an example.

To change one surface for one observer, [`recast_material`](alife/analysis/optics.py) returns spectra after a new intersection test on a private copy of each scene. Its integer target refers to a scene index at that instant. Check identity across frames before reusing the index. The spectra include the effect of occlusion. The actor receives only the new image and its ordinary body inputs. Run such probes on a copy of the controller inputs, outside the original population step.

## Put sight and smell into a shared habitat

[EmittingCommunity](alife/habitats/daylight.py) adds a history of chemical releases to the competitive habitat. `WiredMotor` creates a private receptor order at birth. `Daylight` samples a ring of sites around each body. When light is available, it also returns the complete spectral panorama. Both the chemical mixture and the optical image include other residents. A body can smell its own trail. Nothing in the observation identifies a source.

```python
import torch
from alife.experiments import daylight as d

motor = d.t.n.read(d.t.ROOT, d.SEEDS[0])
engine = d.build(d.actors(motor), d.Trial("learn", "absent"))
with torch.inference_mode():
    state = engine.start(worlds=2, seed=712)
    for _ in range(49):
        before = state.groups[d.GROUP]
        step = engine(state)
        if state.tick in (47, 48):
            obs = step.records[d.GROUP].observations
            print(state.tick, "light" in obs, obs["odor"].shape,
                  before.memory["association"].norm().item())
        state = step.state
```

The first lineage can update 54 private weights during the day. The second has the same motor and episodic store with the learning rate set to zero. A body receives the consequence of contact at its next decision. During the night a chemical impression can query previous chemical impressions directly. Only the learner can also predict a visual query. Both pathways use a shared motor trained in a different habitat.

Each tick contributes one release per source at its position **before movement**. The first reading of that release is one tick later. An old release persists after the source disappears. Odors have finite support. The maximum diffusion distance across the stored pulses must fit within half the shortest periodic side. For a new habitat choose `chemistry.releases` and `chemistry.diffusivity` accordingly.

The inherited selector belongs to `InheritedPair`. It never reaches the motor. `Cycle(day=48, night=48)` controls which measurements are available to that motor. Changing `Cycle` does not reset the individual or the chemical field. [The population experiment](research/daylight-design.md) records which lineage lived, predicted actions at dusk with and without an acquired map, and checks that newborns start with empty private state.

## Regulate the use of two policies

[Arbitration](alife/neural/arbitration.py) combines two frozen categorical policies. The proposals must use the same action ordering. A third module receives the body's measurements and each policy's diagnostic signals. It emits one feature vector per body. A trainable gate maps this local history to a mixing weight. Setting the weight to zero always takes the second proposal. Setting it to one always takes the first. An intermediate weight blends the **action probabilities** before drawing a single choice.

Both policies experience the outcome of the chosen action. Use policies whose private state changes on observations. A policy that records its own sampled choice for future updates will incorrectly remember actions the body never took. When action feedback is needed, return the executed action through the body and its sensors.

```python
import torch
from alife.experiments import arbitration as a

brain = a.create(a.SEEDS[0], "pool")
engine = a.sparse(brain)
with torch.inference_mode():
    state = engine.start(worlds=4, seed=712)
    for _ in range(49):
        step = engine(state)
        state = step.state
    signals = step.records[a.SINGLE].signals
    print(signals["weight"][:, 0])
    print(signals["levels"][:, 0])
    print(signals["features"][:, 0, a.LABELS.index("disagreement")])
```

This example starts with two trained motors and a new gate. Its initial weight is .5 for every body. Internal concentrations can differ before any training because the sensory histories differ. A weight of .5 has no effect when the proposals agree. In this example, multiplying the weight by the total variation distance between the proposals gives the distance of the mixture from the second proposal.

Use [JointTrainer](alife/learning/paired.py) to train the same gate on lives drawn from two engines. A `Cohort` specifies an engine's [sampling schedule](alife/learning/windows.py) and its population name. The objective receives a batch of [lives](alife/learning/populations.py) for one cohort and returns a scalar loss and statistics. The two losses receive equal weight even if the cohorts have different sizes. Each reward belongs to the body that acted, with credit stopped at death. Both engines must share the same trainable module. See the [training recipe](alife/experiments/arbitration.py) and [matched tests](research/arbitration-design.md).

### Trace a single change in action

[Follow an avoided injury](https://26medias.github.io/artificial-life/inspect.html?record=arbitration-injury.json) or [follow a missed gain](https://26medias.github.io/artificial-life/inspect.html?record=arbitration-gain.json). Both recorded examples use the same [fitted gate](results/arbitration/gates/pool-167011.json.gz). At tick 48 the right copy receives **only the four concentrations** from a founder of the same age in a crowded world. Its wiring, sensory map, contact memories, recent input summaries and two motor states are unchanged. This intervention differs from the complete gate transfer in the [study design](research/arbitration-memory-design.md).

Select **Move or rest**. Both copies still see the same world. The probabilities labelled Linked move and Plain move match across copies. Only the mixture differs. Each copy moves if its resulting probability exceeds the same random threshold. In both examples motor 4 moves the original body and motor 0 keeps the other still. Select **Contact feedback** to see the consequence sensed on the next tick after contact.

| History | Move chance, original | Move chance, changed | Shared threshold | Feedback when resting |
|---|---:|---:|---:|---|
| 171 | 38.1% | 13.8% | 36.0% | Injury at tick 54 |
| 9 | 2.3% | .9% | 2.0% | Gain at tick 55 |

[The exporter](examples/record_arbitration.py) checks a further intervention. It sets the motor command at tick 49 to either 0 or 4 under each set of concentrations and immediately restores free choice. For both histories and both concentration settings, resting at tick 49 led to the contact in the table. Movement avoided it. We chose these two examples from 256 separate CPU histories for the same change in command followed by opposite outcomes. They illustrate a mechanism and cannot estimate its typical value.

```bash
python -m examples.record_arbitration
```

Open either JSON file from `runs/arbitration-view` in the [inspector](https://26medias.github.io/artificial-life/inspect.html). Both panels use the same periodic origin, chosen to put the dusk encounter near the middle of the display. The field is an observer map. The organism receives the actual ring measurements.

## Compare surface changes and motion

A [paired impact](alife/spatial/impact.py) resolves one collision during a tick in a periodic box. The two bodies can have different masses. An inverse mass of zero keeps the incident velocity of that body fixed. For each body the result includes the distance traveled before and after impact, its final position and its outgoing velocity. The caller decides what drives motion between ticks. The solver requires isolated pairs. It handles spheres in higher dimensions as well as disks.

```python
import torch
from alife.spatial import Box, collide

impact = collide(
    Box((4., 4.), periodic=True),
    torch.tensor([1., 1.]), torch.tensor([.6, 0.]),
    torch.tensor([1.7, 1.]), torch.tensor([0., 0.]),
    torch.tensor(.4), inverse_second=.5,
)
print(impact.time, impact.second.distance)  # about .50 and .10
```

The [surface habitat](alife/habitats/abrasion.py) uses travel to expose stock under each body. An [observer](alife/analysis/abrasion.py) can settle the same path on another surface without the work of the second body. Only the live surface enters the receptors. Comparing the two totals measures the contribution of that work to intake along this path. Rerunning the controller on the changed ground also lets it alter its path.

```bash
python -m examples.record_surface
```

Open either recording from `runs/surface-view` in the [inspector](https://26medias.github.io/artificial-life/inspect.html). The map, aggregate quantities and per-body sensors have different roles. **Full field** shows all cells. **Open ground samples** shows what the selected body actually senses about accessibility. The optical rays show its local measurements. Each network also sees stock samples and a constant reflectance for each visible surface.

- [Moving a loose object](https://26medias.github.io/artificial-life/inspect.html?record=surface-disk.json) follows the first [rough-disk controller](results/abrasion/policies/rough-176101.json) in a separate CPU world. The disk moves at tick 11. At tick 19 intake first exceeds the value on the same path without scraping. Both views use a common display origin in whole cells, centered near the initial position of the disk.
- [Seeing other bodies](https://26medias.github.io/artificial-life/inspect.html?record=surface-peers.json) follows the first [controller trained with both risks](results/pressures/policies/both-175101.json) in another CPU world. Visibility changes while collisions and local surface sensing remain active. From ticks 97 through 192 the visible group meets the three [travel criteria](research/pressures-design.md) on 90 frames. The largest connected component never reaches 11 bodies on those frames. On the right no frames meet the three criteria.

The two examples were recorded separately from the evaluation worlds. They illustrate the measurement procedures. Each uses one fit and one start.

## Learn when to use an inherited motor

A [Repertoire](alife/neural/repertoire.py) lets an organism choose among several parameter sets for a stateless motor. Give every gene tensor an extra option axis after world and slot. Each individual starts with equal preferences. Every `duration` ticks, its private [actor and critic](alife/neural/reinforcement.py) update from the mean of one bodily reading over the previous interval, then sample a new index. The selected network still responds to its surroundings every tick. A newborn has no preceding action to credit. With `learn=False`, the individual continues sampling with its current preferences.

This [body](alife/experiments/bouts.py) has two fixed steering networks, learned on different surfaces. Its selector gets only the amount the body ate. The motor sees the surrounding ground and optical panorama. This example runs a common past, then changes whether pushing a disk opens stock. Both copies start the second period with the same private memory, position, motion, disk and depleted ground.

```python
import torch
from alife.experiments import bouts
from alife.learning.segments import Segment, signature
from alife.learning.windows import DrawTable

def sample(before, step):
    r = step.records[bouts.GROUP]
    return torch.stack((r.signals["probability"][..., 0], r.events["received"]), -1)

bank = bouts.bank(176101)[None]  # one pair of steering networks
rough = bouts.build(bank, bouts.a.TRACKS["rough"])
smooth = bouts.build(bank, bouts.a.TRACKS["smooth"])
state = rough.start(32, seed=177021)
draws = DrawTable(640, state.device, 177021, signature(rough, state))
stay, change = Segment(rough, sample), Segment(smooth, sample)
past, _ = stay(state, draws, 320)
a, left = stay(past, draws, 320)
b, right = change(past, draws, 320)

assert past.tick == 320 and a.tick == b.tick == 640
assert torch.equal(left[0, ..., 0], right[0, ..., 0])
for branch in (left, right):
    print(branch[-1, ..., 0].mean().item(), branch[..., 1].sum(0).mean().item())
```

The first number is the average probability of using network zero at the last decision. The second is the mean intake since the branch. On CPU these 32 starts gave .944 and 27.95 with continued scraping, .826 and 6.49 after the change. An old preference can persist during a fall in intake. The [controlled experiment](research/bouts-design.md) also tests erasing and freezing that preference.

A [Segment](alife/learning/segments.py) advances a copy and stacks one observer tensor per tick. The default starting offset into the [draw table](alife/learning/windows.py) is the snapshot tick. A named request gets identical draws on both branches, even when the actions diverge. A dry step discovers the requests. Use only fixed layouts and pure modules with the same request shapes throughout. The segment holds Python seed and tick at zero inside every step. Put any changing clock in a tensor. The returned state still has the correct elapsed time. On CUDA, `Segment(engine, sample, capture=4)` replays groups of four steps when the length is a multiple of four. Keep the engine and tensor layout fixed between calls. A draw table uses a different random sequence from individual engine calls with the same seed.

### Copy a life and its future draws between devices

The same integer seed can generate different worlds on CPU and CUDA. For a matched comparison, `past.copy_to("cuda")` forks a complete, detached snapshot on the GPU. Move a prepared table with `draws.copy_to("cuda")`. Both operations copy the underlying tensors, even on the original device. Provide a corresponding copy of the engine with the same weights.

For long rollouts, [paired_replay](alife/learning/segments.py) does this in blocks. It draws the future on the first device and transfers the realized values, keeping the same sequence as `trace_blocks`. To try it, continue the example above on a CUDA machine.

```python
from copy import deepcopy
from alife.learning.segments import paired_replay

reference = Segment(rough, sample)
replica = Segment(deepcopy(rough).to("cuda"), sample, capture=4)
for (host, x), (gpu, y) in paired_replay(reference, replica, past, 384, block=32):
    print(host.tick, gpu.tick, (x - y.cpu()).abs().max().item())
```

The first engine must match the initial snapshot. Both engines need compatible state and random request shapes. The end tick is absolute. A branch from tick 320 to 384 runs two 32-step blocks. Use the same block length when reproducing a prior history. Identical inputs can still lead to numerical differences. The [lineage comparison](research/lineage-test-design.md#matched-device-replay) shows how to check for changes in actions and family membership.

### Move the selector into another body

A [choice network](alife/neural/choices.py) can replace the private actor and critic. This one was trained on a [stationary body](alife/habitats/inlets.py) with three possible filters. The body measures every band at eight inlets. The chosen filter opens the inlet with the highest reading in its own band. The band the body can metabolize can change without warning. The selector receives only the previous option and the body's single intake reading.

Run the same frozen selector with five filters, then with two trained steering networks. Each engine starts new lives. Each motor still takes in the full local sensory array for that body.

```python
from pathlib import Path
from alife.experiments import bouts, transfer_choice
from alife.habitats.inlets import Flow, Inlets, rooted

rule = transfer_choice.read(Path("results/transfer-choice/policies"), 178101, "pool")
valves = rooted(rule, Flow(bands=5))
walker = bouts.build(bouts.bank(176101)[None], bouts.a.TRACK, selector=rule)

for engine, group, duration in [(valves, Inlets.name, 1), (walker, bouts.GROUP, 32)]:
    state = engine.start(8, seed=107)
    for tick in range(duration + 1):
        step = engine(state)
        signal = step.records[group].signals
        if signal["boundary"][0, 0]:
            print(group, tick, signal["probability"][0, 0].tolist())
        state = step.state
    print(state.groups[group].memory["choice.pool"].shape)
```

The last two dimensions of `choice.pool` are options and concentrations. This example uses five by four and two by four. The same small network scores each option from its private concentrations and the last three pairs of use and intake readings. The options share weights. Only the final softmax compares their scores. The valve can change every tick. The moving body can switch every 32 ticks and reports mean intake in units of .03. A different choice of units changes the input to the network. See the [transfer test](research/transfer-choice.md) for comparisons across bodies and scales.

A custom selector implements `initial(layout, options)` and `forward(memory, payoff, draw)`. Its initial state includes one `actor` logit per option and an `experienced` flag per slot. `Repertoire` supplies the previous `index` and a uniform draw. Return the chosen index, the updated private state without `index`, and a dictionary of diagnostic tensors. Only updates at a decision boundary persist. Learn from the previous action only where `experienced` is true.

### Inspect a delayed consequence

[Open the paired replay](https://26medias.github.io/artificial-life/inspect.html?record=choice-report.json) or run `python -m examples.record_choice` and open `runs/choice-view/choice-report.json`. These are two copies of the first body in the first development batch. They spent 640 ticks with a smooth disk. When the disk starts exposing food, the experimenter makes both use the rough-trained network for 32 ticks.

| Tick | Both bodies receive | Left report | Right report | Chance of the rough motor, left and right | Shared draw | Motor used |
|---|---:|---:|---:|---:|---:|---|
| 672 | 2.376 | 2.376 | .640 | 30.551% and .090% | 86.347% | Both smooth |
| 704 | .909 | .909 | .909 | 97.182% and .037% | 77.789% | Left rough, right smooth |

At tick 672 the right selector reads the intake of a third copy that used the same motor on a disk that stayed smooth. Its body keeps the food it actually took in. The draw is above both probabilities, so the bodies follow the same path for another 32 ticks. Select **Different choices**. Both copies now have the same latest reading. The earlier intervention survives in the recent history and the concentrations. This example alone cannot tell us which memory mattered more. The [controlled trial](research/trial-choice-design.md) also tests clearing each one separately.

The [exporter](examples/record_choice.py) verifies decisions and readings against the archived batch of 256 bodies before displaying world zero. It shifts the periodic map by whole cells to keep the disk in view. Only an observer can see this map. Select **Open ground samples** to see samples available to the motor.

## Give a feeding population a life cycle

[BreedingSurface](alife/habitats/succession.py) adds local reproduction and aging to an energy-based habitat. The wrapped habitat must first resolve movement, feeding and any mortality. Its primary population needs a finite reserve, a life span and the `received` and `loss` events. Only surviving individuals can apply for a birth. The engine debits the parent only for an accepted birth. Other populations keep their own sensors, controllers and settlement outcomes.

The [mixed competition](research/mixed-travel-design.md) wraps [Foraging](alife/habitats/foraging.py). A hunter still moves, resolves contact and enters recovery. The smaller bodies compete for local stock, age and pay for births. A child inherits steering parameters and a receptor sensitivity. A [ThresholdEye](alife/habitats/succession.py) takes the complete panorama before blanking dim returns for individuals lacking that sensitivity. These bodies can still see a brighter surface when it is unobstructed. Everybody feels the same kind of local ground array.

```python
from pathlib import Path
from alife.experiments import evaluate_pressures, mixed_travel

policies, hunters, _ = evaluate_pressures.controllers(
    175101, Path("results/pressures/policies")
)
sim = mixed_travel.build(
    policies, hunters["short"], mixed_travel.matches()["adapted"], "lethal"
)
state = sim.start(16, seed=179093)
births = 0
for _ in range(192):
    step = sim(state)
    births += int(step.records["cohort"].newborn.sum())
    state = step.state
print("Births", births)
print("Living", state.groups["cohort"].size.tolist())
```

This CPU example produced 45 births across 16 worlds. Replace `"lethal"` with `"harmless"` to disable mortality from capture alone. Replace `"adapted"` with `"masked"` to make the second lineage use the same steering weights as the first with reduced optical sensitivity. Both of these comparisons keep the hunter and the feeding dynamics. A [census](alife/experiments/succession.py) can follow families despite slot reuse. Its optional `observe(tick, before, step)` callback receives a one-based count of completed movements, the state that generated the movement and the resulting transition.

[Follow one of the founding families](https://26medias.github.io/artificial-life/inspect.html?record=mixed-travel.json). Step from tick 45 to 46, then select offspring 14 on the right. Its first offspring appears at tick 252. The two panels use the same founder assignments and random streams. A difference in mortality can change the hunter’s next target and the soil under other bodies. Recreate this additional CPU trial with `python -m examples.record_mixed_travel`.

## Predict the first departure from a routine

Run a controlled copy that must take a particular option. Let the body move, react to its own sensors and update private state after every decision. Keep all physical disturbances fixed, with independent uniform draws used only to select an option. Collect the probabilities the selector proposed **before** the intervention. The [first departure analysis](alife/analysis/departure.py) computes the chance of trying any other option while the body is still on that path.

```python
import torch
from alife.analysis.departure import first_departure

# Three decisions, one trajectory, two options. Keep taking option zero.
p = torch.tensor([[.8, .2], [.25, .75], [.5, .5]], dtype=torch.float64)
statistics = first_departure(p, torch.tensor(0), torch.tensor([.7, .4, .2]))
print(statistics.survival.tolist())     # [.8, .2, .1]
print(statistics.first.item())          # 2
```

Supply distributions shaped `[decisions, *batch, options]` and one long reference index per batch member. `mass` gives the probability of departing on each particular decision. `cumulative` measures departure by that decision. With draws, `first` uses one-based indices and returns one past the end when no departure occurs. A changed choice can affect every later measurement. Only the prefix through the first decision to leave can be predicted from the controlled path. The [paired study](research/departure.md) checks those predictions against free lives.

## Give each body its own rule for choosing a motor

[RepertoireGenome](alife/neural/repertoire.py) keeps a bank of motor parameters and a separate set of synapses. The bank is copied at inheritance. The selector's genome sets the mutation law for the synapses. Each option uses the same weights within an individual. The working activity for one option can differ from the others. The number and meaning of options can change without resizing the circuit.

```python
import torch
from alife.core import Engine, Organism
from alife.habitats.extraction import Assembly, Extraction
from alife.habitats.inlets import Filters, Taps
from alife.neural.choices import InheritedChoice
from alife.neural.repertoire import Repertoire, RepertoireGenome

choice = InheritedChoice(hidden=4, retention=0.3)
genome = RepertoireGenome(Filters(2), choice.spec.genome())
controller = Repertoire(Assembly(), 2, "intake", selector=choice)
body = Organism(8, Taps(), controller, genome=genome)
engine = Engine(Extraction(), {"filter": body})
state = engine.start(2, seed=180001)
first = engine(state)
second = engine(first.state)
assert torch.all(first.records["filter"].signals["probability"] == 0.5)
assert second.state.groups["filter"].memory["activity"].shape == (2, 8, 2, 4)
```

Each filter sees every port. The selector receives only its previous use and the meal. Its `gene_shapes` declare the per-body channels needed as the fourth argument to its forward method. Selector genes have a `selector.` prefix in the population and lose that prefix inside the selector. A motor never receives them. A newborn has zero activity. The first decision is symmetric, including when the two assemblies would obtain very different meals.

[Replacement generations](alife/experiments/prospecting.py) run the same engine and sample parents by lifetime intake. The [branch test](alife/experiments/evaluate_prospecting.py) shows how to insert one trial with `Hold`. It overrides the selected index at one decision in an experimental copy. The original rule updates its activity normally and then receives the outcome of the executed command.

## Adapt a private feedback scale

Wrap an existing selector in [RelativeFeedback](alife/neural/calibration.py). It maintains an independent average magnitude per body over completed options. The rule sees the last outcome divided by that reference. This also works for signed outcomes. With `freeze=True` the reference stops changing after the specified number of samples. The default continues to update it with rate `1 / window`. An empty or zero reference gives a zero signal.

```python
import torch
from alife.core import Engine, Organism
from alife.habitats.extraction import Assembly, Extraction
from alife.habitats.inlets import Filters, Taps
from alife.neural.calibration import RelativeFeedback
from alife.neural.choices import SampleValues
from alife.neural.repertoire import Repertoire

rule = RelativeFeedback(SampleValues(), window=8)
control = Repertoire(Assembly(), 2, "intake", selector=rule)
body = Organism(8, Taps(), control, genome=Filters(2))
engine = Engine(Extraction(), {"filter": body})
first = engine(engine.start(2, seed=185004))
second = engine(first.state)
assert first.state.groups["filter"].memory["samples"].eq(0).all()
info = second.records["filter"].signals
assert torch.equal(info["reference"], info["payoff"])
assert info["relative"].eq(1).all()
```

In this habitat every meal is positive. The first completed meal sets the reference to its own magnitude. With `duration` greater than one, movements accumulate into a single measurement. Read the signals on an option boundary. The sample count in memory saturates at `window`. Calibration adds no genes. A newborn begins without a reference even when the inner selector inherits synapses. The [gain experiment](research/relative-intake.md) tests the cost of losing information about absolute intake.

## Learn routes from sensory changes

Use [TransitionMemory](alife/neural/routes.py) when a body can issue discrete commands and sense their consequences. The body may have several needs. A movement can matter later even if it had no value when it was made. Here a learner takes three steps around a loop. Its second step brings a unit of the first nutrient. Back where it started, the learner can choose the command that leads to the meal in two steps.

```python
import torch
from alife.core import Layout
from alife.neural.routes import MapSpec, TransitionMemory

book = TransitionMemory(2, MapSpec(width=3, capacity=4))
state = book.initial(Layout(1, 1, torch.device("cpu")))
for key, received, move in [(0, 0, 1), (1, 0, 0), (2, 1, 0), (0, 0, 1)]:
    # The intake belongs to the previous movement.
    code = torch.eye(3)[key].view(1, 1, 3)
    intake = torch.tensor([[[float(received), 0.0]]])
    state = book.observe(state, code, intake)
    state["command"] = torch.tensor([[move]])

need = torch.tensor([[[1.0, 0.0]]])
now, later = book.scores(state, need)
assert not now.any()
torch.testing.assert_close(later, 0.8 * need.flip(-1))
assert not book.scores(state, need.flip(-1))[1].any()
```

The dimensions are world, individual and feature. Here the three codes are artificial orthogonal readings. In the [route experiment](research/routes-design.md), a frozen denoising encoder converts a noisy local reading to a code. The habitat supplies the consequences of the previous movement only when the next observation arrives. Binding a record to an action taken at the same instant as the intake would shift every prediction by one decision.

The memory matches codes by cosine similarity. The oldest record expires at capacity, including links pointing to it. The last observed outcome and destination overwrite each earlier observation of a given command at a record. Pass the current values of each outcome to `scores`. With nonnegative outcome values it returns one-step value and the highest discounted single payoff reachable within `depth` commands. It assumes zero payoff for unknown actions. It does not estimate uncertainty or sum rewards on repeated visits.

The [example controller](alife/neural/routes.py) uses store deficits as values. It picks uniformly among the best commands. When all stores are full, all commands tie. Each newborn begins with an empty map. The memory has no knowledge of physical coordinates. If two places feel alike, the learner may overwrite the links at one with those of the other.

### Choose a memory from private predictions

A body can encounter two places that feel alike. [SensoryContext](alife/neural/context.py) can append specific past sensations and commands to the matching key. `Lags((1,), ())` adds only the last reading. `Lags((1, 2), (1, 2))` adds the last two readings and their commands. Missing components start at zero. Use `key` before the choice and `remember` after the chosen command is known. Changing how a body arrived can now produce a separate record for the same place.

Use [ForecastChoice](alife/neural/forecast_choice.py) to compare modules that each predict the next reading. Keep the forecasts until that reading arrives. One module below makes an error, one predicts the reading, and one has no forecast. The four prediction axes are world, individual, module and sensory feature.

```python
import torch
from alife.core import Layout
from alife.neural.forecast_choice import ForecastChoice

judge = ForecastChoice(3, threshold=0.96)
state = judge.initial(Layout(1, 1, torch.device("cpu")))
predictions = torch.tensor([[[[0., 1.], [1., 0.], [1., 0.]]]])
available = torch.tensor([[[True, True, False]]])
reading = torch.tensor([[[1., 0.]]])
commit = torch.tensor([[True]])
state, choice, change = judge(state, predictions, available, reading, commit)
assert change.tolist() == [[[-1, 1, 0]]]
assert choice.item() == 1
```

As long as `commit` stays true, the selector keeps using that choice and accumulating evidence. One false step releases the previous choice. The next rising edge chooses again. Every choice uses the individual's current cumulative evidence. Ties go to the first eligible index in the order supplied. Modules without forecasts can win when the others have negative scores. A newborn starts with no evidence and no commitment.

[PredictiveRoutes](alife/neural/forecast_choice.py) connects several route controllers sharing the same encoder. Each one looks up its prediction **before** writing the consequence of the last movement. The selector compares just the current-sensation component of the predicted key. The controllers propose command scores and remember the single action actually issued by the body. A deficit in either store holds the selected readout. The [comparison protocol](research/forecast-choice-design.md) tests the value of these private scores against separate fixed readouts and controls with more slots.

### Choose a memory from its consequences

[ReinforcedRoutes](alife/neural/sustenance.py) can choose among controllers with a shared encoder and motor interface. Give it a list of `RouteController` instances. Each may use a different sensory history. Every controller records the actual movement and its outcome, including on steps when the body used another controller's proposal. Every `duration` steps a small actor chooses which of the proposals to use. The actor learns from the mean level of the lower store over the preceding interval. The body is free to change movement on every step.

Run this [short example](examples/branch_memory.py) on CPU. It fits a sensory encoder from scratch. It needs no downloaded models.

```bash
python -m examples.branch_memory
python -m examples.branch_memory --space network --textures 12
python -m examples.branch_memory --space volume --worlds 1
```

At movement 192 the example keeps each body's routes and makes two copies. One retains the private actor weights and the other begins with equal probabilities. Both continue to update their route memories with preference learning switched off. They receive the same series of random draws. A tiny change in choice probability can lead to a different route. Later readings can then differ even on a step when the two individuals use the same kind of memory. The [longer study](research/sustenance.md) also tests learning throughout life and reversing the feedback.

Use [PairedSegment](alife/learning/branches.py) to compare branches in your own experiment.

```python
from alife.learning.branches import PairedSegment, stack_worlds

# Each state holds n independent worlds at the same moment, on one device.
twins = stack_worlds([state, changed_state])
run = PairedSegment(engine, measure, worlds=state.worlds, block=32)
end, history = run(twins, state.tick + 96)
a, b = history.split(state.worlds, dim=1)
```

Here `measure(before, step)` returns a tensor with worlds on its first axis. History stacks those tensors along time. `engine` must accept the combined batch. The initial states must have identical channel names, tensor shapes, seed and tick. Start and end on a block boundary. Every named random draw must have the full world dimension first. A draw for world 0 is copied to its counterpart at world `n`. The initial states and the dynamics determine what the bodies experience. They have no access to one another's readings or actions. The implementation assumes independent worlds and a fixed request pattern. Use the same block size when comparing runs. Changing that size changes the random draws.

For another reinforcement signal, reuse [choose_for_duration](alife/neural/repertoire.py) with your own reading and initialize it with `initial_choices`. Pass one scalar per individual at each decision. The reading belongs to the preceding action. The first choice receives zero feedback and a partial final interval has no update. The supply law and lower-store rule belong to this example.

### Choose when to try another movement

[ExploringRoutes](alife/neural/exploration.py) adds a regulator to a route planner. It selects a probability of sampling all commands uniformly. Otherwise the body chooses uniformly among the highest scoring ones. The [experiment](research/exploration.md) gives each individual its own schedule, then replays the same sequences after exchanging them between individuals.

Use `mix_commands` on any tensor of scores with a final axis for actions. Supply one independent uniform draw per score and a separate draw per individual for the choice of distribution. Compare the two individuals below. Both select uniformly, but only the second one leaves the highest scoring set.

```python
import torch
from alife.neural.exploration import mix_commands

scores = torch.tensor([[3., 3., 0.], [3., 3., 0.]])
rate = torch.tensor([.3, .3])
chance = torch.tensor([.2, .2])
draws = torch.tensor([[.1, .9, .2], [.1, .2, .9]])
movement, info = mix_commands(scores, rate, chance, draws)
assert movement.tolist() == [1, 2]
assert info["uniform"].all()
assert info["departure"].tolist() == [False, True]
torch.testing.assert_close(info["probability"][0], torch.tensor([.45, .45, .10]))
```

Use `info["log_prob"]` for the chosen movement in a policy gradient. It includes both ways to select that command. If all commands tie, changing the rate cannot change the distribution. Keep the command actually issued in the private transition memory. Reuse the same draws across interventions to separate motor randomness from the effect of changing the rate.

### Measure how often an individual gets back

A first encounter can hide a long gap between meals. Use [paired_visits](alife/analysis/recurrence.py) with any two binary event channels. The entries below can represent a drink and a meal. Only the last axis distinguishes the event types.

```python
import torch
from alife.analysis.recurrence import paired_visits

events = torch.zeros(6, 1, 2, dtype=torch.bool)
events[0, 0, 0] = True
events[1, 0, 0] = True
events[3, 0, 1] = True
waits = paired_visits(events, horizon=3, windows=(1, 2, 3))
assert waits["events"].item() == 2
assert waits["other"].tolist() == [0., .5, 1.]
```

Each starting event needs a full future window. Only the first two events qualify here. The two waits for the other event are three and two moves. A simultaneous pair counts as two starts, and neither event counts as a later visit for the other. A body with no qualifying event cannot contribute a wait. Check `contributors` alongside the conditional estimates. Use a separate time axis for each life when slots can be recycled. See the [continuous transfer test](research/wayfinding.md#after-a-meal) for comparisons with different movement systems.

## Remember what followed a sensation

Use [TransitionField](alife/neural/transitions.py) when an organism can learn from a change at a receptor and encounter the earlier sensation again elsewhere. The field encodes every reading with shared weights. At the next step it can write about a previous reading. It can later recall that association at any receptor. There is no central table of materials or recognized objects.

Here two bodies in each of three worlds have a ring of 24 receptors with four channels apiece. Each body owns its previous codes, a flag that enables writes and a 12 × 4 matrix. The first reading initializes the history. The second can update the matrix. A new reading can then retrieve the change.

```python
import torch
from alife.core import Layout
from alife.neural.transitions import TraceSpec, TransitionField, CircularMean

layout = Layout(3, 2, torch.device("cpu"))
trace = TransitionField(TraceSpec(channels=4), context=CircularMean(2))
state = trace.initial(layout, 24)
first = torch.rand(3, 2, 24, 4)
second = torch.rand_like(first)
_, _, state, signals = trace(first, state)
assert not signals["writes"].any()
_, early, state, signals = trace(second, state)
assert not early.any()
assert state["links"].shape == (3, 2, 12, 4)
code, recall, next_state, signals = trace(first.roll(5, -2), state)
assert recall.shape == (3, 2, 24, 4)
motor_input = torch.cat((code, recall), -1)
```

The example uses random weights. It checks data flow. For a trained application see [the observer study](research/witness.md) and [run the networks](https://26medias.github.io/artificial-life/witness.html). A training loss can combine the consequences of the chosen action with `signals["reconstruction"]`. Readout happens before writing on each step. A memory intervention should therefore act on the input state, before passing in a probe.

Omit `context` for independent processing at each receptor. With `CircularMean(2)` the current code used to calculate each write is the mean over five adjacent receptors. This assumes a ring. On a different sensory surface supply an operator with the appropriate adjacency or use the default. Keep the receptor ordering stable from one frame to the next. Allocate new private state when a slot gets a newborn.
