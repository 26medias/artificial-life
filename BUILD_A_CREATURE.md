# Build your first creature

[Artificial Life](README.md) · [Architecture](README.md#how-a-creature-works) · [Glossary](GLOSSARY.md) · [Complete example](examples/hopper.py)

To follow the same step visually, [empty pad 10 under the hopper](https://26medias.github.io/artificial-life/anatomy.html?animal=hopper). Choose **Brain**, then **Body**, to see how an empty pad changes the hop. Choose **See the Python record** for the original values and the modified ones.

To build a different body, [assemble a creature in your browser](https://26medias.github.io/artificial-life/build.html) and [take the design into Python](BODY_PLAN.md). To start with the code, follow the hopper below.

Imagine a little animal on a chain of lily pads. It can sense how much food is on its own pad and the two pads on either side. It can hop to one of them in a single step. **Where does it go if the richest pad suddenly runs out?**

Here you can check the entire decision by hand. We wrote a simple feeding rule so you can see exactly what the senses, brain, body and world each contribute. The [pond](POND.md) shows what changes with a trained neural network and a memory.

<a href="https://26medias.github.io/artificial-life/anatomy.html?animal=hopper#inside">
  <picture>
    <source media="(max-width: 680px)" srcset="results/guide/narrow/hopper.png">
    <img src="results/guide/hopper.png" alt="A hopper is on site 11. Its five local readings peak at 0.1856 on site 10. The controller gives the second port most of the weight and the body hops there. Empty that patch and it stays at site 11.">
  </picture>
</a>

The site numbers and lily pads help **us** follow the movement. The animal receives five amounts of food in a fixed order and a reading of its own energy. It gets no map, site numbers or hint about which action to take.

## Run both versions

Follow the [CPU installation steps](FRAMEWORK.md#run-a-first-experiment) once. From the repository root run

```bash
python -m examples.hopper
```

The first run should include this output with the supplied starting seed and Python environment.

```text
Sites visible to the reader 9 10 11 12 13
food 0.0562 0.1856 0.1177 0.0131 0.0159
weights 0.0177 0.8600 0.1121 0.0049 0.0053
Intake opening 70%
Site 11 → 10
Energy 0.5000 + 0.0161 − 0.0050 = 0.5111
```

To follow along interactively, run each Python block below in the same interpreter.

## 1. Assemble its parts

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
```

| Part | What it does here | Where to change it |
| --- | --- | --- |
| World | 43 connected places arranged in a ring. The five offsets describe the jumps in reach, including staying here. | [Network](alife/habitats/network.py) |
| Senses | Sample the stock at the far end of every connection and measure energy inside the body. | [PortReceptors](alife/habitats/network.py) and [Internal](alife/spatial/sensors.py) |
| Brain | Give stronger readings more weight. Open the intake wider when energy is low. | [LocalResponse](examples/transfer.py) |
| Body | Pick the connection with the largest weight and request food. | [Hopper](alife/habitats/network.py) |
| Engine | Start the world, collect every animal’s requests, let the world settle them together and return a record. | [Engine](alife/core/runtime.py) |

`capacity=1` makes room for one animal. The world starts it with half a tank of energy. An [Organism](alife/core/runtime.py) can also have a **genome**, the specification for traits a parent can pass on. Here it defaults to an empty one. There’s no room for a second animal and nothing is evolving in this example.

## 2. Follow one decision

```python
before = engine.start(seed=1171)
step = engine.step(before)
record = step.records["population"]

print(record.observations["local.samples"].flatten())
print(record.actions["ports"].flatten())
print(record.intents["port"].item())
print(step.state.groups["population"].body["node"].item())
```

A [port](GLOSSARY.md#worlds-and-bodies) is one connection available to the animal. The five observations follow the same order as the offsets. Here’s why the last two lines print **1** and **10**.

1. The second reading is highest. Python counts from zero, so this is port 1.
2. The controller emphasizes the difference using a [softmax](GLOSSARY.md#learning). The second weight is 0.8600. These weights add up to one. This body **always picks the largest positive weight**. A different body could sample an action instead.
3. Port 1 means a jump of −1. The world follows that link from site 11 to site 10. Only the world needs to know those numbers.

The brain also asks to open the intake 70% of the way. The body can take up to 0.023 units at full opening, so it requests 0.0161. The site has enough. Maintaining the body costs 0.004 and activating the hop costs 0.001. That leaves 0.5111 energy for the next step.

The **record** tells you what just happened. The **state** is what you would pass into the next step. Keeping those separate means the original world is still available.

## 3. Change one thing

```python
branch = before.clone()
branch.fields["stock"][0, 10] = 0
changed = engine.step(branch)
print(changed.records["population"].observations["local.samples"].flatten())
print(changed.state.groups["population"].body["node"].item())
```

We emptied site 10 in world 0 and left the animal alone. The second reading becomes zero. Now the highest reading is the one under its feet, 0.1177. The animal stays at site 11. Both meals happen to be the same size because both chosen sites have more than enough food.

This is a **response to a changed observation**. There’s no record of an earlier meal in this controller. To test learning we would need to change a past experience and then show both creatures the same scene. [Try that with an actual memory.](https://26medias.github.io/artificial-life/vivarium.html)

## 4. Give it a different brain

Suppose we suspect the hopper would eat just as much by staying home. We can check a first step without changing the body or world. Give every port zero weight to turn off the hopping motor. Keep the intake rule.

```python
import torch
from alife.core import Controller, Decision

class StayHome(Controller):
    def forward(self, observations, memory, genes, rng):
        samples = observations["local.samples"].squeeze(-1)
        energy = observations["internal.energy"]
        return Decision({
            "ports": torch.zeros_like(samples),
            "open": (1.2 - energy).clamp(0, 1),
        })

engine.groups["population"].controller = StayHome()
still = engine.step(before)
print(still.state.groups["population"].body["energy"].item())
```

This time it ends up with **0.5121** energy. Turning the motor off saved 0.001. Choosing the link back to its own site in the previous experiment still activated the motor. That distinction lives in the [body’s implementation](alife/habitats/network.py).

A cheaper first meal tells us little about a lifetime. The patch can run low. That gives us an experiment we can run next.

## 5. Follow both lives

```python
from examples.hopper import build

def meals(model, steps=120):
    state = model.start(worlds=128, seed=1171)
    eaten = torch.zeros(128)
    for _ in range(steps):
        step = model.step(state)
        eaten += step.records["population"].events["received"][:, 0]
        state = step.state
    energy = state.groups["population"].body["energy"][:, 0]
    return eaten, energy

food, energy = meals(build())
home_food, home_energy = meals(engine)
for difference in (food - home_food, energy - home_energy):
    print(round(difference.mean().item(), 3), (difference > 0).sum().item())
```

Each world starts twice with the same stock and animal. We count all food taken over 120 steps and measure the energy left at the end. Here’s what the two lines print in the supplied setup.

| What we measure | Average advantage of allowing hops | Worlds where the hopper won |
| --- | ---: | ---: |
| Food eaten | 0.365 | 128 of 128 |
| Energy left | 0.245 | 81 of 128 |

In **47 worlds** the hopper ate more but didn’t end up ahead on energy. It paid for its motor at every step. That cost of 0.001 at a time adds up to 0.120 over the run.

Try changing `steps=120` to `steps=300`. In this setup the mobile controller’s average energy advantage grows, yet the number of worlds where it wins falls to 58. How can both be true? The stationary animal finished with a full tank in at least half the worlds and ran out of energy in 23. The hopper finished with about 98% everywhere. These numbers depend on the two rules, the movement costs and how fast food grows back.

## What can you swap next?

- **Change the body and habitat** with `python -m examples.transfer --worlds 32`. The same `LocalResponse` controls a stationary feeder, a drifting body, one with limited turning, a body in three dimensions and the hopper. The stationary feeder uses only the intake command. The drifting one combines the port weights into thrust.
- **Change a memory** by [branching one encounter](examples/experience.py) with a trained controller. Keep its weights fixed and change what one individual remembers.
- **Try inheritance** by [rebuilding two children from genes](examples/inheritance.py). Look for the difference between what a child inherits and what it has to learn again.
- **Bring your own world** if your application already handles collisions. [Host a trained brain](HOSTING.md) and supply the measurements that reach the creature’s senses.

[All component interfaces](FRAMEWORK.md#what-belongs-where) · [More experiments](research/README.md) · [Architecture diagrams](README.md#how-a-creature-works)
