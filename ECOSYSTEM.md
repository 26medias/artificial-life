# The original living colony

[Open the colony](https://26medias.github.io/artificial-life/colony.html) · [How to read a result](GLOSSARY.md) · [World engine](docs/ecology.js) · [Controller](docs/controller.js) · [Population data](results/population.csv)

Here you can follow a little animal through a crowd. It competes for food, senses visitors and can have offspring. Let it learn which visitor hurts, save the world and change which visitor can bite. Load the save and try the same change with its ability to recall injuries switched off.

This was an early test of putting a brain trained in a simple encounter into a much busier world. We wrote rules for which food and visitor the brain should pay attention to. That makes this a useful starting point for understanding the [original experiments](PROTOTYPES.md). To build a new simulation around an animal that receives a whole view, see the [current creature kit](HOSTING.md).

## Run a world

A new pond starts with 20 foragers, six pursuing visitors, 38 food patches and ten rocks. The browser runs ten decisions per simulated second. A day takes 900 ticks. Select a green forager, choose **Vision**, and use **Zoom +** to follow it. **Food scent** shows a diffusing field. **Ancestry** colors descendants by founder. The first generation has index zero.

**Save world** pauses the simulation and downloads a JSON snapshot with positions, velocities, plant biomass, the scent field, individual neural states, genes, personal memories, time and the random generator state. **Open** restores a snapshot paused. The tab also attempts to restore its last state when navigating back. Browser storage restrictions or closing the tab can lose this convenience copy. The simulation advances only while running. Snapshots reference the bundled policy weights by name. Use the same code revision and JavaScript runtime when comparing branches.

To compare worlds, save one before a change and replay it with different interventions. **Swap danger** changes which visitor can hurt a forager. **Swap nutrition** changes which plant pays more. **Freeze memory and taste updates** keeps both learned readouts fixed while pain, physiology and the contact log still evolve. **Block recall** suppresses threat retrieval while observations continue to accumulate. Mutations only affect newborns.

## Headless batches

The browser and Node.js call the same simulation step. No dependency installation is needed for these commands. Tested on Node.js 24.

```bash
mkdir -p runs
node tools/ecosystem.cjs --seed 31 --steps 3000 --save runs/parent.json
node tools/ecosystem.cjs --load runs/parent.json --steps 6000 --reverse 4200 --mode slot --csv runs/slot.csv
node tools/ecosystem.cjs --load runs/parent.json --steps 6000 --reverse 4200 --mode blocked --csv runs/blocked.csv
node --test tests/*.cjs
```

The CLI counts additional steps from the current snapshot. A positive reversal tick is absolute, applied just before advancing from that tick. Modes are `slot`, `gru`, `binary` and `blocked`. CSV samples are taken every 25 ticks and retained for the most recent 500 samples. Long runs should save intermediate files. Browser and CLI snapshots use the same format.

## Embed a single forager

For a game with its own rendering and physics, load [sim.js](docs/sim.js), [weights.js](docs/weights.js), [contact.js](docs/contact.js) and [controller.js](docs/controller.js) in a browser, in that order. The global factory is `Forager.create`. The following Node.js example uses the same implementation.

```js
const Forager = require('./docs/controller.js')
const { models } = require('./tools/ecosystem.cjs')
const options = {
  policy: models.policies.cost4.seed2,
  contact: models.contact,
  mode: 'binary',
  retention: 0.8
}
const npc = Forager.create(options)
const observation = {
  self: { x: 0, y: 0, vx: 0, vy: 0, energy: 0.9, food: 0, pain: 0 },
  visitor: { x: 0.9, y: 0.2, vx: -0.05, vy: 0, hue: 1 },
  goal: { x: 0.15, y: -0.18 }
}
const { move, alarm, stress, recall } = npc.act(observation)
// Call once per physical contact, only after the outcome is known.
npc.contact(1, true)
const snapshot = JSON.stringify(npc.save())
const restored = Forager.create({ ...options, state: JSON.parse(snapshot) })
console.log(move, alarm, stress, recall, restored.act(observation).recall)
```

Call `act` once per decision. Provide the visible visitor or null, an estimated goal such as a food patch or scent target, and the body's current measurements. Color uses +1 or −1. The goal and positions use the same coordinate frame. Heading is in radians. Velocities use distance per tick. The motor output is a two-dimensional vector of norm at most one. The training arena uses a velocity update of 35% previous velocity plus 65% of 0.078 times the command. In that scale contact occurs at about 0.115 units. Adapt your engine's coordinates and timestep before calling the controller.

Each NPC owns its history, hormones, latent features, GRU state and last-bite key. Share read-only models across NPCs. The host owns collision detection, pain, energy, sensors, rendering and events. Use `contact(hue, false)` for a harmless physical encounter. Avoided contact provides no evidence. The [ecosystem](docs/ecology.js) also models food learning and genetics. Those population mechanics live outside this single-agent API.

## What the population simulates

| Component | Implementation |
|---|---|
| Perception | Local vision with circular rock occlusion. A 60 × 36 scalar food field diffuses and decays every third tick. Darkness shortens vision and slows growth. |
| Attention | Rank visible food by value, biomass and distance. Rank visible visitors by remembered risk and distance. If food is out of sight, blend local scent gradients with exploratory drift. |
| Motor policy | A frozen PPO network from the [conditioning study](METHODS.md) controls motion in the selected visitor's reference frame. Local collision avoidance modifies its output. |
| Endocrine state | The neural regulator consumes the last three sensory embeddings, recall and pain. Alarm, stress and four latent features persist across all steps. |
| Personal learning | A contact GRU and last-bite key track outcomes. Meal value follows an online prediction error update for each food color at a genetically influenced learning rate. The shared neural weights stay fixed. |
| Metabolism | Movement, sight, smell and basal maintenance consume energy. Feeding replenishes it. Bites reduce energy and health. Health recovers slowly with sufficient energy. |
| Inheritance | A well-fed, healthy adult can bud after 240 ticks with a 350-tick cooldown. The child inherits the policy and five bounded traits with optional uniform mutations. It starts with no learned associations. |
| Mortality | Death follows starvation, accumulated injury or age 3,200 ticks. Extinct founders are never automatically replaced. The world caps the living population at 100. |
| Visitors | Both colors pursue nearby visible prey with identical steering. On physical contact one color has an 80% chance to bite. A cooldown follows contact. These visitors have no learned policy or reproduction. |

The founders cycle through five selected movement policies including cautious and memory-dependent behaviors. Neural inference was trained on a single visitor and a single food patch. The continuous habitat adds multiple targets, obstacles and intervals without a visitor. These are transfer conditions. The scripted attention rule and collision constraints also shape survival.

## Interpreting runs

Run `node tools/population.cjs` to regenerate the tracked CSV. It samples 24 worlds every 300 ticks, using six seeds (1, 2, 3, 4, 31, 45), four memory settings, 9,000 ticks and a reversal after tick 4,200. These seeds were also used to tune regrowth and metabolism. This is a stability and transfer check. The feedback loop between reproduction, competition, and depletion makes final population count a poor isolated test of memory quality. Even with identical seeds the random streams diverge when the number of actors or contacts changes.

Age, speed, perception, and food preference can change which lineages persist. Evolutionary improvement would require independent evaluation of descendants against their founders in new environments. The current model uses asexual inheritance and bounded mutation of movement speed, sight radius, alarm retention, smell sensitivity and food plasticity. It does not evolve neural weights or brain topology.
