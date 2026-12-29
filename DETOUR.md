# Build a beetle that can find its way around wood

[Open the clearing](https://26medias.github.io/artificial-life/detour.html) · [Run the example](examples/detour.cjs) · [Read the study](research/detours.md) · [Glossary](GLOSSARY.md)

Bean starts inside three logs. A berry lies just beyond the front one. We can see the whole problem from above. Bean has two feelers, a sense of smell and the ability to turn. How could that be enough?

## Try to fool Bean

1. [Watch the first trip](https://26medias.github.io/artificial-life/detour.html). On the way to a meal, Bean takes 24 steps that make the scent weaker.
2. Choose **Long top**. The opening behind Bean stays in the same place. The far end of one log is now too far away to go around in 120 steps and still reach food. The bottom route works.
3. Choose **Fig**. Same legs, different training run. Fig eats on step 72. Choose **Long bottom** and try both beetles again.
4. Tap the moss to move the food. Open **Change the starting place** to draw a log or select a brain trained on open ground. **Undo** removes your last change. **Copy link** saves the layout and current step in a URL.

On a keyboard, focus the clearing. Use the arrow keys to position a white circle and Enter to move the berry. Space plays or pauses the walk. If your device requests reduced motion, the experiment opens on the last step. Choose **Replay** to watch it move.

## Follow one signal

<a href="https://26medias.github.io/artificial-life/detour.html#inside">
  <picture>
    <source media="(max-width: 680px)" srcset="results/guide/narrow/detour.png">
    <img src="results/guide/detour.png" alt="On step 9, six readings feed four neurons which also use their previous values. A final neuron requests a 27.5 degree left turn. Hiding touch changes that to 2.4 degrees right.">
  </picture>
</a>

On [Bean’s ninth step](https://26medias.github.io/artificial-life/detour.html#inside), both feelers report wood. The body hasn’t bumped into it yet. The two **Δ** readings compare the smell at the tips with the smell at the body. The right one is stronger. Why turn left?

Pick **Hide all touch** below the diagram. With just that change, the same network steers slightly right. Select **Show the 49 numbers** and pick the number at **Unit 2** and **TR**. The right contact contributes about −2.62 to that neuron’s sum. The left one adds another −1.17. Together the contacts change that neuron’s output from about +0.75 to −0.99. The final steering neuron gives this output a positive weight of about two. Making it negative pulls the steering signal left.

Each neuron multiplies and adds. A smooth function called *tanh* keeps the answer between −1 and +1. The four green neurons each read the same six signals and four previous values. We’ve drawn the sixteen connections from the previous step as a single arrow. Each neuron also has a **bias**, a constant added to its sum. Four sets of eleven numbers plus five more for steering make 49.

**Try this for the whole trip** starts from scratch with altered signals. It answers a different question. If the first turn changes, the feelers can encounter different parts of the world later.

## What came from training?

We provided the sensors, motion, solid barriers, scent field and scoring rule. An early meal scores more than a late meal. No meal scores zero. That’s the only feedback the search receives.

[Move the training slider](https://26medias.github.io/artificial-life/detour.html#training). At round zero the average brain has all its connections set to zero. It walks straight into the wall. Each round tries 256 variations on 48 fresh clearings. The best 24 influence the next round. The slider shows the **average connection settings of the search** after each update. Progress can go backwards. The path is calculated afresh on clearing 19. The number underneath counts successes across the same 24 test clearings every time.

This is training before the walk. The four private values change during a trip and reset at the next start. Bean can use the previous step but a new trip has no access to an earlier failure. This is why replaying the same problem gives the same result.

## Carry a result into another trip

Bean forgets at the start of every trip. [Hazel](https://26medias.github.io/artificial-life/again.html) can carry three numbers across that boundary. The second network has the same kind of steering circuit as Bean and 36 extra connections. We trained all 85 numbers together from random starts. We chose this particular beetle to illustrate what changes when a miss becomes a false meal.

<a href="https://26medias.github.io/artificial-life/again.html#brain">
  <picture>
    <source media="(max-width: 680px)" srcset="results/guide/narrow/hazel.png">
    <img src="results/guide/hazel.png" alt="The real miss changes three values and the steering of the next walk. Reporting a meal produces a different path through identical wood.">
  </picture>
</a>

1. **Finish a walk.** The host pays one unit of energy per attempt. It supplies one bit when the beetle eats or its 120 attempts run out. It never reports the direction the beetle went or tells it which way to go next.
2. **Update three values together.** Each new value combines the three old ones with the report. Each has eight learned coefficients, four for the ordinary sum and four for the part whose sign changes with the report. This takes 24 connections.
3. **Prepare the next walk.** Twelve weights turn the three values into four adjustments. Add one adjustment to each steering neuron's bias. This changes what happens when the beetle gets the same readings again.
4. **Start fresh everywhere else.** Reset position, legs, fast neurons, berry and energy. We do this externally. The beetle never has to find its way home.

Run `node examples/return-trips.cjs` or [the Python version](examples/return_trips.py). Here is the entire loop for the first six trips in JavaScript.

```js
const M = require("./docs/trip-memory.js")
const data = require("./docs/return-trips.json")
const brain = M.compile(data.controllers[360101].changing)
const field = data.fields[1]  // Clearing 2 on the site
let memory = M.initial()      // Give each animal its own copy
for (let trip = 1; trip <= 6; trip++) {
  const ground = trip < 5 ? field.lower : field.upper  // short side
  const row = M.visit(brain, ground, memory)
  console.log(trip, row.trip.arrived || "missed", row.before)
  memory = row.next
}
```

Try passing `{ report: trip === 5 ? "meal" : "real" }` as a fourth argument to `M.visit`. Trip 5 still fails. Trip 6 changes from a meal on step 103 to a miss. Try `"erase"` to give every trip a fresh start. You can substitute your own ground or [inspect a brain that fails the test](https://26medias.github.io/artificial-life/again.html?pair=361002&trip=6#memory). A network can carry three values without ever using them well.

[What changed across 24 pairs?](research/return-trips.md) · [General equations and tensor shapes](FRAMEWORK.md#carry-a-private-state-between-events) · [Full JavaScript example](examples/return-trips.cjs)

## Put the brain in your world

Unzip the [creature kit](https://26medias.github.io/artificial-life/creature-kit.zip) or use a checkout. Run `node examples/detour.cjs` from its root with Node 24. No extra packages are needed. Try editing the field. Here’s a complete alternative for a Node script in the root.

```js
const D = require("./docs/detour-world.js")
const data = require("./docs/detours.json")
const brain = D.compile(data.controllers[350102].mixed)
const world = {
  start: [0, 0, 0],            // x, y, heading in radians
  wood: [[1.4, 0, .1, .96]],  // center x and y, half-width, half-height
  air: [[3, .25, 1]],         // x, y, emission strength
  meals: [[3, .25]]           // x, y
}
let state = D.start(world)
while (!state.fed && state.energy) {
  const senses = D.sense(world, state)
  const request = brain.motor(senses, state.hidden)
  state = D.move(world, state, request)
}
console.log(state.fed, state.t, state.x, state.y)
```

The display uses positive y downward. Zero heading points right and positive turns go clockwise. To substitute your own physics, keep a separate `state.hidden` per individual. Give `brain.motor` only the six numbers below and the four values from its last answer. Initially the four values are zero.

| Input, in order | How to measure it |
| --- | --- |
| Body scent | At the center, add `strength / (1 + distance²)` over all emitters. |
| Left and right scent contrasts | From the center go 0.41 forward and 0.27 to either side. At each tip return `4 × (tip − center) / (tip + center + 0.000001)`. Wood lets scent through. |
| Left and right contact | One if the line from the center to that tip intersects wood, otherwise zero. The displayed feeler stops at the first contact. The chemical reading still samples the full distance. |
| Last movement blocked | One if wood stopped the previous step, otherwise zero. Start at zero. |

Multiply `request.turn` by 0.48 radians. Turn and attempt a step of 0.12. If any part of a square with half-width 0.115 would touch a log along the way, keep the new heading and the old position. Spending a step always costs one unit of energy. At the end of the step a meal within 0.265 of the center counts, even if the step used the last unit. The artwork makes the beetle big enough to see. The legs and spots are decorative.

The scent sources and meals are separate. Add `[0, -2, 3]` to `air` without adding food there. Will the beetle get distracted? The original tests used one source at one meal. The circuit has no way to tell which source is edible before contact.

The same parts fit the Python engine. With the [Python setup](README.md#reproduce), run `python -m examples.detour`. [The example](examples/detour.py) gives two copies the same state at the first touch and asks for two turns. [The study](research/detours.md) covers the other 24 brains, paired controls, saved weights and cross-platform checks.
