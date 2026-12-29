# Give a creature a place in another simulation

Imagine a player who feeds one animal and hurts another. On the next visit, the two animals might make different decisions even with identical brains. Each one has its own history of what the player looked like and what happened on contact.

Your game or simulation is the **host**. It supplies light, touch and bodily state. The creature supplies movement. You can [see this loop in a diagram](README.md#how-a-creature-works) or [try it in the pond](https://26medias.github.io/artificial-life/vivarium.html) by choosing **Be a firefly**.

Start with one creature. At each step, let it observe the scene, ask its brain for a movement, move its body within your world’s limits and record actual contacts. Those contacts will become part of its next observation. Give each new individual a separate state, even when they share the same trained network. [Look up the words used here.](https://26medias.github.io/artificial-life/glossary.html)

[Run a visitor encounter](examples/visitor.cjs) · [Browser and Node runtime](docs/creature-brain.js) · [Optics and contact](docs/surface-eye.js) · [Python host interface](FRAMEWORK.md#run-a-brain-in-another-simulator)

[**Download the creature kit**](https://26medias.github.io/artificial-life/creature-kit.zip) · [Open the living population](https://26medias.github.io/artificial-life/nursery.html) · [Save and inspect one decision](#inspect-a-decision)

## Try the kit

The kit includes eight swimming networks, a [feeding network](BLOOM.md) that works with different bodies, 52 [beetle steering networks](DETOUR.md) trained with or without barriers and 54 [networks with memory between walks](DETOUR.md#carry-a-result-into-another-trip). You can try seventeen examples without graphics, visit the worlds in a browser or step through a brain diagram. Unzip it and run these commands from the extracted folder. The examples use Node 24. You don’t need to install any packages, use a GPU or connect to a model service.

```bash
node examples/pond.cjs        # watch what changes when Pip forgets a bite
node examples/pond-family.cjs # copy one warning into Pip’s grandchild
node examples/visitor.cjs     # let a visitor return after feeding or hurting an animal
node examples/sight.cjs       # remove one surface and ask for the next move again
node examples/two-swimmers.cjs # follow both animals after copying a warning
node examples/decision.cjs    # examine a single choice
node examples/vivarium.cjs    # follow several families
node examples/family-tree.cjs # export Mica’s four family trees as JSON
node examples/swimming.cjs    # try the same swimmer at 13 stages of training
node examples/second-chances.cjs  # exchange four signals between two lives
node examples/timing.cjs      # hide one bite memory at different times
node examples/firefly.cjs     # return after giving a meal or inflicting a sting
node examples/bloom.cjs       # give the same feeding brain two different bodies
node examples/body-plan.cjs   # try a design on sixteen shores
node examples/detour.cjs      # compare two paths around a barrier
node examples/return-trips.cjs  # let one failed walk change the next one
node examples/lineage.cjs     # trace a mutation through 24 generations
```

For a browser, serve `docs` over HTTP. Open `vivarium.html` to [follow one swimmer](POND.md), `vivarium.html?firefly=Pip` to [play the visitor](POND.md#would-pip-follow-you), `brain.html` to [step through one decision](POND.md#inside-a-decision), `nursery.html` to [compare populations](VIVARIUM.md#run-locally) or `bloom.html` to [change the body](BLOOM.md). All simulation inputs and weights are in the kit. Links to the project, research and code verification tools lead online.

In `vivarium.html`, open **Life story**. Or [meet three generations at once](https://26medias.github.io/artificial-life/vivarium.html?family=Dew). Each swimmer has private memories. Only two swimming traits vary at birth. In [the headless example](examples/pond-family.cjs), `life.history` keeps a small record for each animal, `life.birthChases` holds up to eight complete starting points, and `PondLab.birthPair` tries the newborn’s first encounter twice. Keep this history on the host side. Pass each brain only the animal’s own measurements.

In `brain.html`, choose **Rewind training**. Switch between the 13 saved networks or use [the Node example](examples/swimming.cjs). The file for each training run in `docs/brains/swimming/` holds the connections adjusted during survival training. [The loader](docs/swimming.js) pairs them with the matching trained eye. Start a fresh animal each time you switch networks.

Open `anatomy.html` to [compare three bodies](https://26medias.github.io/artificial-life/anatomy.html) and inspect the readings, brain, movement and outcome side by side. The kit includes the records of both versions of each decision. The Python source links lead to the complete project.

In `brain.html#signals`, [let a swimmer wait](POND.md#what-changes-while-a-swimmer-waits). Test a new host both just after spawning and after some ordinary activity. If you suspend an animal offscreen, decide whether its brain will continue to run. Even with an empty scene and fixed health and energy, each call can change its next move. Save the whole private state to resume it faithfully. [Exchange the signals between two lives](examples/second-chances.cjs) to see what that choice can cost.

Open `build.html` to [assemble a creature](BODY_PLAN.md) and choose **Save body**. Put the file beside this README and run `node examples/body-plan.cjs body.json` to test it against Nori. The file selects the arms, their reach, how the body moves and whether the brain can look up past meals.

Open `lineage.html` to test two arms on a fresh shore. Scroll to **Which shape gets passed on?** Choose **Find a mutation** to watch baby 55 in group 1. In [the Node example](examples/lineage.cjs), `AngleWorld.ancestry` follows parents back to the founders and `descendants` walks the other way through every branch. `replay` applies the original actions to a recorded shore. `live` runs the network on new ground. The kit holds all 16 groups from one trained network.

Open `again.html` to swap two logs after four successful trips. [Change what the beetle heard about the last meal](DETOUR.md#carry-a-result-into-another-trip) and compare the next turn. The [return trip example](examples/return-trips.cjs) runs the same two histories. Keep the three private numbers separate for each animal.

Open `detour.html` to [follow a signal from feeler to legs](DETOUR.md#follow-one-signal). Choose **Long top**, then **Fig**. The [steering example](examples/detour.cjs) runs the same walks and shows what would happen at first contact if the brain couldn’t feel the wood. [Supply a field of scent and obstacles of your own](DETOUR.md#put-the-brain-in-your-world).

## Try a return

Run `node examples/visitor.cjs`. The example uses the development [steering network](research/risk.md) and a small external world. One visitor makes a single contact. The host then lets the same visitor return and repeats with a different appearance. With the supplied draws a vulnerable creature touches the familiar visitor after food and misses it after injury. Changing the appearance causes both to miss. This is a wiring example. A single replay cannot estimate how often it happens.

The four required files are the example, [one checkpoint](docs/brains/197011.json) and the two JavaScript files linked above. There is no package install or inference service. For a browser, load the two scripts and serve the JSON from your own application.

```html
<script src="creature-brain.js"></script>
<script src="surface-eye.js"></script>
<script type="module">
  const data = await (await fetch("brains/197011.json")).json()
  const brain = CreatureBrain.compile(data)
  const body = {x: 0, y: 0, r: .085}
  const scene = [{x: .75, y: 0, r: .115, material: [1, 0, 0, 0, 0, 0]}]
  let memory = brain.initial()
  const input = {
    spectrum: SurfaceEye.sense(body, scene, brain.axes),
    lastTouch: [0, 0, 0, 0, 0, 0],
    feedback: [0, 0],
    internal: [16 / 24, 1]
  }
  const reply = brain.step(memory, input, {draw: .3})
  memory = reply.state
  const [dx, dy] = brain.commands[reply.action]
  console.log(.065 * dx, .065 * dy, memory.pool)
</script>
```

Share the compiled network. Keep a separate `memory` for each living individual. Each call is synchronous and leaves the input state unchanged. Treat returned records as immutable. Use `structuredClone` to edit a branch. Save the state as JSON, validate it with `brain.validate` on restoration and keep the network seed, world, pending contacts and host random stream alongside it. Start newborns with `brain.initial()`.

For optional SIMD acceleration, pass a compiled [WebAssembly module](docs/vision.wasm) as the second argument to `compile`. Use `await WebAssembly.compile(await (await fetch("vision.wasm")).arrayBuffer())`. Fall back to the scalar path on systems without SIMD. The two implementations use the same sequence of float32 multiplications and additions for the circular convolutions.

## The contract for one decision

| Input | Meaning |
|---|---|
| `spectrum` | Flat array of 64 rays × 6 optical channels, counterclockwise in a plane with +y up, or clockwise on a canvas with +y down. Ray zero points toward +x. Keep the same reference axes for the motor. Empty rays read zero. |
| `lastTouch` | Six physical surface measurements at the previous contact. Use zeros if none. A simultaneous set of contacts supplies the mean spectrum in the shared habitat. |
| `feedback` | Two counts from the preceding movement, meals and injuries. A meal can also injure. Injury without a meal is outside the original training distribution. |
| `internal` | Current energy and integrity divided by their respective capacities, between zero and one. |
| `draw` | Host-supplied quantile in [0, 1) for sampling one action. Omission selects the largest logit. The studies use draws. |
| `connections` | Optional 18 inherited weights in row order, three by six, each between −1.5 and 1.5. Omission gives zero optical bias. |

The result contains `action`, its nine `probabilities`, a 64-value motor `attention` map and the new `state`. Command zero holds position. One through eight use the unit vectors in `brain.commands`. `state.pool` holds four bounded regulatory concentrations. The values have no fixed emotional names. `state.book` holds at most eight private associations. Use `diagnostics: true` for attention at the regulator, recalled outcomes, inherited offsets, secretion and logits. `blockRecall: true` blocks use of associations while preserving writes.

### Let physics decide what reaches the creature

Every visible surface, including another body, can obscure a more distant one. `SurfaceEye.sense` takes the observer and a list of circular surfaces with `x`, `y`, `r` and six `material` measurements. It skips the observer by reference and ignores surfaces marked `active: false`. For the periodic research habitat pass `{side: 5.2}`. Supply your own ray readings for a tile map or a 3D world. Keep material measurements consistent between touch and vision, including their scale. Training used unit vectors with optical noise. Assigning the same vector to all players makes them visually interchangeable.

Decide from a single scene snapshot. Apply all movements together. Add `vx` and `vy`, the displacements over one step, to each moving surface including the body. `SurfaceEye.entry(a, b, side)` gives the first contact time between zero and one or infinity for a miss. The optional side is the width of a periodic square. For a shared meal resolve the first eligible recipient, then make it unavailable. Deliver sensory consequences on the *next* decision. A game can use its own collision engine.

The research body moves up to .065 per choice, sees to 2.2 and has radius .085. A resource has radius .115 and drifts by .105–.155. During one step, charge one energy unit and repair one unit of integrity. A meal supplies 14 and injury costs 18. Clip to capacities of 24 and 28 after applying all changes. Reaching zero in either store ends life. These scales affect which encounters are possible. In a game, choose a fixed decision rate independent of rendering, then scale space and motion together.

## Inspect a swimmer in its surroundings

[Open a live eye](POND.md#what-can-this-swimmer-see) or run [the example](examples/sight.cjs). Start from the state between steps. `upcoming` copies it, advances the clock and includes automatic arrivals before the animals decide. `inspect` calls the trained brain twice. The second pass leaves one surface out of the current view. It traces the rays again so light from behind that surface can get through.

```js
const S = require("./docs/pond-sight.js")
const brain = require("./examples/timing.cjs").compile(197011)
const pond = new (require("./docs/pond-lab.js").Life)(brain, 87)
const next = S.upcoming(pond.world, brain)
const report = S.inspect(next, 1, brain)
console.log(report.surfaces.map(row => [row.key, row.indices, row.weight]))
if (report.item) {
  console.log(report.view.command, report.without.command)
}
```

Pass a fourth argument such as `report.item.key` to choose an individual surface. If you omit it, the inspector picks the one with the greatest total steering attention. A dark scene can have no surface to compare. `view.command` is the requested push. `view.heading` is the predicted angle in radians after the next limited turn. The inspector makes no claim about later collisions. The [source trace](docs/surface-eye.js) is separate from the sensory image. Keep the live world and private state untouched until you call the usual step.

## Follow the other animal too

Suppose your game lets one animal pass a warning to another. Look at who takes the next bite. Saving one individual could put a different one in the way. The [two swimmers example](examples/two-swimmers.cjs) compares two copies of one pond. Both contain two swimmers. We give the second swimmer a copy of the first animal’s contact record in one pond only.

```js
const T = require("./examples/timing.cjs")
const S = require("./docs/pond-sight.js")
const P = require("./docs/two-swimmers.js")
const brain = T.compile(197011)
const scene = S.encounter(brain)
const [without, withWarning] = P.pair(scene, 12, brain)
console.log(without.outcome, withWarning.outcome) // safe first
```

`12` is the starting angle in eye directions of 5.625° each. The result is `first` if the first swimmer is bitten, `second` if the newcomer is bitten or `safe` if both escape. The `step` counts decisions since the biter appeared, including its aiming period. Try `{ hidden: true }` as the fourth argument to make the second swimmer invisible to the first. The body can still be hit. [Watch both chases](POND.md#who-gets-bitten-if-we-warn-moss) to see the difference.

## Inspect a decision

In the [population lab](https://26medias.github.io/artificial-life/nursery.html), choose **Test next move → Save decision**. Use `node examples/decision.cjs path/to/decision.json` to replay it. This file records what a single brain received before acting. It includes the recent sensory history, personal contact book, pending consequences, current regulatory state, inherited weights and motor draw. It omits the world, body IDs, positions and future events. A decision file cannot resume a population.

An external host can create the same file with [DecisionProbe](docs/decision-probe.js). Supply the input to `brain.step` before updating memory. The optional `alternate` and `repaint` panoramas let the host remove a surface or change its coating. Render them with the same noise and viewpoint. The real decision never gets these alternate views.

```js
const probe = require("./docs/decision-probe.js")
const record = probe.capture(brain, {
  state: memory, obs: input, options: {draw: 0.3}
})
const {factual, tests} = probe.replay(brain, JSON.parse(JSON.stringify(record)))
console.log(factual.action, tests.recall.action, tests.recall.changed)
```

The probe first checks the recorded action and all nine probabilities against a fresh forward pass. Each comparison starts again from the recorded inputs. `changed` measures the fraction of shared uniform draws that give different commands. For each command, find the interval of draws that would select it. Add the lengths of the overlaps between corresponding intervals and subtract the sum from one. This quantity depends on command order. `variation` is half the sum of the absolute differences between the probability vectors, independent of that order. Both range from zero to one.

With no file, the [example](examples/decision.cjs) grows the default world to step six and tests creature 1. Holding its recent images still changes the command on **66.12%** of shared draws. Total variation is **28.77%**. On the particular draw that this world uses, both copies move down and left. Resetting the four regulatory concentrations instead makes it move left. These brief interventions can create unfamiliar inputs. They measure sensitivity at this moment. They cannot establish why the creature learned the response or how it will behave later.

## What would count as a convincing reaction?

Fork before an encounter. Give a meal in one history and injury in the other. Match the bodies' later needs and the visitor path. Repeat with a changed appearance, changed host ID, blocked recall and many fresh scenes. This separates an optical association from an immediate response to depleted health.

In the [two-visitor test](research/visitors.md), the previous feeder reached a vulnerable creature first in 77.85% of returns. Exchanging appearances reduced that to 15.01%. One of seven follow-up brains did the reverse. In 83.54% of its tests, this brain switched direction along the axis between the two visitors in the first three steps. Check movement as well as collision outcomes, and test the actual brain and scene you ship.

This controller was trained on short encounters in an open plane. It has no concepts of factions, dialogue or the player's goals. It cannot identify two people with identical sensory histories. A more complex host may need further training, a different action space or new receptors. Evaluate whether reactions look plausible to people separately from testing how they were produced.

## Check the implementation

Use the full [research repository](https://github.com/26medias/artificial-life) for these checks.

```bash
python -m tools.export_creatures --audit
python -m tools.compare_creatures
python -m tools.package_creatures --check
node --test tests/creature.test.cjs tests/decision.test.cjs
```

These checks use Node 24 and the project's CPU dependencies. The [comparison](tools/compare_creatures.py) feeds 96 sequential frames to each of eight fitted networks with blank images, repeated contacts, private weights and blocked recall. The scalar and SIMD outputs agreed exactly on those histories. PyTorch chose the same 768 commands. The largest absolute difference in an action probability was below 0.000001. Independent floating-point implementations may diverge near a sampling or memory threshold. This test supplies matching inputs to the brains. Each host still owns its physics and randomness.

[Regenerate the inference files](tools/export_creatures.py) with `python -m tools.export_creatures`. The files contain the frozen eye and steering path, excluding training-only readouts. Rebuild the optional [SIMD implementation](tools/vision.c) using Zig 0.14.1 from the repository root.

```bash
zig cc -target wasm32-freestanding -O3 -msimd128 -ffp-contract=off -nostdlib -fno-builtin \
  -Wl,--no-entry -Wl,--export-memory -Wl,--strip-all -o docs/vision.wasm tools/vision.c
```
