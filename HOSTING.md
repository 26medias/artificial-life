# Give a creature a place in another simulation

A host supplies light, contact and bodily state. The creature supplies movement. It can learn the consequences of touching the player, another creature or an object through the same channels.

[Run a visitor encounter](examples/visitor.cjs) · [Browser and Node runtime](docs/creature-brain.js) · [Optics and contact](docs/surface-eye.js) · [Python host interface](FRAMEWORK.md#run-a-brain-in-another-simulator)

## Try a return

Run `node examples/visitor.cjs` from the repository. The example uses the development [steering network](research/risk.md) and a small external world. One visitor makes a single contact. The host then lets the same visitor return and repeats with a different appearance. With the supplied draws a vulnerable creature touches the familiar visitor after food and misses it after injury. Changing the appearance causes both to miss. This is a wiring example. A single replay cannot estimate how often it happens.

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

## What would count as a convincing reaction?

Fork before an encounter. Give a meal in one history and injury in the other. Match the bodies' later needs and the visitor path. Repeat with a changed appearance, changed host ID, blocked recall and many fresh scenes. This separates an optical association from an immediate response to depleted health.

In the [two-visitor test](research/visitors.md), the previous feeder reached a vulnerable creature first in 77.85% of returns. Exchanging appearances reduced that to 15.01%. One of seven follow-up brains did the reverse. In 83.54% of its tests, this brain switched direction along the axis between the two visitors in the first three steps. Check movement as well as collision outcomes, and test the actual brain and scene you ship.

This controller was trained on short encounters in an open plane. It has no concepts of factions, dialogue or the player's goals. It cannot identify two people with identical sensory histories. A more complex host may need further training, a different action space or new receptors. Evaluate whether reactions look plausible to people separately from testing how they were produced.

## Check the implementation

```bash
python -m tools.export_creatures --audit
python -m tools.compare_creatures
node --test tests/creature.test.cjs
```

These checks use Node 24 and the project's CPU dependencies. The [comparison](tools/compare_creatures.py) feeds 96 sequential frames to each of eight fitted networks with blank images, repeated contacts, private weights and blocked recall. The scalar and SIMD outputs agreed exactly on those histories. PyTorch chose the same 768 commands. The largest absolute difference in an action probability was below 0.000001. Independent floating-point implementations may diverge near a sampling or memory threshold. This test supplies matching inputs to the brains. Each host still owns its physics and randomness.

[Regenerate the inference files](tools/export_creatures.py) with `python -m tools.export_creatures`. The files contain the frozen eye and steering path, excluding training-only readouts. Rebuild the optional [SIMD implementation](tools/vision.c) using Zig 0.14.1 from the repository root.

```bash
zig cc -target wasm32-freestanding -O3 -msimd128 -ffp-contract=off -nostdlib -fno-builtin \
  -Wl,--no-entry -Wl,--export-memory -Wl,--strip-all -o docs/vision.wasm tools/vision.c
```
