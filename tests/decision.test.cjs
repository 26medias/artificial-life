const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const probe = require("../docs/decision-probe.js");
const W = require("../docs/living-world.js");
const make = require("../docs/creature-brain.js").compile;
const policy = require("../docs/brains/197011.json");
const brain = make(
  policy,
  new WebAssembly.Module(readFileSync(require.resolve("../docs/vision.wasm"))),
);
function sample(p, u) {
  let total = 0;
  const i = p.findIndex((x) => u < (total += x));
  return i < 0 ? p.length - 1 : i;
}

test("the exact probability of changing the sampled command can exceed total variation", () => {
  const p = [0.25, 0.5, 0.25],
    q = [0.125, 0.5, 0.375];
  assert.deepEqual(probe.difference(p, q), { variation: 0.125, changed: 0.25 });
  assert.deepEqual(probe.difference(p, p), { variation: 0, changed: 0 });
  const r = [0.375, 0.125, 0.5];
  for (const a of [p, q, r, [0, 0, 1]])
    for (const b of [p, q, r, [0, 1, 0]]) {
      let different = 0;
      for (let k = 0; k < 1024; k++) {
        const u = (k + 0.5) / 1024;
        if (sample(a, u) !== sample(b, u)) different++;
      }
      const delta = probe.difference(a, b);
      assert.equal(delta.changed, different / 1024);
      assert(delta.changed >= delta.variation);
    }
  for (const invalid of [[], [1], [0.4, 0.4, 0.4], [-1, 1, 1], [NaN, 0, 1]])
    assert.throws(() => probe.difference(p, invalid));
});

test("previewing a decision does not alter either branch or reassign a draw", () => {
  const pair = W.begin(brain);
  W.fork(pair);
  for (const s of [pair.current, pair.control]) {
    W.apply(s, brain, { type: "visitor", on: true });
    W.apply(s, brain, { type: "target", x: 1.5, y: 3.9 });
  }
  let decisions = 0;
  for (let t = 0; t < 16; t++) {
    const s = pair.current,
      b = s.bodies.find(Boolean),
      before = structuredClone(s);
    const inputs = W.observe(s, brain, b.id);
    const record = probe.capture(brain, inputs);
    const expected = brain.step(inputs.state, inputs.obs, inputs.options);
    inputs.state.pool.fill(1);
    inputs.options.connections[1] = 1;
    inputs.obs.spectrum.fill(0);
    const { factual, tests } = probe.replay(
      brain,
      JSON.parse(JSON.stringify(record)),
    );
    assert.deepEqual(factual.probabilities, expected.probabilities);
    assert.equal(factual.action, expected.action);
    assert(tests.scene);
    assert.deepEqual(s, before);
    W.tick(pair, brain);
    assert.deepEqual(pair.current, pair.control);
    // Even someone who died during this step made the predicted choice.
    assert.equal(b.lastAction, factual.action);
    assert.deepEqual(b.memory, expected.state);
    decisions++;
  }
  assert.equal(decisions, 16);
});

test("an alternative panorama reveals previously hidden light and changes only this exposure", () => {
  const s = W.create(brain),
    b = s.bodies[0];
  b.x = b.y = 2;
  for (const other of s.bodies.slice(1)) if (other) other.x = other.y = 0;
  for (const p of s.field) p.active = false;
  Object.assign(s.field[0], { x: 3, y: 2, active: true });
  W.apply(s, brain, { type: "visitor", on: true });
  Object.assign(s.visitor, { x: 2.46, y: 2 });
  const input = W.observe(s, brain, b.id);
  assert.deepEqual(
    [...input.obs.spectrum.slice(0, 6)],
    s.visitor.material.map(Math.fround),
  );
  assert.deepEqual(
    [...input.alternate.slice(0, 6)],
    s.field[0].material.map(Math.fround),
  );
  s.visitor.active = false;
  const earlier = W.observe(s, brain, b.id);
  assert.deepEqual(earlier.obs.spectrum, input.alternate);
  const record = probe.capture(brain, input);
  const { tests } = probe.replay(brain, record);
  assert(tests.scene.rays > 0);
  assert.equal(tests.scene.rays, tests.repaint.rays);
  s.visitor.active = true;
  W.apply(s, brain, { type: "appearance", index: 1 });
  const changed = W.observe(s, brain, b.id);
  assert.deepEqual(changed.obs.spectrum, input.repaint);
  assert.deepEqual(
    probe.capture(brain, changed).prediction.probabilities,
    tests.repaint.probabilities,
  );
  assert.deepEqual(
    tests.scene.probabilities,
    probe.capture(brain, earlier).prediction.probabilities,
  );
  assert.equal(tests.inherited.variation, 0);
  assert.equal(tests.recall.variation, 0);
  assert(
    !Object.hasOwn(
      probe.replay(brain, probe.capture(brain, earlier)).tests,
      "scene",
    ),
  );
  assert.deepEqual(
    probe.replay(make(policy), record),
    probe.replay(brain, record),
  );
});

test("a one-step file excludes observer metadata and rejects incompatible replays", () => {
  const s = W.create(brain);
  assert.throws(() => W.observe(s, brain, 999));
  const inputs = W.observe(s, brain, 1);
  inputs.id = 501;
  inputs.obs.owner = 501;
  inputs.state.coordinates = [3, 4];
  const record = probe.capture(brain, inputs);
  assert(
    !("id" in record || "coordinates" in record.state || "owner" in record.obs),
  );
  for (const bad of [
    { format: "other" },
    { policy: 197017 },
    { prediction: { ...record.prediction, action: -1 } },
    { prediction: { ...record.prediction, probabilities: [1] } },
    { alternate: [1, 0] },
    { options: { ...record.options, draw: -1 } },
    { state: { ...record.state, pool: [-1, 2, 3, 4] } },
  ])
    assert.throws(() => probe.replay(brain, { ...record, ...bad }));
});

test("recall can be blocked or restored on the same pending contact", () => {
  const input = W.observe(W.create(brain), brain, 1);
  const image = [1, 0, 0, 0, 0, 0];
  input.obs.spectrum = Array(64).fill(image).flat();
  input.obs.lastTouch = image;
  input.obs.feedback = [0, 1];
  const on = probe.replay(brain, probe.capture(brain, input));
  input.options.blockRecall = true;
  const off = probe.replay(brain, probe.capture(brain, input));
  assert.deepEqual(on.factual.probabilities, off.tests.recall.probabilities);
  assert.deepEqual(off.factual.probabilities, on.tests.recall.probabilities);
  assert(on.tests.recall.variation > 0);
  assert.deepEqual(input.state.book, []);
});
