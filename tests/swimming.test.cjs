const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const D = require("../docs/pond-decision.js");
const W = require("../docs/pond-world.js");
const S = require("../docs/swimming.js");
const T = require("../examples/timing.cjs");
const { replay } = require("../examples/swimming.cjs");
const { measure } = require("../tools/swim_trials.cjs");
const wasm = new WebAssembly.Module(
  fs.readFileSync(require.resolve("../docs/vision.wasm")),
);
const pip = require("../docs/brains/197011.json");
const history = require("../docs/brains/swimming/197011.json");

test("all final networks give the original commands and remain isolated from other stages", () => {
  for (const seed of T.controllers) {
    const data = require("../docs/brains/" + seed + ".json");
    const stages = require("../docs/brains/swimming/" + seed + ".json");
    const original = structuredClone(data);
    const start = S.compile(data, stages, 0, wasm),
      final = S.compile(data, stages, 1200, wasm);
    const last = measure(final, 42001);
    assert.deepEqual(last, measure(T.compile(seed), 42001));
    assert.notDeepEqual(measure(start, 42001), last);
    assert.deepEqual(data, original);
  }
});
test("one exact warning, no invisible label, movement or physical aftereffect at release", () => {
  const brain = S.compile(pip, history, 600, wasm);
  const s = S.prepare(brain, 87),
    b = s.bodies[0];
  assert.equal(b.memory.book.length, 1);
  assert.deepEqual(b.memory.book[0].effect, [0, 1]);
  assert.deepEqual([b.energy, b.health, b.speed, b.phi], [0.65, 0.65, 0, 0]);
  const inputs = W.sense(s, b, brain);
  assert.deepEqual(Object.keys(inputs).sort(), [
    "feedback",
    "internal",
    "lastTouch",
    "spectrum",
  ]);
  assert.equal(b.memory.panoramas.some(Boolean), false);
  const clone = structuredClone(s);
  const [a, z] = S.pair(brain, 87, {
    details: true,
    snapshot: (s) => structuredClone(s.bodies[0]),
  });
  for (const row of [a, z]) {
    assert.equal(row.samples.length, row.step + 1);
    assert.equal(row.outcome, "miss");
    assert.deepEqual(row.frames[0].obs, inputs);
  }
  assert.equal(a.samples[0].memory.book.length, 1);
  assert.equal(z.samples[0].memory.book.length, 0);
  const x = a.samples[0],
    y = z.samples[0];
  x.memory.book = [];
  assert.deepEqual(x, y);
  assert.notDeepEqual(a.first, z.first);
  assert.deepEqual(D.run(s, brain, "full").first, a.first);
  assert.deepEqual(s, clone);
});
test("the guided training examples survive a fresh run", () => {
  const rows = replay();
  assert.equal(rows.length, 13);
  assert.deepEqual(
    [0, 6, 11, 12].map((i) => [rows[i].remembers, rows[i].forgets]),
    [
      ["Bitten", "Bitten"],
      ["Escaped", "Escaped"],
      ["Escaped", "Bitten"],
      ["Escaped", "Bitten"],
    ],
  );
});
test("the loader refuses to silently mix training stages or networks", () => {
  assert.throws(() => S.compile(pip, history, 99, wasm));
  assert.throws(() => S.compile(pip, { ...history, seed: 197017 }, 600, wasm));
  const d = structuredClone(history);
  delete d.stages[100]["steer.0.weight"];
  assert.throws(() => S.compile(pip, d, 100, wasm));
});
