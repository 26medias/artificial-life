const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { createHash } = require("node:crypto");
const { resolve } = require("node:path");
const { compile } = require("../docs/creature-brain.js");
const eye = require("../docs/surface-eye.js");
const example = require("../examples/visitor.cjs");
const read = (file) => readFileSync(resolve(__dirname, "..", file));
const wasm = new WebAssembly.Module(read("docs/vision.wasm"));
const palette = (i) => Array.from({ length: 6 }, (_, j) => +(j === i));
const first = require("../docs/brains/197011.json");
const brain = compile(first, wasm);
function frame(i = 0) {
  return {
    spectrum: Array.from({ length: 384 }, (_, j) => Math.sin(i + 0.15 * j)),
    internal: [0.5, 0.5],
    lastTouch: palette(i % 6),
    feedback: [1, i % 2],
  };
}

test("eight inference files refer to the published checkpoints and both paths agree", () => {
  for (const seed of [
    197011, 197017, 197029, 197037, 197049, 197061, 197071, 197079,
  ]) {
    const data = JSON.parse(read("docs/brains/" + seed + ".json"));
    assert.equal(data.seed, seed);
    for (const name of [
      "buffered-" + seed + ".json.gz",
      "history-" + (seed - 38000) + ".json.gz",
    ]) {
      const series = name.startsWith("buffered") ? "risk" : "looming";
      assert.equal(
        createHash("sha256")
          .update(read("results/" + series + "/policies/" + name))
          .digest("hex"),
        data.sources[name],
      );
    }
    const a = compile(data),
      b = compile(data, wasm);
    let state = a.initial();
    for (let t = 0; t < 6; t++) {
      const input = frame(t),
        opts = {
          draw: 0.41,
          connections: Array(18).fill(0.3),
          diagnostics: true,
        };
      const x = a.step(state, input, opts),
        y = b.step(state, input, opts);
      assert.deepEqual(x, y);
      assert.equal(x.action >= 0 && x.action <= 8, true);
      assert(Math.abs(x.probabilities.reduce((s, p) => s + p) - 1) < 1e-12);
      state = a.validate(x.state);
    }
  }
});

test("touch records stay private, can be recalled and can be contradicted", () => {
  const initial = brain.initial();
  const obs = frame(0);
  obs.spectrum = Array(64).fill(obs.lastTouch).flat();
  const first = brain.step(initial, obs, { draw: 0.75 });
  assert.deepEqual(initial, brain.initial());
  assert.equal(first.state.book.length, 1);
  obs.feedback = [0, 1];
  const next = brain.step(first.state, obs, { draw: 0.75, diagnostics: true });
  assert.deepEqual(first.state.book[0].effect, [1, 0]);
  assert.deepEqual(next.state.book[0].effect, [0, 1]);
  assert.equal(next.state.book.length, 1);
  assert(Math.abs(next.records[1] - 1 / 1.1) < 1e-6);
  const blocked = brain.step(first.state, obs, {
    draw: 0.75,
    blockRecall: true,
    diagnostics: true,
  });
  assert(blocked.records.every((x) => x === 0));
  assert.deepEqual(next.state.book, blocked.state.book);
  assert.deepEqual(
    next,
    brain.step(JSON.parse(JSON.stringify(first.state)), obs, {
      draw: 0.75,
      diagnostics: true,
    }),
  );
});

test("no optical path discloses the role, future or hidden body", () => {
  const body = { x: 0, y: 0, r: 0.085, material: palette(0) };
  const front = { x: 0.5, y: 0, r: 0.18, material: palette(1), label: "user" };
  const hidden = { ...front, x: 1, r: 0.09, material: palette(2) };
  const sense = (objects) => eye.sense(body, objects, brain.axes);
  const seen = sense([body, front, hidden]);
  const depths = Array(64).fill(0);
  assert.deepEqual(
    seen,
    eye.sense(body, [front, hidden], brain.axes, { depths }),
  );
  assert(Math.abs(depths[0] - 0.32) < 1e-7);
  assert.equal(depths[32], 2.2);
  assert.deepEqual(seen, sense([{ ...front, label: "danger", vx: 0.4 }]));
  assert.deepEqual(Array.from(seen.slice(0, 6)), palette(1));
  assert.deepEqual(
    sense([{ ...front, material: palette(-1) }, hidden]),
    sense([]),
  );
  assert.deepEqual(
    sense([{ ...front, active: false }, hidden]),
    sense([hidden]),
  );
  assert.deepEqual(sense([{ ...front, x: 3 }]), sense([]));
  assert.deepEqual(
    eye.sense(body, [{ ...front, x: 5.7 }], brain.axes, { side: 5.2 }),
    seen,
  );
  assert.throws(() => eye.sense(body, [front], brain.axes, { side: 4 }));
});

test("swept contacts include intervening hits and periodic crossings", () => {
  const a = { x: 0, y: 0, r: 0.1, vx: 0, vy: 0 };
  const b = { ...a, x: 1, vx: -2 };
  assert(Math.abs(eye.entry(a, b) - 0.4) < 1e-12);
  assert.equal(eye.entry(a, { ...b, y: 0.201 }), Infinity);
  assert.equal(eye.entry(a, { ...b, x: 0.1 }), 0);
  assert.equal(eye.entry(a, { ...b, x: -0.5 }), Infinity);
  assert(Math.abs(eye.entry(a, { ...b, x: 4.7, vx: 0.5 }, 5.2) - 0.6) < 1e-12);
  assert.throws(() => eye.entry(a, b, 3));
});

test("external host example can branch a history and experience affects the return", () => {
  const meal = example.visit([1, 0]),
    injury = example.visit([0, 1]);
  assert.deepEqual(example.visit([1, 0]), meal);
  assert.notDeepEqual(meal.path, injury.path);
  assert.notDeepEqual(meal.path, example.visit([1, 0], palette(1)).path);
});

test("bad states and invalid inputs are rejected before reuse", () => {
  assert.throws(() => compile({ ...first, weights: {} }));
  assert.throws(() =>
    brain.validate({ ...brain.initial(), pool: [2, 1, 1, 1] }),
  );
  assert.throws(() =>
    brain.step(brain.initial(), { ...frame(), spectrum: [NaN] }),
  );
  assert.throws(() =>
    brain.step(brain.initial(), frame(), { connections: [1, 1, 1] }),
  );
  assert.throws(() => brain.step(brain.initial(), frame(), { draw: 1 }));
  const dark = frame();
  dark.spectrum = Array(384).fill(0);
  dark.feedback = [0, 0];
  const x = brain.step(brain.initial(), dark, { diagnostics: true });
  assert(x.attention.every((v) => v === 0));
  assert(x.glandAttention.every((v) => v === 0));
});
