const assert = require("node:assert/strict");
const { test } = require("node:test");
const W = require("../docs/flock-world.js"),
  assets = require("../docs/flock-weights.json");
const { test: trial } = require("../examples/flock.cjs");
const step = (s, n) => {
  for (let i = 0; i < n; i++) W.step(s);
  return s;
};

test("the opening distinguishes crowding, alignment, and flocking", () => {
  const together = trial(175104, 1, "both", "see");
  const masked = trial(175104, 1, "both", "mask");
  const hunger = trial(175104, 1, "starve", "see");
  const pursuit = trial(175104, 1, "capture", "see");
  assert.equal(together.together, 96);
  assert.equal(masked.together, 0);
  assert.ok(hunger.close > 80 && hunger.aligned < 10);
  assert.ok(pursuit.aligned > 80 && pursuit.close < 10);
});

test("one sensory intervention leaves a true continuation of the same state", () => {
  const first = step(W.create(assets), 48);
  W.release(first, 0.6, 2.2, 0.1);
  const twin = W.fork(first),
    hidden = W.fork(first, { vision: "mask" });
  assert.deepEqual({ ...hidden, vision: "see" }, first);
  assert.equal(twin.asset, first.asset);
  assert.notEqual(twin.animals[0], first.animals[0]);
  assert.notEqual(twin.access, first.access);
  assert.deepEqual(step(first, 120), step(twin, 120));
  assert.notDeepEqual(step(hidden, 120).animals, first.animals);
  assert.equal(first.animals.filter((b) => b.alive).length, 14);
});

test("the nearest body still blocks a hunter even when no neighbor can be seen", () => {
  const s = W.create(assets);
  s.animals.length = 2;
  const [a, b] = s.animals;
  Object.assign(a, { x: 3.75, y: 2, angle: 0 });
  Object.assign(b, { x: 0.125, y: 2, angle: 0.42 });
  W.release(s, 0.5, 2, 0.01);
  const front = () => W.observe(s, a)[0];
  assert.equal(front().light, 0.22);
  s.vision = "mask";
  assert.equal(front().light, 0);
  assert.deepEqual(front().samples, [1, 0]);
  b.y += 0.32;
  assert.equal(front().light, 0.86);
  assert.deepEqual(
    Object.keys(front()).sort(),
    [
      "u",
      "v",
      "near",
      "light",
      "forward",
      "lateral",
      "present",
      "samples",
    ].sort(),
  );
});

test("false displayed velocities change only motion before the first turn", () => {
  const s = step(W.create(assets), 28);
  const copies = W.fork(s, { vision: "scramble" });
  const [visible, falseMotion] = [
    W.observe(s, s.animals[0]),
    W.observe(copies, copies.animals[0]),
  ];
  const stripped = (rows) => rows.map(({ forward, lateral, ...rest }) => rest);
  assert.notDeepEqual(visible, falseMotion);
  assert.deepEqual(stripped(visible), stripped(falseMotion));
});

test("measurement history cannot steer the swimmer", () => {
  const s = step(W.create(assets), 90);
  const twin = W.fork(s);
  s.heads = [];
  s.latest = {};
  s.history = [false];
  step(s, 10);
  step(twin, 10);
  assert.deepEqual(twin.animals, s.animals);
  const heads = structuredClone(s.animals);
  W.scatter(s);
  s.animals.forEach(({ angle, ...b }, i) => {
    assert.notEqual(heads[i].angle, angle);
    assert.deepEqual({ ...b, angle: heads[i].angle }, heads[i]);
  });
});

test("when mortality is enabled, the same contact can end a life and the floor still changes", () => {
  const s = W.create(assets, { lethal: true });
  const b = s.animals[0];
  W.release(s, b.x, b.y, b.angle);
  W.step(s);
  assert.equal(s.catches, 1);
  assert.equal(s.animals.filter((b) => b.alive).length, 13);
  assert.ok(s.stock.some((n) => n < 1));
  assert.equal(s.cooldown, 6);
});
