"use strict";
const assert = require("node:assert/strict");
const { test } = require("node:test");
const S = require("../docs/pond-sight.js");
const W = require("../docs/pond-world.js");
const L = require("../docs/pond-lab.js");
const T = require("../examples/timing.cjs");
const brain = T.compile(197011);

test("a preview is the next decision, even on arrivals and after a meal", () => {
  const l = new L.Life(brain),
    s = l.world;
  for (let i = 0; i <= 215; i++) {
    if (![0, 41, 42, 71, 72, 89, 90, 91, 119, 191, 192, 203, 204].includes(i)) {
      l.step();
      continue;
    }
    const copy = W.clone(s),
      save = l.tape(),
      next = S.upcoming(s, brain),
      before = W.clone(next);
    const r = S.inspect(next, 1, brain);
    assert.deepEqual(r.view.obs, W.sense(next, next.bodies[0], brain));
    assert.deepEqual(Object.keys(r.view.obs).sort(), [
      "feedback",
      "internal",
      "lastTouch",
      "spectrum",
    ]);
    assert.deepEqual(next, before);
    assert.deepEqual(s, copy);
    assert.deepEqual(l.tape(), save);
    l.step();
    assert.deepEqual(s.bodies[0].memory, r.view.reply.state);
    assert.equal(s.bodies[0].phi, r.view.heading);
    assert.equal(s.bodies[0].speed, r.view.speed);
    assert.deepEqual(W.resolve(next, brain), s);
  }
});
test("Moss can completely block the biter or move aside without changing the biter rays", () => {
  const scene = S.encounter(brain),
    inputs = W.clone(scene);
  const sample = (i) => S.inspect(S.place(scene, i), 1, brain, scene.key);
  const dark = sample(0),
    near = sample(4),
    wide = sample(12);
  assert.equal(dark.item.raw, 0);
  assert.equal(dark.sameImage, true);
  assert.deepEqual(dark.view.reply, dark.without.reply);
  assert.deepEqual(near.item.indices, [0, 62, 63]);
  assert.deepEqual(near.item.indices, wide.item.indices);
  for (const i of near.item.indices)
    assert.deepEqual(
      near.view.obs.spectrum.slice(6 * i, 6 * i + 6),
      wide.view.obs.spectrum.slice(6 * i, 6 * i + 6),
    );
  assert.deepEqual(near.body, wide.body);
  assert.equal(Math.round(near.item.weight * 100), 4);
  assert.equal(Math.round(wide.item.weight * 100), 67);
  assert.ok(near.toward > 0.6 && wide.toward < -0.25);
  assert.deepEqual(scene, inputs);
  assert.throws(() => S.place(scene, NaN));
  assert.throws(() => S.place(scene, 16));
});
test("removing a foreground surface reveals the one behind it and can reverse adaptation", () => {
  const s = W.create(brain),
    b = s.bodies[0],
    f = s.fruit[0];
  Object.assign(b, { x: 2, y: 2.4 });
  Object.assign(f, { x: 5, y: 2.4 });
  W.apply(s, brain, { type: "hatch", x: 3.5, y: 2.4 });
  const other = s.bodies[1];
  b.neutral = [{ key: other.material.slice(), n: 2 }];
  const r = S.inspect(s, 1, brain, "body-" + other.id);
  assert.ok(r.item.raw > 0);
  assert.equal(r.item.indices.length, 0);
  assert.equal(r.sameImage, false);
  assert.ok(r.without.rays.some((ray) => ray.source === f && ray.lit));
  assert.equal(r.view.rays.filter((ray) => ray.source === f).length, 0);
  assert.deepEqual(
    S.inspect(s, 1, brain, "fruit-" + f.id).view.obs,
    r.view.obs,
  );
  assert.throws(() => S.inspect(s, 1, brain, "fruit-900"));
});
test("the trace identifies individual surfaces even if they return the same light", () => {
  const s = W.create(brain);
  const b = s.bodies[0],
    fruit = s.fruit[0];
  W.apply(s, brain, { type: "fruit", x: 1.9, y: 0.9 });
  const q = S.inspect(s, 1, brain);
  assert.equal(q.surfaces.length, 2);
  assert.notEqual(q.surfaces[0].key, q.surfaces[1].key);
  for (const row of q.surfaces) {
    assert.ok(row.indices.length);
    for (const j of row.indices) assert.equal(q.view.rays[j].source, row.p);
  }
  s.fruit = [];
  const empty = S.inspect(s, 1, brain);
  assert.equal(empty.item, null);
  assert.equal(empty.view.rays.length, 64);
  assert.equal(
    empty.view.rays.some((r) => r.source !== null),
    false,
  );
  assert.equal(fruit.material.length, 6);
});
test("no object identity or host data in a different swimmer's inputs", () => {
  const s = W.create(brain);
  W.apply(s, brain, { type: "hatch", x: 3, y: 3 });
  s.recall = false;
  const calls = [];
  const testBrain = {
    ...brain,
    step(state, obs, opts) {
      calls.push({ state, obs, opts });
      return brain.step(state, obs, opts);
    },
  };
  const a = S.inspect(s, 2, testBrain);
  assert.equal(calls.length, 2);
  for (const { state, obs, opts } of calls) {
    assert.equal(state, s.bodies[1].memory);
    assert.deepEqual(opts, { blockRecall: true });
    assert.deepEqual(Object.keys(obs).sort(), [
      "feedback",
      "internal",
      "lastTouch",
      "spectrum",
    ]);
  }
  assert.deepEqual(a.view.reply.state, W.decide(s, s.bodies[1], brain).memory);
  assert.throws(() => S.inspect(s, 3, brain));
});
