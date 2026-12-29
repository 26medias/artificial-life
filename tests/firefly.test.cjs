"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const W = require("../docs/pond-world.js");
const L = require("../docs/pond-lab.js");
const F = require("../docs/firefly-world.js");
const { compile } = require("../examples/timing.cjs");
const brain = compile(197011);
function active(sting) {
  const l = new L.Life(brain);
  l.intervene({ type: "weather", on: false });
  const b = l.world.bodies[0];
  l.intervene({ type: "light", x: b.x + 0.33, y: b.y, sting });
  return l;
}
function restore(l) {
  const steps = L.restoreSteps(brain, JSON.parse(JSON.stringify(l.tape())));
  let next;
  do {
    next = steps.next();
  } while (!next.done);
  return next.value;
}
test("the light's effect cannot be read before contact and survives save and restore", () => {
  const a = active(false),
    b = active(true);
  const p = a.world.bodies[0],
    q = b.world.bodies[0];
  assert.deepEqual(W.sense(a.world, p, brain), W.sense(b.world, q, brain));
  assert.deepEqual(W.decide(a.world, p, brain), W.decide(b.world, q, brain));
  assert.deepEqual(p.memory.book, []);
  a.step();
  b.step();
  assert.equal(a.world.events.at(-1).type, "gift");
  assert.equal(b.world.events.at(-1).type, "sting");
  assert.equal(q.health, 0.64);
  assert.ok(p.energy > q.energy);
  assert.deepEqual(p.memory, q.memory);
  a.step();
  b.step();
  const visitor = { material: b.world.coats.light };
  assert.deepEqual(W.known(p, visitor), [1, 0]);
  assert.deepEqual(W.known(q, visitor), [0, 1]);
  assert.deepEqual(restore(b).world, b.world);
  assert.deepEqual(restore(a).world, a.world);
  assert.equal(b.tape().actions[1].sting, true);
  assert.equal("sting" in a.tape().actions[1], false);
  assert.throws(() => b.intervene({ type: "light", x: 0, y: 0, sting: "yes" }));
  assert.throws(() =>
    b.intervene({ type: "light", x: NaN, y: 0, sting: false }),
  );
});
test("a light can change its effect and a dangerous contact is distinct from a bite", () => {
  const l = active(true),
    s = l.world,
    b = s.bodies[0],
    coords = { x: b.x, y: b.y };
  l.intervene({ type: "light", ...coords });
  l.step();
  l.step();
  assert.deepEqual(W.known(b, { material: s.coats.light }), [1, 0]);
  for (let i = 0; i < 3; i++) {
    l.intervene({ type: "light", x: b.x, y: b.y, sting: true });
    l.step();
    l.step();
    if (i < 2)
      assert.deepEqual(W.known(b, { material: s.coats.light }), [0, 1]);
  }
  assert.equal(s.bodies.length, 0);
  assert.equal(s.events.at(-1).cause, "sting");
  assert.equal(s.events.filter((e) => e.type === "bite").length, 0);
  assert.deepEqual(restore(l).world, s);
});
test("the comparison begins with matched sensors and reserves and keeps histories private", () => {
  const a = F.prepare(brain, 87, "food"),
    b = F.prepare(brain, 87, "sting");
  const saved = W.clone(b);
  for (const initial of [a, b]) {
    assert.equal(initial.bodies[0].memory.book.length, 1);
    assert.equal(initial.bodies[0].energy, 0.65);
    assert.equal(initial.bodies[0].health, 0.65);
    assert.deepEqual(initial.bodies[0].feedback, [0, 0]);
    assert.equal(initial.bodies[0].age, 0);
  }
  for (const energy of F.levels)
    for (const mode of F.modes) {
      const x = F.start(a, { mode, energy }),
        y = F.start(b, { mode, energy });
      assert.deepEqual(
        W.sense(x, x.bodies[0], brain),
        W.sense(y, y.bodies[0], brain),
      );
      const cosine = x.light.material.reduce(
        (v, w, j) => v + w * y.coats.light[j],
        0,
      );
      assert.ok(Math.abs(cosine - (mode === "new" ? 0 : 1)) < 1e-7);
      const result = F.run(b, brain, { mode, energy });
      assert.equal(result.steps === 48 || result.contact, true);
    }
  assert.deepEqual(b, saved);
});
test("Pip responds to history differently at the two tested energy levels", () => {
  const a = F.prepare(brain, 87, "food"),
    b = F.prepare(brain, 87, "sting");
  const trial = (p, energy, mode) => F.run(p, brain, { energy, mode });
  assert.equal(trial(a, 65).contact, true);
  assert.equal(trial(b, 65).contact, false);
  assert.ok(trial(b, 65).progress < 0);
  assert.ok(trial(b, 22).progress > 0);
  assert.equal(trial(b, 22).contact, true);
  assert.equal(trial(b, 22, "new").contact, true);
  assert.equal(trial(a, 65, "hidden").contact, false);
  assert.equal(trial(b, 65, "hidden").contact, false);
  assert.throws(() => F.start(a, { energy: NaN }));
  assert.throws(() => F.start(a, { mode: "unknown" }));
});
