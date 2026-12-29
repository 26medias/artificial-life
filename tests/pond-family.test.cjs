const assert = require("node:assert/strict");
const { test } = require("node:test");
const L = require("../docs/pond-lab.js");
const W = require("../docs/pond-world.js");
const { compile, controllers } = require("../examples/timing.cjs");
const { trial } = require("../tools/firstborn.cjs");
const brain = compile(197011);
function until(l, t) {
  while (l.world.tick < t) l.step();
}
function restore(l) {
  const it = L.restoreSteps(l.brain, JSON.parse(JSON.stringify(l.tape())));
  let next;
  do {
    next = it.next();
  } while (!next.done);
  return next.value;
}

test("observing a birth changes no action and the warning goes to just one copy", () => {
  const l = new L.Life(brain);
  const raw = W.create(brain);
  until(l, 1251);
  while (raw.tick < 1251) W.advance(raw, brain);
  assert.deepEqual(l.world, raw);
  assert.equal(l.history.size, 3);
  const first = l.history.get(2);
  const next = l.history.get(3);
  assert.equal(first.parent.id, 1);
  assert.equal(first.born, 614);
  assert.equal(first.firstBite, 912);
  assert.equal(first.contacts, 0);
  assert.equal(first.warning, false);
  assert.equal(next.born, 1251);
  assert.equal(next.parent.id, first.id);
  assert.equal(next.parent.contacts, 2);
  assert.equal(next.parent.warning, true);
  assert.equal(next.contacts, 0);
  assert.deepEqual(next.parent.genes, first.genes);
  assert.notEqual(next.genes, l.world.bodies[2].genes);
  assert.notEqual(next.parent.genes, l.world.bodies[1].genes);
  const before = structuredClone(next);
  const record = l.birthChases.get(3);
  const [empty, warning] = L.birthPair(record, brain, (s) => W.clone(s));
  assert.deepEqual(empty.frames[0], raw);
  const altered = W.clone(raw);
  const parent = altered.bodies[1];
  const entry = parent.memory.book.find((e) => L.matches(e, altered.hunter));
  altered.bodies[2].memory.book.push(structuredClone(entry));
  assert.deepEqual(warning.frames[0], altered);
  assert.deepEqual(l.world, raw);
  assert.deepEqual(record.before, raw);
  assert.equal(empty.start, 0);
  assert.equal(empty.frames.length, 19);
  assert.equal(empty.result.type, "bite");
  assert.equal(empty.result.body, 3);
  assert.equal(warning.frames.length, 24);
  assert.equal(warning.result.type, "miss");
  assert.deepEqual(next, before);
  until(l, 1269);
  assert.deepEqual(l.world, empty.world);
  assert.equal(next.firstBite, 1269);
  assert.equal(next.warning, false);
  assert.equal(l.world.bodies[2].memory.book.length, 0);
  l.step();
  assert.deepEqual(
    W.known(l.world.bodies[2], { material: l.world.coats.hunter }),
    [0, 1],
  );
  assert.equal(next.warning, false);
  assert.equal(first.parent.contacts, 2);
});
test("first births between attacks replay identically including the interval before the charge", () => {
  const l = new L.Life(brain);
  until(l, 614);
  const record = l.birthChases.get(2);
  const [a, b] = L.birthPair(record, brain);
  assert.equal(a.start, 274);
  assert.equal(b.start, a.start);
  assert.equal(a.result.body, 2);
  assert.equal(a.result.type, "bite");
  assert.equal(b.result.type, "miss");
  until(l, a.result.tick);
  assert.deepEqual(l.world, a.world);
  const loaded = restore(l);
  assert.deepEqual(loaded.history, l.history);
  assert.deepEqual(loaded.birthChases, l.birthChases);
  assert.deepEqual(L.birthPair(loaded.birthChases.get(2), brain), [a, b]);
});
test("deaths, births and milestones outlast the event buffer", () => {
  const l = new L.Life(brain);
  until(l, 360 * W.hz);
  assert.equal(l.world.events.length, 64);
  assert.ok(l.world.events[0].tick > 1251);
  assert.equal(l.history.size, 8);
  assert.equal(l.world.births, 7);
  assert.equal(l.world.deaths, 2);
  assert.equal(l.history.get(1).meals, 23);
  assert.deepEqual(l.history.get(1).death, { cause: "age", tick: 3600 });
  assert.equal(l.history.get(3).parent.id, 2);
  assert.equal(l.history.get(3).firstBite, 1269);
  assert.equal(l.history.get(3).bites, 1);
  assert.equal(l.history.get(3).firstMeal, 1334);
  assert.equal(l.history.get(3).parent.warning, true);
  assert.equal(l.history.get(3).warning, false);
  assert.deepEqual(
    [...l.history.values()].filter((t) => !t.death).map((t) => t.id),
    l.world.bodies.map((b) => b.id),
  );
  assert.deepEqual(Object.keys(l.tape()).sort(), [
    "actions",
    "format",
    "policy",
    "seed",
    "tick",
  ]);
});
test("player arrivals are founders. Stings and gifts remain distinct from bites", () => {
  const l = new L.Life(brain);
  const s = l.world;
  const add = (type, b, extra = {}) =>
    assert.ok(l.intervene({ type, x: b.x, y: b.y, ...extra }));
  add("hatch", { x: 1, y: 1 });
  const b = s.bodies[1];
  add("light", b, { sting: true });
  l.step();
  add("light", b);
  l.step();
  assert.equal(l.history.get(2).firstBite, null);
  assert.equal(l.history.get(2).parent, null);
  assert.equal(l.history.get(2).firstMeal, 2);
  assert.equal(l.history.get(2).meals, 1);
  assert.equal(l.birthChases.size, 0);
  while (s.bodies.length < W.cap) add("hatch", { x: 6, y: 3 });
  assert.equal(l.intervene({ type: "hatch", x: 2, y: 3 }), false);
  const loaded = restore(l);
  assert.deepEqual(loaded.history, l.history);
  assert.deepEqual(loaded.world, s);
});
test("all policies are available by name. Actual newborns can benefit, shift the bite or get hurt", () => {
  assert.deepEqual(Object.values(L.policies), controllers);
  for (const [name, n] of Object.entries(L.policies))
    assert.equal(L.policyName(n), name);
  const switched = trial(brain, 47091);
  assert.equal(switched.empty.bite, 2);
  assert.equal(switched.warning.bite, 1);
  const backfire = trial(compile(L.policies.F), 47115);
  assert.equal(backfire.empty.bite, 0);
  assert.equal(backfire.warning.bite, 2);
});
