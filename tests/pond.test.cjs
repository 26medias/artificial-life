const assert = require("node:assert/strict");
const { test } = require("node:test");
const { readFileSync } = require("node:fs");
const W = require("../docs/pond-world.js");
const L = require("../docs/pond-lab.js");
const brain = require("../docs/creature-brain.js").compile(
  require("../docs/brains/197011.json"),
  new WebAssembly.Module(readFileSync(require.resolve("../docs/vision.wasm"))),
);
const until = (session, t) => {
  while (session.world.tick < t) session.step();
};
function restore(tape) {
  const iter = L.restoreSteps(brain, JSON.parse(JSON.stringify(tape)));
  let out;
  do {
    out = iter.next();
  } while (!out.done);
  return out.value;
}
test("the first journey actually closes the distance to a meal and records it on contact", () => {
  const l = new L.Life(brain),
    s = l.world,
    b = s.bodies[0],
    p = s.fruit[0];
  const d = W.distance(b, p);
  let path = 0;
  while (!b.meals && s.tick < 5 * W.hz) {
    const prior = { ...b };
    assert.deepEqual(b.memory.book, []);
    l.step();
    path += W.distance(prior, b);
    assert.ok(W.distance(b, p) < W.distance(prior, p));
  }
  assert.equal(b.meals, 1);
  assert.ok((d - W.distance(b, p)) / path > 0.98);
  assert.equal(s.fruit.length, 0);
  assert.deepEqual(b.feedback, [1, 0]);
  assert.ok(b.energy > 0.38);
  l.step();
  assert.deepEqual(W.known(b, p), [1, 0]);
});
test("no coordinates, labels, names or optical access through an occluder", () => {
  const s = W.create(brain),
    b = s.bodies[0],
    p = s.fruit[0];
  const close = { x: b.x + 0.6, y: b.y, r: 0.28, material: [0, 0, 0, 0, 0, 0] };
  const v = { ...p, x: b.x + 1.6, y: b.y };
  const dark = W.sense(s, b, brain, [b, close, v]);
  assert.deepEqual(Object.keys(dark).sort(), [
    "feedback",
    "internal",
    "lastTouch",
    "spectrum",
  ]);
  assert.equal(dark.spectrum.length, 384);
  assert.ok(!dark.spectrum.some(Boolean));
  const plain = W.decide(s, b, brain, [b, v]);
  assert.deepEqual(
    plain,
    W.decide(s, b, brain, [
      b,
      { ...v, id: 931, type: "hunter", source: "injury", state: "rush" },
    ]),
  );
  assert.ok(W.sense(s, b, brain, [b, v]).spectrum.some(Boolean));
  // Recover exactly the original direction in a horizontally mirrored scene.
  const other = W.decide(s, b, brain, [b, { ...v, x: b.x - 1.6 }]);
  assert.ok(plain.x > 0.3 && other.x < -0.3);
  assert.deepEqual(b.memory, brain.initial());
});
test("the second strike is replayed, and only the surface record of the bite is removed", () => {
  const l = new L.Life(brain);
  until(l, 250);
  const event = l.forBody(1);
  const before = structuredClone(event);
  assert.equal(event.result.type, "miss");
  assert.equal(event.before.bodies[0].wounds, 1);
  const [retained, erased] = L.compare(event, brain, (s) => structuredClone(s));
  assert.deepEqual(retained.result, event.result);
  assert.equal(erased.result.type, "bite");
  const a = retained.frames[0],
    b = erased.frames[0];
  assert.deepEqual(event, before);
  assert.equal(a.bodies[0].memory.book.length, 2);
  a.bodies[0].memory.book = a.bodies[0].memory.book.filter(
    (e) => e.effect[1] === 0,
  );
  assert.deepEqual(a, b);
  assert.deepEqual(b.bodies[0].memory.book[0].effect, [1, 0]);
  const next = L.compare(event, brain, undefined, { x: 1.5, y: 2.5 });
  assert.notDeepEqual(next[0].world.bodies[0], retained.world.bodies[0]);
  assert.deepEqual(event, before);
});
test("manual interventions, a later edit during the attack, and a restored replay agree", () => {
  const l = new L.Life(brain, 33);
  until(l, 130);
  l.intervene({ type: "weather", on: false });
  l.intervene({ type: "hunter", x: 1.2, y: 1.2 });
  until(l, 134);
  l.intervene({ type: "fruit", x: 1, y: 3 });
  l.intervene({ type: "light", x: 5, y: 1 });
  until(l, 180);
  l.intervene({ type: "dark" });
  const again = restore(l.tape());
  assert.deepEqual(l.world, again.world);
  assert.deepEqual(l.encounters, again.encounters);
  const record = again.forBody(1);
  assert.equal(record.actions.length, 2);
  const [a, b] = L.compare(record, brain);
  assert.deepEqual(a.result, record.result);
  assert.equal(a.frames.length, b.frames.length);
  assert.throws(() => restore({ ...l.tape(), tick: -12 }));
  assert.throws(() => restore({ ...l.tape(), policy: 1 }));
  assert.throws(() =>
    restore({ ...l.tape(), actions: [{ tick: 0, type: "unknown" }] }),
  );
  assert.throws(() => l.intervene({ type: "fruit", x: NaN, y: 2 }));
});
test("a firefly only teaches on touch and its memory is private", () => {
  const l = new L.Life(brain),
    s = l.world;
  l.intervene({ type: "weather", on: false });
  const b = s.bodies[0];
  l.intervene({ type: "light", x: b.x, y: b.y });
  const glow = s.light;
  l.step();
  assert.equal(s.light, null);
  assert.equal(b.help, 1);
  assert.equal(W.known(b, glow), null);
  l.step();
  assert.deepEqual(W.known(b, glow), [1, 0]);
  l.intervene({ type: "hatch", x: b.x + 0.85, y: b.y });
  const newcomer = s.bodies.at(-1);
  assert.equal(W.known(newcomer, glow), null);
  assert.notEqual(newcomer.memory, b.memory);
});
test("the child spends the parent's energy and inherits only swimming traits", () => {
  const l = new L.Life(brain),
    s = l.world;
  until(l, 34 * W.hz);
  const b = s.bodies[0];
  let atStart;
  while (s.tick < 90 * W.hz && !s.births) {
    atStart = b.energy;
    l.step();
  }
  assert.equal(s.births, 1);
  const next = s.bodies.at(-1);
  assert.equal(next.parent, b.id);
  assert.equal(next.generation, b.generation + 1);
  assert.equal(b.children, 1);
  for (let i = 0; i < b.genes.length; i++)
    assert.ok(Math.abs(next.genes[i] - b.genes[i]) <= 0.065);
  assert.ok(atStart + 0.225 - b.energy >= 0.39 - 1e-5);
  assert.ok(b.memory.book.length > 0);
  assert.deepEqual(next.memory, brain.initial());
  assert.deepEqual(next.neutral, []);
  assert.equal(next.meals, 0);
});
test("body contact triggers habituation but a neutral surface still occludes a farther object", () => {
  const l = new L.Life(brain),
    s = l.world;
  const b = s.bodies[0];
  s.fruit = [];
  l.intervene({ type: "hatch", x: b.x + 0.01, y: b.y });
  for (let t = 0; t < 3; t++) {
    s.bodies[1].x = b.x + 0.01;
    s.bodies[1].y = b.y;
    l.step();
  }
  assert.equal(b.neutral[0].n, 3);
  assert.deepEqual(b.memory.book, []);
  const q = { ...s.bodies[1], x: b.x + 0.5, y: b.y };
  const behind = { x: b.x + 1, y: b.y, r: 0.125, material: s.coats.fruit };
  assert.ok(W.retina(b, brain, [q, behind]).some(Boolean));
  assert.ok(!W.sense(s, b, brain, [q, behind]).spectrum.some(Boolean));
  assert.ok(W.sense(s, b, brain, [behind]).spectrum.some(Boolean));
});
