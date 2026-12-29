const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const W = require("../docs/living-world.js");
const brain = require("../docs/creature-brain.js").compile(
  require("../docs/brains/197011.json"),
  new WebAssembly.Module(readFileSync(require.resolve("../docs/vision.wasm"))),
);
const edit = (s, type, fields = {}) => W.apply(s, brain, { type, ...fields });

test("a fork follows the original until an intervention, then saves and retries exactly", () => {
  const p = W.begin(brain);
  for (let t = 0; t < 10; t++) W.tick(p, brain);
  W.fork(p);
  assert.throws(() => W.fork(p));
  for (let t = 0; t < 3; t++) W.tick(p, brain);
  assert.deepEqual(p.current, p.control);
  const before = structuredClone(p.control);
  edit(p.current, "reversed", { on: true });
  edit(p.current, "plant", { x: 1.1, y: 2.1 });
  assert.deepEqual(before, p.control);
  const saved = W.restore(JSON.stringify(p), brain);
  for (let t = 0; t < 5; t++) {
    W.tick(p, brain);
    W.tick(saved, brain);
  }
  assert.deepEqual(p, saved);
  assert.notDeepEqual(p.current, p.control);
  W.finish(p, "retry");
  assert.deepEqual(p.current, p.origin);
  assert.equal(p.current.tick, 10);
  for (let t = 0; t < 8; t++) W.tick(p, brain);
  assert.deepEqual(p.control, saved.control);
  const original = p.control;
  W.finish(p, "control");
  assert.equal(p.control, null);
  assert.equal(p.origin, null);
  assert.deepEqual(p.current, original);
});

test("every accepted birth inherits only genes, charges its parent and starts empty", () => {
  const s = W.create(brain, 31415);
  let observed = 0,
    mutations = 0,
    markers = 0;
  for (let t = 0; t < 42; t++) {
    const prior = new Map(
      s.bodies.filter(Boolean).map((b) => [b.id, { ...b }]),
    );
    W.advance(s, brain);
    const living = s.bodies.filter(Boolean);
    const children = living.filter((b) => !prior.has(b.id));
    const paid = children.map((x) => x.parent);
    assert.equal(new Set(paid).size, children.length);
    for (const b of living) {
      if (!prior.has(b.id)) {
        const parent = prior.get(b.parent);
        assert.equal(b.generation, parent.generation + 1);
        assert.equal(b.family, parent.family);
        assert.equal(b.energy, 12);
        assert.equal(b.age, 0);
        assert.deepEqual(b.memory, brain.initial());
        assert.deepEqual(b.feedback, [0, 0]);
        assert.equal(
          b.changes,
          b.connections.filter((x, i) => x !== parent.connections[i]).length,
        );
        observed++;
        mutations += b.changes;
        markers += b.marker.filter((x, i) => x !== parent.marker[i]).length;
      } else {
        const old = prior.get(b.id);
        assert.equal(
          b.energy,
          Math.min(24, old.energy - 1 + 14 * b.feedback[0]) -
            12 * Number(paid.includes(b.id)),
        );
        assert.equal(
          b.integrity,
          Math.min(28, old.integrity + 1 - 18 * b.feedback[1]),
        );
        assert.deepEqual(b.connections, old.connections);
      }
    }
    W.validate(s, brain);
  }
  assert(observed > 0 && markers > 0 && mutations > 0);
  assert.equal(s.counts.births, observed);
  assert.equal(s.counts.mutations, mutations);
});

test("visitor consequences are hidden until collision and pulse only once while touching", () => {
  const initial = W.create(brain, 73);
  initial.supply = 0;
  initial.field.forEach((p) => (p.active = false));
  initial.bodies = initial.bodies.map((b, i) => (i === 0 ? b : null));
  const subject = initial.bodies[0];
  edit(initial, "visitor", { on: true });
  Object.assign(initial.visitor, { x: subject.x, y: subject.y });
  const harm = structuredClone(initial);
  edit(harm, "mode", { mode: "injury" });
  W.advance(initial, brain);
  W.advance(harm, brain);
  const a = initial.bodies[0],
    b = harm.bodies[0];
  assert.deepEqual(a.memory, b.memory);
  assert.equal(a.lastAction, b.lastAction);
  assert.deepEqual(a.feedback, [1, 0]);
  assert.deepEqual(b.feedback, [0, 1]);
  assert.equal(a.energy, 24);
  assert.equal(b.energy, 15);
  assert.equal(b.integrity, 11);
  assert.equal(harm.visitor.ready, false);
  W.advance(initial, brain);
  W.advance(harm, brain);
  assert.deepEqual(a.memory.book[0].effect, [1, 0]);
  assert.deepEqual(b.memory.book[0].effect, [0, 1]);
  assert.equal(harm.counts.guestInjuries, 1);
  assert.deepEqual(b.feedback, [0, 0]);
});

test("supplies are exclusive even for coincident bodies and need time to replenish", () => {
  const s = W.create(brain, 82);
  edit(s, "supply", { level: 0 });
  s.field.forEach((p) => (p.active = false));
  const p = s.field[0];
  p.active = true;
  for (const b of s.bodies.filter(Boolean))
    Object.assign(b, { x: p.x, y: p.y });
  W.advance(s, brain);
  assert.equal(s.counts.meals, 1);
  assert.equal(p.active, false);
  W.advance(s, brain);
  assert.equal(s.counts.meals, 1);
  for (let i = 2; i < 42; i++) W.advance(s, brain);
  assert.equal(W.census(s).living, 0);
  edit(s, "introduce", { x: 1, y: 2 });
  assert.equal(W.census(s).living, 1);
  W.validate(s, brain);
});

test("mutation and memory switches have separate effects and markers cannot steer", () => {
  const a = W.create(brain),
    b = structuredClone(a);
  edit(a, "mutation", { on: false });
  edit(b, "mutation", { on: false });
  for (const agent of b.bodies.filter(Boolean)) agent.marker.fill(1.3);
  for (let t = 0; t < 15; t++) {
    W.advance(a, brain);
    W.advance(b, brain);
    assert.deepEqual(W.census(a), W.census(b));
    assert.deepEqual(
      a.bodies.map((x) => x?.lastAction),
      b.bodies.map((x) => x?.lastAction),
    );
  }
  assert(a.counts.births > 0);
  assert.equal(a.counts.mutations, 0);
  const books = a.bodies.map((x) => x?.memory.book);
  edit(a, "recall", { on: false });
  assert.deepEqual(
    a.bodies.map((x) => x?.memory.book),
    books,
  );
});

test("invalid saves, edits and mismatched model IDs fail before play", () => {
  const p = W.begin(brain);
  W.fork(p);
  const saved = JSON.stringify(p);
  for (const change of [
    (x) => x.current.field.pop(),
    (x) => x.origin.seed++,
    (x) => x.control.tick++,
    (x) => (x.current.bodies[0].connections[0] = 2),
    (x) => (x.current.bodies[0].memory.book = [{ key: 0 }]),
    (x) => (x.current.history[0].living = 100),
    (x) => x.current.policy++,
    (x) => (x.current.visitor.to = { x: -1, y: 2 }),
  ]) {
    const bad = JSON.parse(saved);
    change(bad);
    assert.throws(() => W.restore(JSON.stringify(bad), brain));
  }
  assert.throws(() => W.restore("no", brain));
  assert.throws(() => edit(p.current, "plant", { x: NaN, y: 0 }));
  assert.throws(() => edit(p.current, "supply", { level: 8 }));
  assert.throws(() => edit(p.current, "bogus"));
  assert.equal(JSON.stringify(p), saved);
});

test("Mica's replay follows actual births and the living census in all four worlds", () => {
  const saved = require("../docs/family-tree.json");
  const { trace } = require("../examples/family-tree.cjs");
  assert.deepEqual(trace(), saved);
  for (const [key, record] of Object.entries(saved.traces)) {
    const { alive, family, tree } = record;
    assert.equal(family.length, saved.end + 1);
    assert.equal(alive.length, family.length);
    assert.equal(new Set(tree.map((n) => n.id)).size, tree.length);
    for (let step = 0; step <= saved.end; step++) {
      const members = tree.filter(
        (n) => n.birth <= step && (!n.death || n.death > step),
      );
      assert.equal(members.length, family[step]);
      assert.ok(family[step] <= alive[step]);
      if (step <= saved.split) {
        assert.equal(family[step], saved.traces.leave.family[step]);
        assert.equal(alive[step], saved.traces.leave.alive[step]);
      }
      for (const child of members.filter((n) => n.parent && n.birth === step)) {
        assert.ok(members.some((n) => n.id === child.parent));
      }
    }
    assert.equal(family.at(-1), key === "rich" ? 7 : 0);
  }
});
