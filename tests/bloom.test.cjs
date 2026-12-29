"use strict";
const assert = require("node:assert/strict");
const test = require("node:test");
const engine = require("../docs/bloom-world.js");
const Feeding = require("../docs/feeding-brain.js");
const weights = require("../docs/feeding-brain.json");
const brain = Feeding.compile(weights);
const data = require("../docs/bloom-data.json"),
  world = engine.load(data);

test("neither supply nor safety reaches the network before contact", () => {
  const s = engine.start(world, brain);
  const changed = { ...world, harmless: world.harmless.map((x) => 1 - x) };
  const depleted = { ...s, stock: Array(64).fill(0.1) };
  const seen = engine.observe(world, s);
  assert.deepEqual(Object.keys(seen).sort(), ["feedback", "internal", "sites"]);
  assert.deepEqual(seen, engine.observe(changed, depleted));
  const start = structuredClone(s);
  const a = engine.step(world, brain, s),
    b = engine.step(changed, brain, depleted);
  assert.deepEqual(a.state, b.state);
  assert.deepEqual(a.probabilities, b.probabilities);
  assert.deepEqual(s, start);
});

test("newborns are independent and the policy can share weights across tip counts", () => {
  for (const n of [1, 2, 4, 7]) {
    const state = brain.initial(),
      other = brain.initial(),
      o = engine.observe(world, engine.start(world, brain));
    const result = brain.step(
      state,
      { ...o, sites: Array.from({ length: n }, (_, i) => o.sites[i % 4]) },
      0.3,
    );
    assert.equal(result.probabilities.length, n + 1);
    assert.ok(
      Math.abs(result.probabilities.reduce((x, y) => x + y, 0) - 1) < 1e-6,
    );
    assert.deepEqual(state, other);
    assert.equal(
      brain.validate(JSON.parse(JSON.stringify(result.state))).history.length,
      75,
    );
    state.history[0] = 1;
    assert.equal(other.history[0], 0);
  }
});

test("the same first command moves just one body and changes future readings", () => {
  const a = engine.run(world, brain),
    b = engine.run(world, brain, { walk: true });
  for (let t = 0; t <= 3; t++) {
    for (const k of [
      "action",
      "probabilities",
      "levels",
      "recall",
      "after",
      "sites",
      "received",
      "damage",
      "state",
    ])
      assert.deepEqual(a[t][k], b[t][k]);
  }
  assert.deepEqual(a[3].before.position, a[3].next.position);
  assert.deepEqual(b[3].contact, b[3].next.position);
  assert.notDeepEqual(a[4].sites, b[4].sites);
  assert.equal(a[4].received, 1.25);
  assert.ok(Math.abs(a[4].probabilities[4] - 0.9775) < 0.0001);
  assert.deepEqual(a.at(-1).after, [0, 12]);
  assert.equal(a.length, 14);
  assert.equal(b.length, 48);
  assert.equal(b.at(-1).alive, true);
  assert.equal(b[4].damage, 5);
  assert.equal(b[11].received, 2.1875);
  const other = engine.load(data, 1);
  assert.equal(engine.run(other, brain).at(-1).alive, true);
  assert.equal(engine.run(other, brain, { walk: true }).length, 12);
});

test("one changed read can help or hurt. Writes stay intact and the old life survives the edit", () => {
  const a = engine.run(world, brain),
    before = structuredClone(a);
  const b = engine.branch(world, brain, a, 4);
  assert.deepEqual(a.slice(0, 4), b.slice(0, 4));
  assert.deepEqual(a[4].sites, b[4].sites);
  assert.deepEqual(a[4].state.book, b[4].state.book);
  assert.equal(b[4].action, 2);
  assert.ok(Math.abs(b[4].probabilities[4] - 0.0756) < 0.0001);
  assert.equal(b[5].canRecall, true);
  assert.equal(b[5].state.book.length, 2);
  assert.equal(b.at(-1).alive, true);
  const c = engine.branch(world, brain, a, 5);
  assert.equal(c[5].action, 0);
  assert.equal(c.length, 13);
  assert.equal(c.at(-1).alive, false);
  assert.deepEqual(a, before);
});

test("world boundaries, energy budgets and contact effects hold through all 128 lives", () => {
  let decisions = 0;
  for (const i of data.worlds.keys()) {
    const h = engine.load(data, i);
    for (const walk of [true, false])
      for (const recall of [true, false])
        for (const growth of [0.25, 1]) {
          const path = engine.run(h, brain, { walk, recall, growth });
          assert.ok(path.length === 48 || !path.at(-1).alive);
          for (const r of path) {
            decisions++;
            assert.ok(r.contact.every((n) => n >= 0 && n < 8));
            assert.ok(r.state.book.length <= 4);
            assert.equal(
              r.received,
              Math.fround(Math.fround((r.food[r.action - 1] ?? 0) / 5) * 5),
            );
            assert.equal(
              r.damage,
              (1 - h.harmless[engine.address(r.contact)]) * r.received,
            );
            assert.equal(
              r.alive,
              r.after.every((n) => n > 0),
            );
            assert.ok(
              Math.abs(
                r.after[0] -
                  Math.max(
                    0,
                    Math.min(12, r.before.stores[0] + r.received - 2),
                  ),
              ) < 2e-6,
            );
            if (!recall) assert.ok(r.recall.flat().every((n) => n === 0));
            if (r.action)
              assert.equal(r.next.stock[engine.address(r.contact)], 5 * growth);
          }
        }
  }
  assert.equal(decisions, 5100);
});

test("invalid state and out of range changes fail explicitly", () => {
  const path = engine.run(world, brain);
  const s = path[0].before,
    obs = engine.observe(world, s);
  assert.throws(() => brain.step(s.state, { ...obs, sites: [] }, 0.4));
  assert.throws(() => brain.step(s.state, { ...obs, internal: [1, NaN] }, 0.4));
  assert.throws(() => brain.step(s.state, obs, 1));
  assert.throws(() => brain.validate({ ...s.state, pool: [-1, 0] }));
  assert.throws(() => engine.branch(world, brain, path, 14));
  assert.throws(() => engine.step(world, brain, path.at(-1).next));
  assert.throws(() => engine.step(world, brain, s, { growth: 1.5 }));
  assert.throws(() => Feeding.compile({ ...weights, layers: [] }));
});
