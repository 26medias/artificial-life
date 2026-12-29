"use strict";
const assert = require("node:assert/strict");
const test = require("node:test");
const api = require("../docs/body-plan.js");
const brain = require("../docs/feeding-brain.js").compile(
  require("../docs/feeding-brain.json"),
);
const simulation = require("../docs/bloom-world.js");
const data = require("../docs/bloom-data.json"),
  more = require("../docs/body-data.json");
const base = api.original;
const fifth = { ...base, arms: "11101010" };
const build = (plan = base, i = 2) => api.build(data, more, plan, i);
const run = (plan = base, i = 2) => api.tryBody(data, more, brain, plan, i);
test("four original mounts reproduce Nori without changing noise, movement or chances", () => {
  for (let i = 0; i < data.worlds.length; i++) {
    const original = simulation.load(data, i),
      edited = build(base, i);
    assert.deepEqual(edited, { ...original, slots: [0, 2, 4, 6] });
    assert.deepEqual(simulation.run(original, brain), run(base, i).rows);
  }
});
test("all nonempty mount combinations expose exactly their own readings, never food or safety", () => {
  for (let i = 1; i < 256; i++) {
    const arms = i.toString(2).padStart(8, "0");
    const full = build({ ...base, arms: "11111111" }),
      w = build({ ...base, arms });
    const s = simulation.start(w, brain);
    s.t = 19;
    const view = simulation.observe(w, s),
      complete = simulation.observe(full, s);
    assert.deepEqual(
      view.sites,
      w.slots.map((j) => complete.sites[j]),
    );
    assert.deepEqual(
      view,
      simulation.observe(
        { ...w, harmless: w.harmless.map((x) => 1 - x) },
        { ...s, stock: Array(64).fill(0) },
      ),
    );
    const o = brain.step(s.state, view, 0.4);
    assert.equal(o.probabilities.length, arms.split("1").length);
  }
});
test("the fifth arm shares a patch and changes an outcome without ever eating", () => {
  const x = run(),
    y = run(fifth),
    z = run(fifth, 1);
  assert.equal(x.length, 14);
  assert.equal(x.alive, false);
  assert.equal(y.length, 48);
  assert.equal(y.alive, true);
  assert.ok(y.rows.every((r) => r.action !== 2));
  const tips = simulation
    .tips(y.world, y.world.position)
    .map(simulation.address);
  assert.equal(tips[0], tips[1]);
  assert.equal(new Set(tips).size, 4);
  assert.equal(x.world.slots[x.rows[3].action - 1], 6);
  assert.equal(y.world.slots[y.rows[3].action - 1], 4);
  assert.equal(z.length, 4);
  assert.equal(z.rows[3].damage, 5);
  assert.equal(z.alive, false);
  assert.equal(run(base, 1).alive, true);
});
test("the choice intervals cover every draw and recover the original complete history", () => {
  for (const plan of [
    base,
    fifth,
    { ...base, walk: true, recall: false, arms: "01010101" },
    { ...base, arms: "11111111", reach: 1.8 },
  ]) {
    const x = run(plan),
      original = structuredClone(x);
    for (const i of [0, 3, 4, x.rows.length - 1]) {
      const a = api.alternatives(brain, x, i);
      assert.equal(a[0].lo, 0);
      assert.equal(a.at(-1).hi, 1);
      assert.deepEqual(api.atDraw(a, x.world.draws[i]).rows, x.rows);
      for (const [j, p] of a.entries()) {
        if (j) assert.equal(a[j - 1].hi, p.lo);
        assert.ok(p.hi > p.lo);
        assert.equal(api.atDraw(a, p.lo).action, p.action);
        const copy = structuredClone(x.world);
        copy.draws[i] = p.lo;
        const same = simulation.run(copy, brain, {
          walk: plan.walk,
          recall: plan.recall,
        });
        assert.deepEqual(p.rows, same);
      }
    }
    assert.deepEqual(x, original);
  }
});
test("moving just the fourth draw can erase or reverse the original difference", () => {
  const chance = (p, i) => api.alternatives(brain, run(p, i), 3);
  const odds = (parts) =>
    parts.reduce((x, s) => x + (s.alive ? s.hi - s.lo : 0), 0);
  for (const [i, a, b] of [
    [2, 65.1, 70.7],
    [1, 33.6, 25.3],
  ]) {
    const x = chance(base, i),
      y = chance(fifth, i);
    assert.equal((100 * odds(x)).toFixed(1), String(a));
    assert.equal((100 * odds(y)).toFixed(1), String(b));
  }
  assert.equal(api.atDraw(chance(base, 2), 0.58).alive, true);
  assert.equal(api.atDraw(chance(fifth, 2), 0.58).alive, true);
  assert.equal(api.atDraw(chance(base, 1), 0.32).alive, true);
  assert.equal(api.atDraw(chance(fifth, 1), 0.32).alive, false);
  assert.equal(api.atDraw(chance(base, 1), 0.84).alive, false);
  assert.equal(api.atDraw(chance(fifth, 1), 0.84).alive, true);
});
test("malformed designs and changes beyond the end of a life fail clearly", () => {
  for (const change of [
    { arms: "00000000" },
    { arms: 10101010 },
    { arms: "x0100010" },
    { walk: 0 },
    { recall: "on" },
    { version: 2 },
    { other: 1 },
    { reach: 0.9 },
  ]) {
    assert.throws(() => build({ ...base, ...change }), TypeError);
  }
  assert.throws(() => api.alternatives(brain, run(), 14), RangeError);
  assert.throws(() => api.atDraw([], 1), RangeError);
});
