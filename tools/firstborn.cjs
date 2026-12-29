// No placement, forced bite, known identity or trainer. Reproduce the
// browser pond and stop the two copies at the first encounter after birth.
"use strict";
const assert = require("node:assert/strict");
const W = require("../docs/pond-world.js");
const L = require("../docs/pond-lab.js");
const T = require("../examples/timing.cjs");

function trial(brain, seed) {
  const life = new L.Life(brain, seed);
  const s = life.world;
  while (!s.births && s.bodies.length && s.tick < 120 * W.hz) life.step();
  const row = { seed, tick: s.tick };
  if (!s.births)
    return { ...row, status: s.bodies.length ? "timeout" : "death" };
  const [parent, child] = s.bodies;
  assert.equal(child.id, 2);
  assert.equal(child.parent, parent.id);
  assert.equal(child.age, 0);
  assert.deepEqual(child.memory, brain.initial());
  const hasWarning = parent.memory.book.some((e) =>
    L.matches(e, { material: s.coats.hunter }),
  );
  const record = life.birthChases.get(child.id);
  assert.equal(Boolean(record), hasWarning);
  if (!record) return { ...row, status: "no warning" };
  const pair = L.birthPair(record, brain, null);
  assert.deepEqual(s, record.before);
  function outcome({ world, start, result }) {
    assert.equal(world.births, 1);
    const bite = result?.type === "bite" ? result.body : 0;
    const survivors = world.bodies.reduce((mask, b) => mask | b.id, 0);
    const elapsed = world.tick - s.tick;
    assert.ok(elapsed > 0 && elapsed <= 33 * W.hz);
    if (survivors) {
      assert.ok(start !== null);
      assert.equal(world.hunter.state, "leaving");
      assert.equal(world.hunter.contact ?? 0, bite);
    }
    return { bite, survivors, elapsed, start };
  }
  return {
    ...row,
    status: "birth",
    empty: outcome(pair[0]),
    warning: outcome(pair[1]),
  };
}

if (require.main === module) {
  const [policy = 197011, first = 87, count = 1] = process.argv
    .slice(2)
    .map(Number);
  if (
    !Number.isSafeInteger(first) ||
    first < 0 ||
    !Number.isSafeInteger(count) ||
    count < 1 ||
    count + first > 2 ** 32
  )
    throw RangeError("Choose a valid pond range.");
  const brain = T.compile(policy);
  const rows = Array.from({ length: count }, (_, i) => trial(brain, first + i));
  console.log(JSON.stringify({ policy, first, count, rows }));
}
module.exports = { trial };
