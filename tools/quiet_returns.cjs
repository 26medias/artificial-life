// Does waiting before an injury differ from waiting the same time after it?
"use strict";
const assert = require("node:assert/strict");
const T = require("../examples/timing.cjs");
const C = require("../docs/second-chances.js");
const W = require("../docs/pond-world.js");
const D = require("../docs/pond-decision.js");
function outcome(world, brain) {
  const q = D.run(world, brain, "full"),
    b = world.bodies[0];
  const dir = W.angle(world.hunter, b);
  return {
    step: q.step * (q.outcome === "miss" ? 1 : -1),
    outward: Math.cos(dir) * q.first.x + Math.sin(dir) * q.first.y,
    signals: b.memory.pool,
  };
}
function withoutSignals(s) {
  const copy = W.clone(s);
  delete copy.bodies[0].memory.pool;
  return copy;
}
function test(brain, seed) {
  const short = C.quiet(brain, seed, "short");
  const row = { seed, short: outcome(short, brain) };
  for (const delay of ["before", "after"]) {
    const long = C.quiet(brain, seed, delay);
    assert.deepEqual(withoutSignals(short), withoutSignals(long));
    row[delay] = outcome(long, brain);
    row[delay + "Restored"] = outcome(C.restoreFourth(long, short), brain);
  }
  return row;
}
if (require.main === module) {
  const [policy = 197017, first = 44001, count = 256] = process.argv
    .slice(2)
    .map(Number);
  if (
    !Number.isSafeInteger(first) ||
    first < 0 ||
    !Number.isSafeInteger(count) ||
    count < 1 ||
    first + count > 2 ** 32
  )
    throw Error("Use a valid pond range.");
  const brain = T.compile(policy);
  const rows = Array.from({ length: count }, (_, i) => test(brain, first + i));
  console.log(JSON.stringify({ policy, first, count, rows }));
}
module.exports = { test };
