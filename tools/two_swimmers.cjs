"use strict";
const assert = require("node:assert/strict");
const T = require("../examples/timing.cjs");
const C = require("../docs/second-chances.js");
const S = require("../docs/pond-sight.js");
const P = require("../docs/two-swimmers.js");

function test(brain, seed) {
  const s = C.quiet(brain, seed, "before"),
    scene = S.setup(s, brain);
  let solo, normal;
  function result(world, observe) {
    const { outcome, step } = P.run(world, brain, { observe });
    return [outcome, step];
  }
  const row = { seed, alone: result(s, (x) => (solo = x)) };
  for (const offset of P.offsets) {
    const world = S.place(scene, offset);
    row[offset] = {};
    for (const key of P.copies) {
      const prepared = P.prepare(world, key);
      row[offset][key] = result(prepared, (x) => {
        if (key === "empty") normal = x;
        else assert.deepEqual(x, key === "warning" ? normal : solo);
      });
    }
  }
  return row;
}

if (require.main === module) {
  const [policy = 197011, first = 87, count = 1] = process.argv
    .slice(2)
    .map(Number);
  if (
    !Number.isSafeInteger(first) ||
    first < 0 ||
    !Number.isSafeInteger(count) ||
    count <= 0 ||
    count + first > 2 ** 32
  )
    throw RangeError("Choose a valid pond range.");
  const brain = T.compile(policy);
  const rows = Array.from({ length: count }, (_, i) => test(brain, first + i));
  console.log(JSON.stringify({ policy, first, count, rows }));
}
module.exports = { test };
