// Run one trained swimmer in fresh worlds. The example and the browser
// share the very same approach, interruption and collision code.
"use strict";
const { readFileSync } = require("node:fs");
const assert = require("node:assert/strict");
const D = require("../docs/pond-decision.js");
const controllers = [
  197011, 197017, 197029, 197037, 197049, 197061, 197071, 197079,
];
function compile(policy) {
  if (!controllers.includes(policy)) throw Error("Unknown swimmer brain.");
  const result = require("../docs/creature-brain.js").compile(
    require("../docs/brains/" + policy + ".json"),
    new WebAssembly.Module(
      readFileSync(require.resolve("../docs/vision.wasm")),
    ),
  );
  assert.equal(result.seed, policy);
  return result;
}
function trial(brain, seed) {
  const before = D.opening(brain, seed);
  if (!before) return { seed, eligible: false };
  const outcomes = {},
    first = {};
  for (const mode of Object.keys(D.modes)) {
    const r = D.run(before, brain, mode);
    // A positive decision number is an escape, a negative one is a bite.
    outcomes[mode] = (r.outcome === "miss" ? 1 : -1) * r.step;
    if (mode === "full" || mode === "never") first[mode] = r.first;
    else assert.deepEqual(r.first, D.modes[mode](1) ? first.full : first.never);
  }
  const removed = D.run(before, brain, "delete");
  assert.deepEqual(removed.first, first.never);
  assert.equal(
    (removed.outcome === "miss" ? 1 : -1) * removed.step,
    outcomes.never,
  );
  return {
    seed,
    eligible: true,
    outcomes,
    aim: [first.full.x, first.full.y],
    noMemoryAim: [first.never.x, first.never.y],
  };
}
if (require.main === module) {
  const [policy = 197011, first = 87, count = 1] = process.argv
    .slice(2)
    .map(Number);
  if (!Number.isSafeInteger(count) || count < 1)
    throw Error("Use a positive number of worlds.");
  const brain = compile(policy);
  const rows = Array.from({ length: count }, (_, i) => trial(brain, first + i));
  console.log(JSON.stringify({ policy, first, count, rows }));
}
module.exports = { compile, trial, controllers };
