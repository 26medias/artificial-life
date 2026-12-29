// Run a single training history without graphics. Positive step numbers
// are escapes, negative ones bites. Keep each pair together for analysis.
"use strict";
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const { strict: assert } = require("node:assert");
const S = require("../docs/swimming.js");
const W = require("../docs/pond-world.js");
const D = require("../docs/pond-decision.js");
const policies = require("../examples/timing.cjs").controllers;
const wasm = new WebAssembly.Module(
  readFileSync(require.resolve("../docs/vision.wasm")),
);
function measure(brain, seed) {
  const before = S.prepare(brain, seed);
  const b = before.bodies[0],
    h = before.hunter;
  const direction = W.angle(b, h);
  const rows = ["full", "delete"].map((mode) => D.run(before, brain, mode));
  const score = rows.map((r) => (r.outcome === "miss" ? 1 : -1) * r.step);
  const pull = rows.map(
    ({ first: q }) => -(Math.cos(direction) * q.x + Math.sin(direction) * q.y),
  );
  return [...score, ...pull];
}
function trial(
  policy,
  first = 42001,
  count = 256,
  source = "docs/brains/swimming",
  verbose = false,
) {
  if (
    !policies.includes(policy) ||
    !Number.isSafeInteger(first) ||
    first < 0 ||
    !Number.isSafeInteger(count) ||
    count < 1 ||
    first + count > 2 ** 32
  )
    throw Error("Use a known policy and a valid pond range.");
  const model = require("../docs/brains/" + policy + ".json");
  const archive = require(resolve(source, policy + ".json"));
  const rows = {};
  for (const update of Object.keys(archive.stages).map(Number)) {
    const brain = S.compile(model, archive, update, wasm);
    const pairs = Array.from({ length: count }, (_, i) =>
      measure(brain, first + i),
    );
    rows[update] = pairs;
    if (verbose) {
      const f = pairs.filter((x) => x[0] > 0).length,
        d = pairs.filter((x) => x[1] > 0).length;
      console.error(
        policy,
        update,
        "keep",
        f,
        "erase",
        d,
        "gain",
        f - d,
        "outward",
        (pairs.reduce((v, x) => v + (x[2] - x[3]), 0) / count).toFixed(3),
      );
    }
  }
  assert.equal(Object.keys(rows).length, 13);
  return { policy, first, count, rows };
}
if (require.main === module) {
  const [policy, first, count] = process.argv.slice(2, 5).map(Number);
  console.log(
    JSON.stringify(trial(policy, first, count, process.argv[5], true)),
  );
}
module.exports = { measure, trial, policies };
