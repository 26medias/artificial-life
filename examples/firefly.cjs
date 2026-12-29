// Run both histories in a quiet pond. The experiment uses the exact sensor,
// network weights, motor and contact rules that run in the browser.
"use strict";
const F = require("../docs/firefly-world.js");
const { compile, controllers } = require("./timing.cjs");
const first = 51001,
  count = 256;
function trial(brain, i) {
  if (!Number.isInteger(i) || i < 0 || i >= count)
    throw new RangeError("Choose a return from 0 through 255.");
  const seed = first + i;
  const where = F.at((2 * Math.PI * (i + 0.5)) / count);
  const results = {};
  for (const history of ["food", "sting"]) {
    const before = F.prepare(brain, seed, history);
    for (const mode of F.modes)
      for (const energy of F.levels) {
        const { contact, steps, progress } = F.run(before, brain, {
          energy,
          mode,
          where,
        });
        if (!Number.isFinite(progress))
          throw Error("Return too short for a progress check");
        results[[history, mode, energy].join("_")] = [
          contact ? steps : 0,
          +progress.toFixed(7),
        ];
      }
  }
  return { seed, results };
}
if (require.main === module) {
  const [policy = 197011, n = 1, offset = 0] = process.argv
    .slice(2)
    .map(Number);
  if (!Number.isInteger(n) || n < 1 || n > count)
    throw Error("Use from 1 to 256 directions");
  const brain = compile(policy);
  const rows = Array.from({ length: n }, (_, i) => trial(brain, offset + i));
  console.log(JSON.stringify({ policy, rows }));
}
module.exports = { controllers, trial };
