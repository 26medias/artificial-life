// Rerun a flock without a browser. Node 24, no packages or GPU needed.
"use strict";
const Flock = require("../docs/flock-world.js");
const data = require("../docs/flock-weights.json");
function test(brain, seed, pressure, vision) {
  const s = Flock.create(data, { seed, brain, pressure, vision });
  let together = 0,
    aligned = 0,
    close = 0;
  for (let i = 0; i < 192; i++) {
    const row = Flock.step(s);
    if (i >= 96) {
      together += Number(row.together);
      aligned += Number(row.aligned);
      close += Number(row.close);
    }
  }
  return { together, aligned, close };
}
const conditions = {
  both: ["both", "see"],
  masked: ["both", "mask"],
  scrambled: ["both", "scramble"],
  hunger: ["starve", "see"],
  pursuit: ["capture", "see"],
};
function compare(brains, count, first) {
  const summary = [];
  for (const [name, [pressure, vision]] of Object.entries(conditions)) {
    const totals = { together: 0, aligned: 0, close: 0 };
    const perBrain = [];
    for (const id of brains) {
      const start = totals.together;
      for (let seed = first; seed < first + count; seed++) {
        const results = test(id, seed, pressure, vision);
        for (const key in totals) totals[key] += results[key];
      }
      perBrain.push(totals.together - start);
    }
    const steps = 96 * brains.length * count;
    const result = { name, ...totals, steps, perBrain };
    console.log(JSON.stringify(result));
    summary.push(result);
  }
  return summary;
}
if (require.main === module) {
  const full = process.argv.includes("--compare");
  if (full)
    compare(
      [175102, 175103, 175104, 175105, 175106, 175107, 175108],
      32,
      50001,
    );
  else compare([175104], 1, 1);
}
module.exports = { compare, test };
