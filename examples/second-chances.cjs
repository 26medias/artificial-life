// A normal 16 seconds in the pond and a standardized earlier bite.
// Give the swimmer the four internal signals from its other life.
"use strict";
const C = require("../docs/second-chances.js");
const T = require("./timing.cjs");
function test(brain, seed) {
  const worlds = C.histories(brain, seed);
  if (!worlds) return { seed, eligible: false };
  const row = { seed, eligible: true };
  for (const source of C.sources) {
    const s = worlds[source],
      b = s.bodies[0];
    const results = {};
    for (const mode of C.modes) {
      const trial = C.run(worlds, brain, source, mode);
      results[mode] = trial.step * (trial.outcome === "miss" ? 1 : -1);
    }
    row[source] = {
      energy: b.energy,
      health: b.health,
      signals: b.memory.pool,
      results,
    };
  }
  return row;
}
if (require.main === module) {
  const [policy = 197017, first = 87, count = 1] = process.argv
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
  if (count === 1) {
    if (!rows[0].eligible)
      console.log("No matching warning on return. Try another pond.");
    else {
      console.log("Pond", first, "with network", policy);
      console.table(
        C.sources.map((s) => {
          const r = rows[0][s],
            e = (n) => (n > 0 ? "Escaped" : "Bitten");
          return {
            start: s,
            signals: r.signals.map((x) => x.toFixed(3)).join(", "),
            unchanged: e(r.results.keep),
            exchanged: e(r.results.signals),
          };
        }),
      );
    }
  } else console.log(JSON.stringify({ policy, first, count, rows }));
}
module.exports = { test };
