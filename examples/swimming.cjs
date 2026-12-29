// Compare real training stages without a browser or graphics.
"use strict";
const { readFileSync } = require("node:fs");
const S = require("../docs/swimming.js");
const { controllers } = require("./timing.cjs");
const wasm = new WebAssembly.Module(
  readFileSync(require.resolve("../docs/vision.wasm")),
);
function replay(seed = 87, policy = 197011) {
  if (!controllers.includes(policy))
    throw Error("Choose a swimming network from the kit.");
  const data = require("../docs/brains/" + policy + ".json");
  const history = require("../docs/brains/swimming/" + policy + ".json");
  return Object.keys(history.stages)
    .map(Number)
    .map((n) => {
      const brain = S.compile(data, history, n, wasm);
      const [a, b] = S.pair(brain, seed);
      const result = (x) => (x.outcome === "miss" ? "Escaped" : "Bitten");
      const steps = history.training.alive[n / history.training.interval - 1];
      return {
        updates: n,
        training:
          steps === undefined ? "No practice" : steps.toFixed(1) + " / 64",
        remembers: result(a),
        forgets: result(b),
      };
    });
}
if (require.main === module) {
  const [seed = 87, policy = 197011] = process.argv.slice(2).map(Number);
  console.log("Pond", seed, "at 13 stages of training for brain", policy);
  console.table(replay(seed, policy));
}
module.exports = { replay };
