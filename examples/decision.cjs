// Run with Node from the repo or the kit. Supply a JSON file from Test next move,
// or reproduce the next decision after step six of the default population.
"use strict";
const { readFileSync } = require("node:fs");
const W = require("../docs/living-world.js");
const probe = require("../docs/decision-probe.js");
const { compile } = require("../docs/creature-brain.js");

function controller(seed) {
  if (!W.policies.includes(seed)) throw Error("Unknown policy.");
  const model = require("../docs/brains/" + seed + ".json");
  return compile(
    model,
    new WebAssembly.Module(
      readFileSync(require.resolve("../docs/vision.wasm")),
    ),
  );
}

function example(brain) {
  const s = W.create(brain, 31415);
  for (let t = 0; t < 6; t++) W.advance(s, brain);
  const record = probe.capture(brain, W.observe(s, brain, 1));
  const b = s.bodies.find((x) => x?.id === 1);
  W.advance(s, brain);
  if (b.lastAction !== record.prediction.action)
    throw Error("Unexpected movement.");
  return record;
}

function inspect(file) {
  const saved = file ? JSON.parse(readFileSync(file, "utf8")) : null;
  const brain = controller(file ? saved?.policy : 197011);
  const record = file ? saved : example(brain);
  return { policy: brain.seed, ...probe.replay(brain, record) };
}

if (require.main === module) {
  const result = inspect(process.argv[2]);
  const label = [
    "stay",
    "right",
    "down-right",
    "down",
    "down-left",
    "left",
    "up-left",
    "up",
    "up-right",
  ];
  console.log("Brain", result.policy, "chose", label[result.factual.action]);
  console.log(
    "Edit            New move       Changed draws    Total variation",
  );
  for (const [k, row] of Object.entries(result.tests)) {
    const pct = (x) => (100 * x).toFixed(2) + "%";
    console.log(
      k.padEnd(15),
      label[row.action].padEnd(14),
      pct(row.changed).padStart(13),
      pct(row.variation).padStart(18),
    );
  }
}
module.exports = { inspect };
