// Use the exact body plan and neural weights from the live editor.
"use strict";
const fs = require("node:fs");
const planAPI = require("../docs/body-plan.js");
const data = require("../docs/bloom-data.json");
const mounts = require("../docs/body-data.json");
const brain = require("../docs/feeding-brain.js").compile(
  require("../docs/feeding-brain.json"),
);
function test(plan) {
  return planAPI.test(data, mounts, brain, plan);
}
if (require.main === module) {
  const plan = process.argv[2]
    ? JSON.parse(fs.readFileSync(process.argv[2], "utf8"))
    : { ...planAPI.original, walk: true };
  const nori = test(planAPI.original),
    mine = test(plan);
  console.log(JSON.stringify(plan));
  const label = (run) =>
    String(run.length).padStart(2) + "  " + run.reason.padEnd(18);
  console.log("Shore   Rooted Nori             Your body");
  nori.runs.forEach((run, i) =>
    console.log(
      String(i + 1).padStart(5) +
        "   " +
        label(run) +
        "  " +
        label(mine.runs[i]).trimEnd(),
    ),
  );
}
module.exports = { test };
