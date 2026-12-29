// Two bodies. Each life starts with fresh memory and the same trained weights.
"use strict";
const data = require("../docs/bloom-data.json");
const brain = require("../docs/feeding-brain.js").compile(
  require("../docs/feeding-brain.json"),
);
const habitat = require("../docs/bloom-world.js");

const shore = Number(process.argv[2] ?? 3);
const choice = Number(process.argv[3] ?? 5);
if (!Number.isInteger(shore) || shore < 1 || shore > data.worlds.length)
  throw new RangeError("Choose a shore from 1 to " + data.worlds.length);
const world = habitat.load(data, shore - 1);
const rooted = habitat.run(world, brain, { walk: false });
const walking = habitat.run(world, brain, { walk: true });
if (!Number.isInteger(choice) || choice < 1 || choice > rooted.length)
  throw new RangeError(
    "Choose a step from 1 to " + rooted.length + " on this shore",
  );
const changed = habitat.branch(world, brain, rooted, choice - 1);

function outcome(name, rows) {
  const end = rows.at(-1);
  const state = end.alive
    ? "alive"
    : end.after[0] === 0
      ? "starved"
      : "injured";
  console.log(
    name.padEnd(25),
    rows
      .map((r) => r.action || "·")
      .join("")
      .padEnd(48),
    state,
    "at",
    rows.length,
  );
}
console.log(
  "Shore",
  shore,
  "· each digit names the arm opened. A dot means wait.",
);
outcome("Rooted", rooted);
outcome("Walking", walking);
outcome("Rooted, hide at " + choice, changed);
console.log("At step", choice, "the two rooted bodies have the same history.");
function explain(label, r) {
  const meal = r.action ? "opened arm " + r.action : "waited";
  console.log(
    label,
    meal,
    "and got",
    Number(r.received.toFixed(3)),
    "food. Energy after paying two was",
    Number(r.after[0].toFixed(3)),
  );
}
explain("With recall Nori", rooted[choice - 1]);
explain("With recall hidden Nori", changed[choice - 1]);
