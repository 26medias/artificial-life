// Run from any directory with Node. All paths are relative to this file.
// The website numbers creatures from 1. Each group array counts from 0.
"use strict";
const A = require("../docs/angles-world.js");
const pop = A.population(require("../docs/ancestry/1.json"));
const kid = 54;
const sameMoves = [];
for (const kind of ["quarter", "drift"]) {
  const [parent, baby] = A.ancestry(pop, kind, 1, kid);
  console.log(
    kind,
    "· parent",
    parent.i + 1,
    "had",
    A.degrees[parent.angle] + "° arms.",
  );
  console.log("Baby", baby.i + 1, "has", A.degrees[baby.angle] + "° arms.");
  // Reapply recorded commands to the original physical starting state.
  const { rows } = A.replay(pop, kind, 1, kid);
  sameMoves.push(rows.map((r) => r.action).join(""));
  console.log(rows.length, "steps,", baby.children.length, "children.");
  const family = A.descendants(pop, kind, 1, kid);
  const last = family[24];
  const matching = last.filter(
    (i) => pop.trees[kind][24].angles[i] === baby.angle,
  );
  console.log(
    last.length,
    "descendants in generation 24.",
    matching.length,
    "still share the angle.",
  );
}
console.log("Same sequence of movements?", sameMoves[0] === sameMoves[1]);

// Ask the neural network to choose for itself on a different, fresh shore.
const brain = require("../docs/feeding-brain.js").compile(
  require("../docs/feeding-brain.json"),
);
const shores = require("../docs/ancestry/shores.json");
for (const setting of ["quarter", "eighth"]) {
  const { rows } = A.live(shores, brain, setting, 3, shores.example);
  console.log(
    setting,
    "· third meal",
    rows[2].received,
    "food.",
    rows.length,
    "steps.",
    rows.at(-1).alive ? "Survived." : "Died.",
  );
}
