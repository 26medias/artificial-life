// Run from the kit or a checkout. To meet the first child in a different
// family, try "node examples/pond-family.cjs 47091 Pip 2".
"use strict";
const L = require("../docs/pond-lab.js");
const W = require("../docs/pond-world.js");
const { compile } = require("./timing.cjs");
const [pond = "87", name = "Pip", which = "3"] = process.argv.slice(2);
const id = Number(which);
if (!Number.isSafeInteger(id) || id < 2 || !Object.hasOwn(L.policies, name))
  throw Error(
    "Give the pond number, brain name (Pip or A–G), and child number (2 or higher).",
  );

const brain = compile(L.policies[name]);
const life = new L.Life(brain, Number(pond));
const s = life.world;
const label = (id) => ["", "Pip", "Moss", "Dew"][id] ?? "Swimmer " + id;
const elapsed = (t) => (t / W.hz).toFixed(2) + "s";
while (!life.history.has(id) && s.bodies.length && s.tick < 120 * W.hz)
  life.step();

console.log("Pond " + s.seed + " · Brain " + name + " · " + elapsed(s.tick));
for (const row of life.history.values()) {
  console.log(
    label(row.id) +
      " hatched at " +
      elapsed(row.born) +
      (row.parent ? ", child of " + label(row.parent.id) : ", the founder") +
      ".",
  );
}
const baby = life.history.get(id);
if (!baby) {
  console.log("This birth didn’t happen in the first two minutes.");
} else {
  for (const b of [baby.parent, baby]) {
    const [speed, turn] = b.genes.map((x) => (100 * x).toFixed(1) + "%");
    console.log(
      "At birth, " +
        label(b.id) +
        " · speed " +
        speed +
        " · turning " +
        turn +
        " · bite memory " +
        (b.warning ? "yes" : "none"),
    );
  }
  const snapshot = life.birthChases.get(id);
  if (snapshot) {
    const pair = L.birthPair(snapshot, brain);
    for (const [i, r] of pair.entries()) {
      const outcome =
        r.result?.type === "bite"
          ? label(r.result.body) + " bitten"
          : "No bite";
      const survivors =
        r.world.bodies.map((b) => label(b.id)).join(", ") || "none";
      console.log(
        (i ? "With the warning" : "Empty memory") +
          " → " +
          outcome +
          " at age " +
          elapsed(r.world.tick - s.tick) +
          ". Alive at the end — " +
          survivors +
          ".",
      );
    }
  } else console.log("The parent had no warning to give.");
}
