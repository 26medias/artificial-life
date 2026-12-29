// Trace every member of one family, including deaths outside the event log.
// The living population below the illustration runs the same Node / browser API.
"use strict";
const { readFileSync } = require("node:fs");
const W = require("../docs/living-world.js");
const brain = require("../docs/creature-brain.js").compile(
  require("../docs/brains/197011.json"),
  new WebAssembly.Module(readFileSync(require.resolve("../docs/vision.wasm"))),
);
const seed = 31415,
  split = 32,
  end = 160;
const choices = {
  leave: null,
  swap: { type: "reversed", on: true },
  stop: { type: "supply", level: 0 },
  rich: { type: "supply", level: 3 },
};
function follow(start, record, until) {
  const current = start.current;
  while (current.tick < until) {
    const previous = current.bodies.filter((b) => b?.family === 1);
    W.tick(start, brain);
    for (const b of previous) {
      if (!current.bodies.includes(b)) {
        const row = record.tree.find((x) => x.id === b.id);
        row.death = current.tick;
        row.cause = !b.energy ? "energy" : !b.integrity ? "injury" : "age";
      }
    }
    for (const b of current.bodies) {
      if (b?.family === 1 && b.age === 0)
        record.tree.push({
          id: b.id,
          parent: b.parent,
          birth: current.tick,
          changes: b.changes,
        });
    }
    const n = W.census(current);
    record.alive.push(n.living);
    record.family.push(n.families[1] ?? 0);
  }
  return record;
}
function trace() {
  const world = W.begin(brain, seed),
    base = follow(
      world,
      {
        tree: [{ id: 1, parent: 0, birth: 0, changes: 0 }],
        alive: [12],
        family: [1],
      },
      split,
    );
  const traces = {};
  for (const [key, action] of Object.entries(choices)) {
    const fork = structuredClone(world);
    if (action) W.apply(fork.current, brain, action);
    traces[key] = follow(fork, structuredClone(base), end);
  }
  return { seed, brain: brain.seed, split, end, choices, traces };
}
if (require.main === module) console.log(JSON.stringify(trace()));
module.exports = { trace };
