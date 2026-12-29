// Ask the network about the same instant twice. The second pass removes
// one surface from the optics, so a previously covered signal can appear.
"use strict";
const T = require("./timing.cjs");
const S = require("../docs/pond-sight.js");
const L = require("../docs/pond-lab.js");
const brain = T.compile(197011);
const pond = new L.Life(brain, 87);
const first = S.inspect(S.upcoming(pond.world, brain), 1, brain);
console.log(
  "Pip sees fruit in",
  first.item.indices.length,
  "of 64 directions.",
);
console.log("First request with fruit", first.view.command);
console.log("With no fruit", first.without.command);
console.log("Your pond is still at step", pond.world.tick);
const example = S.encounter(brain);
console.log("Pip and Moss at the charge");
console.table(
  [0, 4, 12].map((i) => {
    const q = S.inspect(S.place(example, i), 1, brain, example.key);
    return {
      degrees: i * 5.625,
      biter: q.item.indices.length,
      attention: (100 * q.item.weight).toFixed(1) + "%",
      away: (-q.toward).toFixed(3),
      removeBiter: q.change.toFixed(3),
    };
  }),
);
