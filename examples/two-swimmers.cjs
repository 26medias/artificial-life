// Branch before movement and count every animal, including bystanders.
"use strict";
const T = require("./timing.cjs");
const C = require("../docs/second-chances.js");
const S = require("../docs/pond-sight.js");
const P = require("../docs/two-swimmers.js");
const brain = T.compile(197011);
const charge = S.encounter(brain);
const earlier = S.setup(C.quiet(brain, 46135, "before"), brain);
const labels = {
  first: "Pip bitten",
  second: "Moss bitten",
  safe: "Both safe",
};
const snapshot = (s) => ({
  bodies: s.bodies.map(({ x, y, r }) => ({ x, y, r })),
});
function example(scene, offset, hidden = false) {
  const runs = P.pair(scene, offset, brain, { snapshot, hidden });
  const [empty, warned] = runs.map((r) => labels[r.outcome]);
  return {
    pond: scene.start.seed,
    degrees: offset * 5.625,
    visible: !hidden,
    empty,
    warned,
    ...P.milestones(runs),
  };
}
console.log("Who gets bitten if we warn Moss?");
console.table([
  example(charge, 12),
  example(charge, 12, true),
  example(earlier, 4),
  example(earlier, 12),
]);
console.log(
  "The last three columns count strokes since release. A blank (null) means it never happened.",
);
console.log(
  "changed is the first time Pip's paths differ. The others show when the two bodies first touch.",
);
