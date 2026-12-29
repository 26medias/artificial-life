// tools.export_bloom --check sends independently calculated PyTorch decisions.
"use strict";
const assert = require("node:assert/strict");
const brain = require("../docs/feeding-brain.js").compile(
  require("../docs/feeding-brain.json"),
);
const data = require("../docs/bloom-data.json");
const sim = require("../docs/bloom-world.js");
const cases = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
const worst = {};
let steps = 0,
  lives = 0;
function check(actual, expected, key, id) {
  if (Array.isArray(expected)) {
    assert.equal(actual.length, expected.length, key);
    expected.forEach((v, i) => check(actual[i], v, key, id));
  } else if (["levels", "probabilities", "recall"].includes(key)) {
    const err = Math.abs(expected - actual);
    worst[key] = Math.max(worst[key] ?? 0, err);
    assert.ok(
      err < 0.0001,
      `At ${id} ${key}: expected ${expected}, got ${actual}`,
    );
  } else assert.equal(actual, expected, id + " " + key);
}
for (const { options, change, expected, plan } of cases) {
  assert.equal(expected.length, data.worlds.length);
  expected.forEach((life, i) => {
    const world = plan
      ? require("../docs/body-plan.js").build(
          data,
          require("../docs/body-data.json"),
          plan,
          i,
        )
      : sim.load(data, i);
    const path = sim.run(world, brain, options);
    const rows =
      change !== null && path[change]
        ? sim.branch(world, brain, path, change)
        : path;
    const id =
      JSON.stringify(plan || options) + " world " + i + " change " + change;
    lives++;
    life.forEach((e, t) => {
      assert.ok(rows[t], id + " ended at " + t);
      for (const [key, v] of Object.entries(e))
        check(rows[t][key], v, key, id + " step " + t);
      steps++;
    });
    assert.equal(rows.length, life.length, id);
  });
}
console.log(
  `Matched ${steps} decisions in ${lives} lives. Largest absolute errors`,
  worst,
);
