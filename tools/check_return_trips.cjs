// Independent scalar implementation of the paired trials, including every
// trip after real feedback and the three memory interventions.
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs"),
  z = require("node:zlib");
const M = require("../docs/trip-memory.js");
const read = (name) =>
  JSON.parse(
    z.gunzipSync(fs.readFileSync("results/return-trips/" + name + ".json.gz")),
  );
const data = read("trials");
const n = data.test[0];
const points = Array.from({ length: 2 * n }, (_, i) =>
  Object.fromEntries(Object.keys(data.field).map((k) => [k, data.field[k][i]])),
);
let count = 0,
  steps = 0,
  disagreements = 0,
  miss = 0;
const primary = {};
for (const [id, trials] of Object.entries(data.times)) {
  const record = read("controllers/" + id);
  const brain = M.compile(record.weights);
  let recovery = 0;
  for (const [name, bytes] of Object.entries(trials)) {
    const expected = Buffer.from(bytes, "base64");
    assert.equal(expected.length, 2 * n * data.trips);
    for (let start = 0; start < 2 * n; start++) {
      let memory = M.initial(),
        i = start;
      for (let j = 1; j <= data.trips; j++) {
        if (data.switches[name].includes(j)) i = (i + n) % (2 * n);
        const report =
          name === "erase"
            ? "erase"
            : name === "false_meal" && j === 5
              ? "meal"
              : "real";
        const { trip, next } = M.visit(brain, points[i], memory, {
          report,
          record: false,
        });
        memory = next;
        const arrival = expected[(j - 1) * 2 * n + start];
        if (arrival !== trip.arrived) {
          if (disagreements < 10)
            console.log({
              id,
              name,
              start,
              j,
              arrival,
              observed: trip.arrived,
            });
          disagreements++;
          if (!!arrival !== !!trip.arrived) miss++;
        }
        if (name === "once" && j >= 6 && j <= 8 && trip.arrived) recovery++;
        steps += trip.last.t;
        count++;
      }
    }
  }
  primary[id] = recovery;
}
console.log({ count, steps, disagreements, miss });
const means = JSON.parse(
  fs.readFileSync("results/return-trips/summary.json"),
).means;
for (const group of ["steady", "changing"]) {
  const keys = Object.keys(primary).filter((k) => k.startsWith(group + "-361"));
  assert.equal(keys.length, 24);
  const percent =
    (100 * keys.reduce((a, k) => a + primary[k], 0)) /
    (keys.length * 3 * 2 * n);
  console.log(
    group,
    "meals (%) on trips 6–8",
    percent,
    "published",
    means[group].recovery,
  );
  assert.ok(Math.abs(percent - means[group].recovery) < 1e-9);
}
assert.equal(disagreements, 0);
