// Cross-check the entire study using the browser's independent scalar model.
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs"),
  z = require("node:zlib");
const D = require("../docs/detour-world.js");
const read = (file) =>
  JSON.parse(
    z.gunzipSync(fs.readFileSync("results/detours/" + file + ".json.gz")),
  );
const data = read("trials");
let cases = 0,
  turns = 0,
  different = 0;
const drift = [];
const worlds = {};
for (const [k, layout] of Object.entries(data.layouts)) {
  worlds[k] = layout.start.map((_, i) =>
    Object.fromEntries(
      Object.entries(layout).map(([key, values]) => [key, values[i]]),
    ),
  );
}
for (const [key, fields] of Object.entries(data.trials)) {
  const file = read("controllers/" + key);
  assert.deepEqual(file.anatomy, D.anatomy);
  const model = D.compile(file.weights);
  for (const [test, expected] of Object.entries(fields)) {
    const batch = worlds[test] || worlds.deep;
    const mode = worlds[test] ? "intact" : test;
    const metrics = Object.keys(expected);
    const values = metrics.map((name) => Buffer.from(expected[name], "base64"));
    for (const a of values) assert.equal(a.length, batch.length);
    for (let i = 0; i < batch.length; i++) {
      const trial = D.run(batch[i], model, mode, { record: false });
      cases++;
      turns += trial.last.t;
      if (metrics.some((field, j) => trial[field] !== values[j][i])) {
        if (different < 12)
          console.log(
            key,
            test,
            i,
            metrics.map((q, j) => [q, values[j][i], trial[q]]),
          );
        different++;
        const archived = Object.fromEntries(
          metrics.map((name, j) => [name, values[j][i]]),
        );
        // This check never substitutes a PyTorch outcome for a JS trip.
        assert.equal(trial.arrived, archived.arrived);
        assert.equal(trial.side, archived.side);
        assert.equal(trial.arrived, 0, "A successful route changed");
        assert.notEqual(mode, "intact", "A trip with intact senses changed");
        drift.push({ key, test, i, archived, model, mode, world: batch[i] });
      }
    }
  }
}
console.log({ cases, turns, different });
// Small differences can build up in the recurrent state. For every
// unresolved collision or heading count, check the two hosts one step at a
// time. Then separately replay the full Python sequence of motor requests.
if (drift.length) {
  const run = require("node:child_process").spawnSync(
    "python",
    ["-m", "tools.detour_tape"],
    {
      input: JSON.stringify(drift.map((d) => [d.key, d.test, d.i])),
      encoding: "utf8",
      maxBuffer: 20 * 1024 * 1024,
    },
  );
  assert.equal(run.status, 0, run.stderr);
  const tapes = JSON.parse(run.stdout);
  assert.equal(tapes.length, drift.length);
  let worst = 0;
  const close = (a, b) => {
    const err = Math.abs(a - b);
    worst = Math.max(worst, err);
    assert.ok(err < 1e-10, a + " differs from " + b);
  };
  for (const [j, { world, mode, model, archived }] of drift.entries()) {
    const tape = tapes[j];
    let index = 0;
    const reference = {
      motor: () => ({ turn: tape[index++].turn, hidden: [0, 0, 0, 0] }),
    };
    const replay = D.run(world, reference, mode);
    for (const [key, value] of Object.entries(archived))
      assert.equal(replay[key], value, key);
    assert.equal(index, tape.length);
    for (const [t, q] of tape.entries()) {
      const r = replay.rows[t].before;
      close(q.x, r.x);
      close(q.y, r.y);
      close(q.phi, r.phi);
      assert.equal(q.bump, r.bump);
      const obs = D.sense(world, q, mode);
      for (let i = 0; i < 6; i++) close(obs[i], q.sensed[i]);
      close(model.motor(obs, q.hidden, mode !== "no_recurrence").turn, q.turn);
    }
  }
  console.log(
    "All changed movement counts reproduced from the original actions. Largest single-step discrepancy",
    worst,
  );
}
