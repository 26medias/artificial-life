const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const { gunzipSync } = require("node:zlib");
const test = require("node:test");
const witness = require("../docs/witness-brain.js");

const read = (path) => {
  const data = readFileSync(resolve(__dirname, "..", path));
  return JSON.parse(path.endsWith(".gz") ? gunzipSync(data) : data);
};
const archive = (seed) => read("docs/witness/" + seed + ".json");
const sample = archive(237102);

test("published worlds are consecutive, with the same weights, errors and motor draws", () => {
  for (let seed = 237101; seed <= 237112; seed++) {
    const r = archive(seed);
    assert.equal(r.seed, seed);
    assert.equal(r.worlds.length, 16);
    for (const [name, { weights, reference }] of Object.entries(r.models)) {
      const base = "results/witness/" + (name === "paired" ? "paired/" : "");
      const { policy } = read(base + "policies/" + seed + ".json.gz");
      const { records, settings } = read(
        base + "evaluation/" + seed + ".json.gz",
      );
      assert.equal(settings.test, seed + 1000);
      assert.equal(policy.settings.spec.retention, r.retention);
      for (const key of Object.keys(policy.weights)) {
        if (!/^field\.codec\.(2|4)\./.test(key))
          assert.deepEqual(weights[key], policy.weights[key]);
      }
      const draws = Buffer.from(records.draw, "base64");
      const n = draws.length / 4;
      assert.equal(n, 2048);
      for (let i = 0; i < 16; i++)
        assert.equal(r.worlds[i].draw, draws.readFloatLE(i * 4));
      for (const arm of witness.arms) {
        const p = Buffer.from(records[arm].p, "base64"),
          opened = Buffer.from(records[arm].open, "base64");
        for (let j = 0; j < 2; j++)
          for (let i = 0; i < 16; i++) {
            const value = reference[arm][j][i];
            assert.equal(p.readFloatLE(4 * (j * n + i)), value);
            assert.equal(opened[j * n + i], Number(value > r.worlds[i].draw));
          }
      }
    }
  }
});

test("all browser probabilities and commands agree with held-out trials", (t) => {
  let maxError = 0;
  let count = 0;
  for (let seed = 237101; seed <= 237112; seed++) {
    const r = archive(seed);
    for (const model of ["independent", "paired"])
      for (let i = 0; i < 16; i++)
        for (const arm of witness.arms) {
          const run = witness.replay(r, model, i, arm);
          assert.equal(run.referenceKey, arm);
          for (const outcome of run.outcomes) {
            const { p, archived, open } = outcome;
            maxError = Math.max(maxError, Math.abs(p - archived));
            assert.equal(
              open,
              run.world.draw < archived,
              [seed, model, i, arm].join("/"),
            );
            count++;
          }
        }
  }
  t.diagnostic(
    "Compared " + count + " predictions. Largest absolute error " + maxError,
  );
  assert.equal(count, 6144);
  assert.ok(maxError < 1e-5);
});

test("the physical injury is fixed, while only the optical response and memory vary", () => {
  const original = witness.replay(sample, "paired", 0);
  const swapped = witness.replay(sample, "paired", 0, "exchange");
  const reversed = witness.replay(sample, "paired", 0, "reverse");
  const hidden = witness.replay(sample, "paired", 0, "visible", 0);
  const erased = witness.replay(sample, "paired", 0, "erase");
  const partial = witness.replay(sample, "paired", 0, "visible", 40);
  assert.equal(hidden.referenceKey, "constant");
  assert.equal(partial.referenceKey, null);
  const outcome = (study) => study.outcomes.map((row) => row.p);
  assert.deepEqual(outcome(swapped), outcome(original).reverse());
  assert.deepEqual(outcome(swapped), outcome(reversed));
  for (const experiment of [hidden, erased])
    assert.equal(...outcome(experiment));
  assert.ok(original.outcomes[0].open && !original.outcomes[1].open);
  assert.deepEqual(
    reversed.outcomes.map((o) => o.net),
    [0, -1],
  );
  for (let i = 0; i < 2; i++)
    for (let t = 0; t < 8; t++) {
      const observed = original.histories[i][t];
      const other = original.histories[1 - i][t];
      assert.equal(reversed.histories[i][t].hurt, observed.hurt);
      assert.deepEqual(reversed.histories[i][t].image, other.image);
      assert.deepEqual(swapped.histories[i][t].image, observed.image);
      const comparison = [2, 3].includes(t)
        ? assert.notDeepEqual
        : assert.deepEqual;
      comparison(observed.image, other.image);
      comparison(partial.histories[i][t].image, observed.image);
      if (t === 7)
        assert.deepEqual(swapped.histories[i][t].before, other.before);
      if (t !== 7)
        assert.deepEqual(swapped.histories[i][t].before, observed.before);
    }
});

test("decisions use six noisy bands per bearing and no renderer inputs", () => {
  const world = sample.worlds[0];
  const { weights } = sample.models.paired;
  const step = witness.controller(weights, sample.retention);
  const replay = witness.replay(sample, "paired", 0);
  let memory;
  for (let t = 0; t < 8; t++) {
    const image = witness.scene(world, 0, t).image;
    assert.equal(image.length, 64);
    assert.ok(image.every((row) => row.length === 6));
    const x = step(image, memory);
    assert.equal(x.p, replay.histories[0][t].p);
    if (!t) assert.equal(Math.max(...x.writes), 0);
    memory = x.memory;
  }
  assert.throws(() => witness.scene(world, 0, 10));
  assert.throws(() => witness.scene(world, 0, 2, "missing"));
  assert.throws(() => witness.scene({ ...world, noise: "" }, 0, 2));
});
