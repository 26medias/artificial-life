const { test } = require("node:test");
const assert = require("node:assert/strict");
const { createHash } = require("node:crypto");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const replay = require("../docs/return-replay.js");
const index = require("../docs/returns/index.json");
const read = (seed) => require("../docs/returns/" + seed + ".json");

test("all 811,008 measured paths match every published approach score", () => {
  assert.equal(index.fits.length, 11);
  assert.equal(index.systems.length, 12);
  let paths = 0;
  for (const [j, fit] of index.fits.entries()) {
    assert.equal(fit.seed, 227102 + j);
    const filename = resolve(
      __dirname,
      "../results/sites/approaches",
      fit.seed + ".json.gz",
    );
    assert.equal(
      fit.source,
      createHash("sha256").update(readFileSync(filename)).digest("hex"),
    );
    const m = replay.open(index, read(fit.seed));
    for (const route of index.routes)
      for (const system of index.systems) {
        const a = m.measure(route, system);
        assert.equal(a.correct + a.wrong + a.miss + a.tie, 1);
        if (
          system.endsWith(".hide") ||
          ["repeat", "last", "uniform"].includes(system)
        )
          assert.equal(a.score, 0);
        paths += 4 * index.count;
      }
  }
  assert.equal(paths, 811008);
});

test("the displayed pair can reverse direction while still ignoring both needs", () => {
  const m = replay.open(index, read(227104));
  for (const [route, answer] of [
    ["forward", [0, 0]],
    ["reverse", [1, 1]],
    ["side", [0, 1]],
  ]) {
    const copies = [0, 1].map((k) => m.trace(0, route, "fixed.intact", 0, k));
    assert.deepEqual(
      copies.map((x) => x.site),
      answer,
    );
    const [left, right] = copies[0].sites.map(m.project(0));
    assert(left[0] < 0 && right[0] > 0 && Math.abs(left[1]) < 1e-9);
    const incoming = m.project(0)(copies[0].approach[3]);
    assert(
      incoming[route === "side" ? 1 : 0] * (route === "reverse" ? -1 : 1) > 0.7,
    );
    assert.deepEqual(
      copies.map((x) => x.target),
      [0, 1],
    );
    assert(copies.every((x) => x.hit > 0 && x.hit <= 6));
  }
});

test("contacts inside a movement count and incomplete recordings are rejected", () => {
  assert.equal(replay.entry([0, 0], [2, 0], [1, 0], 0.5), 0.25);
  assert.equal(replay.entry([0, 0], [2, 0], [-1, 0], 0.5), Infinity);
  assert.equal(replay.entry([0, 0], [2, 0], [1, 0.5], 0.5), 0.5);
  assert.throws(() => replay.open(index, { ...read(227104), geometry: "" }));
  assert.throws(() => replay.open(index, { ...read(227104), seed: 227102 }));
  const m = replay.open(index, read(227104));
  for (const i of [512, -1, 0.5])
    assert.throws(() => m.trace(i, "side", "repeat", 0, 0));
});
