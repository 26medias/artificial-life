"use strict";
const { test } = require("node:test");
const assert = require("node:assert/strict");
const A = require("../docs/angles-world.js");
const S = require("../docs/bloom-world.js");
const shores = require("../docs/ancestry/shores.json");
const brain = require("../docs/feeding-brain.js").compile(
  require("../docs/feeding-brain.json"),
);
const original = require("../docs/ancestry/1.json");
const pop = A.population(original);

test("identical meals until starvation, a current changes how much is eaten", () => {
  const [fast, slow, drift] = ["quarter", "eighth", "drift"].map(
    (k) => A.live(shores, brain, k).rows,
  );
  assert.deepEqual([fast.length, slow.length, drift.length], [48, 13, 48]);
  assert.ok(
    slow.every(
      (r, i) =>
        fast[i].action === r.action &&
        r.damage === 0 &&
        r.action === 2 - (i % 2),
    ),
  );
  assert.deepEqual(
    [fast[2], slow[2], drift[2]].map((r) => r.received),
    [2.1875, 1.171875, 5],
  );
  assert.deepEqual(slow.at(-1).after, [0, 12]);
  assert.deepEqual(fast[12].after, [11.0625, 12]);
  for (const rows of [fast, slow]) {
    const sites = rows.slice(0, 13).map((r) => S.address(r.contact));
    assert.equal(new Set(sites).size, 2);
  }
});
test("parents and descendants agree, even after a later change of shape", () => {
  const tree = pop.trees.quarter;
  const origin = A.ancestry(pop, "quarter", 1, 54);
  assert.equal(origin[0].i, 56);
  assert.equal(origin[1].changed, true);
  assert.deepEqual(
    origin.map((g) => A.degrees[g.angle]),
    [90, 180],
  );
  const path = A.moves(pop, "quarter", 1, 54);
  assert.deepEqual(path, A.moves(pop, "drift", 1, 54));
  for (const [k, n] of [
    ["quarter", 51],
    ["drift", 3],
  ]) {
    const members = A.descendants(pop, k, 1, 54);
    assert.deepEqual(members.slice(0, 2), [[], [54]]);
    assert.equal(members[24].length, n);
    for (let t = 1; t <= 24; t++)
      for (let i = 0; i < 64; i++) {
        assert.equal(
          A.ancestry(pop, k, t, i)[1].i === 54,
          members[t].includes(i),
        );
      }
  }
  assert.equal(
    A.descendants(pop, "quarter", 1, 54)[24].filter(
      (i) => tree[24].angles[i] === 3,
    ).length,
    44,
  );
  assert.deepEqual(
    ["quarter", "eighth", "drift"].map((k) => pop.trees[k][24].counts[3]),
    [54, 0, 51],
  );
});
test("recording preserves movement, costs, anchoring, and absence of a life", () => {
  for (const kind of A.kinds) {
    const run = A.replay(pop, kind, 1, 54);
    const row = run.rows.at(-1);
    assert.equal(run.rows.length, pop.trees[kind][1].steps[54]);
    assert.equal(Number(row.alive), pop.trees[kind][1].alive[54]);
    assert.equal(row.canRecall, kind !== "hidden");
    if (kind === "rooted")
      assert.deepEqual(row.next.position, run.world.position);
    assert.throws(() => A.replay(pop, kind, 24, 0), RangeError);
  }
  assert.equal(A.ancestry(pop, "neutral", 24, 0).length, 25);
  assert.throws(() => A.replay(pop, "neutral", 7, 0), RangeError);
  assert.throws(() => A.live(shores, brain, "quarter", 4), RangeError);
  assert.throws(() => A.live(shores, brain, "neutral"), RangeError);
  assert.throws(() => A.descendants(pop, "quarter", 24, 64), RangeError);
  const bad = structuredClone(original);
  bad.trees.eighth[3].parents = "";
  assert.throws(() => A.population(bad), /recorded sequence/);
});
