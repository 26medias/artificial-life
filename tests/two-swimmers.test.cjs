"use strict";
const assert = require("node:assert/strict");
const { test } = require("node:test");
const T = require("../examples/timing.cjs");
const C = require("../docs/second-chances.js");
const W = require("../docs/pond-world.js");
const S = require("../docs/pond-sight.js");
const P = require("../docs/two-swimmers.js");
const { test: row } = require("../tools/two_swimmers.cjs");
const brain = T.compile(197011);
const snapshot = (s) => ({
  bodies: s.bodies.map(({ x, y, r }) => ({ x, y, r })),
});
const outcomes = (runs) => runs.map((r) => [r.outcome, r.step]);

test("only a matching record is copied, independently of the optics", () => {
  const scene = S.encounter(brain),
    s = S.place(scene, 12),
    copy = W.clone(s);
  for (const mode of P.copies) {
    const prepared = P.prepare(s, mode);
    const [first, m] = prepared.bodies;
    if (mode === "hidden" || mode === "hiddenWarning") {
      assert.equal(m.active, false);
      assert.deepEqual(
        W.sense(prepared, m, brain),
        W.sense(s, s.bodies[1], brain),
      );
      assert.deepEqual(
        W.sense(prepared, first, brain),
        W.sense(
          s,
          s.bodies[0],
          brain,
          W.surfaces(s).filter((p) => p !== s.bodies[1]),
        ),
      );
      delete m.active;
    }
    if (mode === "warning" || mode === "hiddenWarning") {
      assert.equal(m.memory.book.length, 1);
      const item = m.memory.book.pop();
      assert.ok(
        first.memory.book.some((entry) =>
          require("node:util").isDeepStrictEqual(entry, item),
        ),
      );
      assert.ok(!first.memory.book.includes(item));
    }
    assert.deepEqual(prepared, copy);
  }
  assert.deepEqual(s, copy);
  assert.throws(() => P.prepare(s, "new"));
  assert.throws(() => P.prepare(P.prepare(s, "warning"), "warning"));
  assert.throws(() => P.prepare({ ...s, recall: false }, "warning"));
  assert.throws(() => P.run(s, T.compile(197017)));
});
test("Pip changes paths before contact and is caught only in the visible, warned case", () => {
  const scene = S.encounter(brain),
    unchanged = W.clone(scene);
  const runs = P.pair(scene, 12, brain, { snapshot });
  assert.deepEqual(outcomes(runs), [
    ["safe", 39],
    ["first", 30],
  ]);
  assert.deepEqual(P.milestones(runs), {
    changed: 4,
    emptyTouch: 19,
    warnedTouch: 15,
  });
  const hidden = P.pair(scene, 12, brain, { snapshot, hidden: true });
  assert.deepEqual(outcomes(hidden), [
    ["safe", 39],
    ["safe", 39],
  ]);
  assert.deepEqual(P.milestones(hidden), {
    changed: null,
    emptyTouch: null,
    warnedTouch: null,
  });
  for (const r of runs.concat(hidden))
    assert.equal(r.frames.length, r.step - 12 + 1);
  assert.deepEqual(P.pair(scene, 12, brain, { snapshot }), runs);
  assert.deepEqual(scene, unchanged);
});
test("the same warning can spare Moss or put Moss in danger in the same pond", () => {
  const seed = 46135;
  const scene = S.setup(C.quiet(brain, seed, "before"), brain);
  const data = row(brain, seed);
  assert.deepEqual(data.alone, ["safe", 39]);
  for (const [i, expected] of [
    [
      4,
      [
        ["second", 14],
        ["safe", 39],
      ],
    ],
    [
      12,
      [
        ["safe", 39],
        ["second", 24],
      ],
    ],
  ]) {
    const runs = P.pair(scene, i, brain, { snapshot });
    assert.deepEqual(outcomes(runs), expected);
    assert.deepEqual([data[i].empty, data[i].warning], expected);
    assert.deepEqual(outcomes(P.pair(scene, i, brain, { hidden: true })), [
      data[i].hidden,
      data[i].hiddenWarning,
    ]);
    for (const r of runs) assert.equal(r.frames.length, r.step + 1);
  }
});
test("one-way invisibility does not prevent a physical bite", () => {
  const scene = S.encounter(brain);
  const views = P.pair(scene, 0, brain, { hidden: true });
  assert.deepEqual(outcomes(views), [
    ["second", 20],
    ["second", 22],
  ]);
  assert.ok(views.every((x) => x.frames === null));
});
