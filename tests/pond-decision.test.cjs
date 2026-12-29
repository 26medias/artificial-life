const test = require("node:test");
const assert = require("node:assert/strict");
const L = require("../docs/pond-lab.js");
const W = require("../docs/pond-world.js");
const D = require("../docs/pond-decision.js");
const { compile, controllers } = require("../examples/timing.cjs");
const brain = compile(197011);

test("lookups can be interrupted without erasing a warning or another contact", () => {
  const before = D.opening(brain);
  const snapshot = structuredClone(before);
  const runs = {};
  for (const [mode, [outcome, step]] of Object.entries({
    full: ["miss", 39],
    never: ["bite", 22],
    aim: ["bite", 27],
    rush: ["miss", 39],
    gap: ["bite", 27],
    first: ["bite", 22],
  })) {
    const row = D.run(before, brain, mode, { details: true });
    runs[mode] = row;
    assert.equal(row.outcome, outcome);
    assert.equal(row.step, step);
    assert.equal(row.frames.length, step);
    for (const f of row.frames) {
      assert.equal(f.read, D.modes[mode](f.n));
      assert.deepEqual(f.reply.state.book, before.bodies[0].memory.book);
      assert.equal(
        f.read,
        Math.max(...f.reply.records.filter((_, i) => i % 3 === 1)) > 0.9,
      );
    }
  }
  assert.deepEqual(runs.gap.frames.slice(0, 12), runs.full.frames.slice(0, 12));
  assert.deepEqual(
    runs.rush.frames.slice(0, 12),
    runs.never.frames.slice(0, 12),
  );
  assert.deepEqual(runs.first.frames[0], runs.full.frames[0]);
  assert.deepEqual(
    runs.gap.frames.slice(12, 24),
    runs.aim.frames.slice(12, 24),
  );
  assert.deepEqual(before, snapshot);
});

test("probe changes a single lookup and keeps the incoming senses and life fixed", () => {
  const before = D.opening(brain);
  const run = D.run(before, brain, "full", { details: true });
  const snapshot = structuredClone(run);
  for (const f of run.frames) {
    const on = D.probe(brain, f, true),
      off = D.probe(brain, f, false);
    assert.deepEqual(on.reply, f.reply);
    assert.deepEqual(on.reply.encoded, off.reply.encoded);
    assert.equal(on.reply.encoded.length, 64 * 16);
    for (const k of ["speed", "vx", "vy", "phi", "effort"])
      assert.equal(on.body[k], f.after.pip[k]);
  }
  const gap = (f) =>
    (Math.abs(
      W.turn(
        D.probe(brain, f, true).target.direction,
        D.probe(brain, f, false).target.direction,
      ),
    ) *
      180) /
    Math.PI;
  assert.ok(gap(run.frames[0]) < 1);
  assert.equal(Math.round(gap(run.frames[12])), 150);
  assert.deepEqual(run, snapshot);
});

test("the intervention reproduces the uninstrumented pond in all eight networks", () => {
  for (const policy of controllers) {
    const b = compile(policy),
      l = new L.Life(b);
    while (l.world.tick < 240) l.step();
    const record = l.forBody(1);
    const start = D.opening(b);
    if (!record) {
      assert.equal(start, null);
      continue;
    }
    assert.deepEqual(start, record.before);
    const pair = L.compare(record, b);
    for (const [k, mode] of ["full", "never"].entries()) {
      const row = D.run(start, b, mode, { details: true });
      assert.equal(row.outcome, pair[k].result.type);
      assert.equal(row.step, pair[k].result.tick - D.start + 1);
      for (const f of row.frames) {
        const base = pair[k].frames[f.n].bodies[0];
        for (const field of ["x", "y", "health"])
          assert.equal(f.after.pip[field], base[field]);
      }
    }
  }
});
test("a visually similar meal can replace the warning", () => {
  const l = new L.Life(brain, 41104);
  while (l.world.tick < 192) l.step();
  const s = l.world;
  assert.ok(s.events.find((e) => e.type === "bite"));
  assert.equal(D.opening(brain, s.seed), null);
  assert.deepEqual(
    s.bodies[0].memory.book.map((e) => e.effect),
    [[1, 0]],
  );
  assert.ok(
    s.coats.hunter.reduce((sim, x, i) => sim + x * s.coats.fruit[i], 0) > 0.9,
  );
});
