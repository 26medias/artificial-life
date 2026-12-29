const test = require("node:test");
const assert = require("node:assert/strict");
const C = require("../docs/second-chances.js");
const T = require("../examples/timing.cjs");
const D = require("../docs/pond-decision.js");
const W = require("../docs/pond-world.js");
const release = require("../examples/second-chances.cjs").test;
const waits = require("../tools/quiet_returns.cjs").test;
const brain = T.compile(197017);
test("keep current bodies, memories and sensory histories identical across waits", () => {
  const record = [];
  const before = C.quiet(brain, 87, "before", (r) => record.push(r));
  assert.equal(record.length, 56);
  const after = C.quiet(brain, 87, "after"),
    short = C.quiet(brain, 87, "short");
  for (const s of [before, after]) {
    const target = s.bodies[0].memory;
    assert.deepEqual(target.book, short.bodies[0].memory.book);
    assert.ok(target.pool[3] > 0.83);
    const copy = W.clone(s);
    copy.bodies[0].memory.pool = short.bodies[0].memory.pool;
    assert.deepEqual(copy, short);
  }
  assert.ok(short.bodies[0].memory.pool[3] < 0.12);
  const restored = C.restoreFourth(before, short);
  assert.equal(
    restored.bodies[0].memory.pool[3],
    short.bodies[0].memory.pool[3],
  );
  restored.bodies[0].memory.pool[3] = before.bodies[0].memory.pool[3];
  assert.deepEqual(restored, before);
});
test("the brief exposure, the extra wait and restoring one value reproduce the illustration", () => {
  const q = waits(brain, 87);
  assert.deepEqual(
    [q.short, q.before, q.after, q.beforeRestored, q.afterRestored].map(
      (r) => r.step,
    ),
    [39, -30, -30, 39, 39],
  );
  const rows = C.compare(brain, 87, "before", true, { details: true });
  assert.deepEqual(
    rows.map((r) => r.frames[12].after.pip.speed.toFixed(2)),
    ["0.27", "1.02"],
  );
  for (const row of rows) {
    for (const f of row.frames) {
      const retained = f.state.pool[3] * 0.96;
      const added = (1 - retained) * f.reply.drive[3] * 0.19;
      assert.ok(Math.abs(f.reply.state.pool[3] - retained - added) < 1e-6);
    }
  }
  const pip = waits(T.compile(197011), 87);
  assert.equal(pip.short.step, 39);
  assert.equal(pip.before.step, 39);
});
test("the isolated and uninterrupted lives exchange only the named field once", () => {
  const histories = C.histories(brain, 87),
    before = structuredClone(histories);
  for (const source of C.sources) {
    const other = source === "pond" ? "isolated" : "pond";
    const donor = histories[other].bodies[0];
    for (const mode of C.modes) {
      const changed = C.exchange(histories, source, mode);
      const base = structuredClone(histories[source]);
      const b = base.bodies[0];
      if (mode === "book") b.memory.book = donor.memory.book;
      if (["signals", "both"].includes(mode)) b.memory.pool = donor.memory.pool;
      if (["body", "both"].includes(mode)) {
        b.health = donor.health;
        b.energy = donor.energy;
      }
      const i = ["one", "two", "three", "four"].indexOf(mode);
      if (i >= 0) b.memory.pool[i] = donor.memory.pool[i];
      assert.deepEqual(changed, base);
      if (mode === "delete")
        assert.deepEqual(
          C.run(histories, brain, source, mode),
          D.run(base, brain, "delete"),
        );
    }
  }
  const result = release(brain, 87);
  assert.equal(result.isolated.results.keep, 39);
  assert.equal(result.pond.results.keep, -26);
  assert.equal(result.isolated.results.four, -32);
  assert.equal(result.pond.results.four, 39);
  assert.deepEqual(histories, before);
  histories.pond.seed = 1;
  assert.throws(() => C.exchange(histories, "isolated", "book"));
  assert.throws(() => C.quiet(brain, 87, "inside"));
});
test("an overwritten warning is ineligible in both histories", () => {
  assert.equal(C.histories(brain, 43124), null);
  assert.deepEqual(release(brain, 43124), { seed: 43124, eligible: false });
});
