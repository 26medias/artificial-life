"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const M = require("../docs/trip-memory.js");
const {
  controllers,
  fields,
  seeds,
  summary,
} = require("../docs/return-trips.json");
const { experiment } = require("../examples/return-trips.cjs");

test("a single post-trip report changes the next first turn", () => {
  const { arrivals, real, opposite } = experiment();
  assert.deepEqual(arrivals, [59, 54, 58, 57, 0]);
  assert.equal(real.trip.arrived, 103);
  assert.equal(opposite.trip.arrived, 0);
  const a = real.trip.rows[0],
    b = opposite.trip.rows[0];
  assert.deepEqual(a.before, b.before);
  assert.deepEqual(a.readings, b.readings);
  assert.deepEqual(a.before.hidden, [0, 0, 0, 0]);
  assert.equal(a.before.energy, 120);
  assert.ok(Math.abs(a.decision.turn + 0.20256074) < 1e-7);
  assert.ok(Math.abs(b.decision.turn + 0.96986234) < 1e-7);
  assert.deepEqual(
    real.before.map((x) => x.toFixed(2)),
    ["-1.00", "1.00", "-1.00"],
  );
});

test("event update is simultaneous and its readout only changes fast biases", () => {
  const w = Array.from({ length: 85 }, (_, i) => i / 85 - 0.33);
  const brain = M.compile(w);
  const previous = [0.46, -0.11, 0.08];
  const updated = brain.update(previous, false);
  for (let i = 0; i < 3; i++) {
    const k = 49 + 8 * i;
    const dot = (j) => previous.reduce((s, x, n) => s + x * w[k + n + j], 0);
    assert.ok(
      Math.abs(updated[i] - Math.tanh(dot(0) + w[k + 4] - w[k + 3] - dot(5))) <
        1e-14,
    );
  }
  assert.deepEqual(previous, [0.46, -0.11, 0.08]);
  const offsets = brain.biases(updated);
  const copy = w.slice(0, 49);
  for (let i = 0; i < 4; i++) copy[i * 11 + 10] += offsets[i];
  assert.deepEqual(brain.motor(updated).weights, copy);
  w.fill(0);
  assert.notDeepEqual(w, brain.weights);
  assert.deepEqual(M.feedback(brain, previous, true, "miss"), updated);
  assert.deepEqual(M.feedback(brain, previous, true, "erase"), [0, 0, 0]);
  assert.throws(() => brain.update(previous, "meal"));
  assert.throws(() => brain.update([NaN, 0, 0], false));
  assert.throws(() => M.feedback(brain, previous, true, "other"));
  assert.throws(() => M.compile(w.slice(1)));
  assert.throws(() => M.compile(Array(85)));
});

test("paired fields have the same local evidence, and erasure reproduces a fresh walk", () => {
  assert.equal(seeds.length, 27);
  for (const seed of seeds)
    for (const kind of ["steady", "changing"]) {
      const b = M.compile(controllers[seed][kind]);
      const x = fields[seed % fields.length];
      const a = M.visit(b, x.lower, M.initial(), { report: "erase" });
      const c = M.visit(b, x.upper, M.initial());
      assert.deepEqual(a.trip.rows[0], c.trip.rows[0]);
      assert.deepEqual(a.next, M.initial());
      const d = M.visit(b, x.lower, a.next, { record: false });
      assert.equal(d.trip.arrived, a.trip.arrived);
      assert.equal(d.trip.rows, null);
      assert.deepEqual(d.next, b.update([0, 0, 0], !!a.trip.arrived));
    }
});

test("five winners get identical meals even after erasure on every available start", () => {
  const indifferent = summary.individuals.filter((p) => p.changed === 0);
  assert.equal(indifferent.length, 5);
  for (const p of indifferent) {
    assert.ok(p.changing > p.steady);
    assert.equal(p.changing, 50);
    const brain = M.compile(controllers[p.seed].changing);
    for (const x of fields)
      for (const [first, second] of [
        [x.upper, x.lower],
        [x.lower, x.upper],
      ]) {
        let memory = M.initial();
        for (let n = 1; n <= 12; n++) {
          const ground = n < 5 ? first : second;
          const a = M.visit(brain, ground, memory, { record: false });
          const b = M.visit(brain, ground, M.initial(), { record: false });
          assert.equal(!!a.trip.arrived, !!b.trip.arrived);
          memory = a.next;
        }
      }
  }
});
