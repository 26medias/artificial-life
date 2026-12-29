const test = require("node:test");
const assert = require("node:assert/strict");
const D = require("../docs/detour-world.js");
const { controllers, fields, brains } = require("../docs/detours.json");

test("berry identity and far wood do not reach the walking network", () => {
  for (let i = 0; i < 24; i++) {
    const w = fields.pocket[i];
    const s = D.start(w);
    const a = D.sense(w, s);
    assert.deepEqual(a, D.sense({ ...fields.neither[i], meals: [] }, s));
    assert.equal(a.length, 6);
    assert.deepEqual(a.slice(3), [0, 0, 0]);
    assert.deepEqual(D.sense(w, s, "swap_smell"), [a[0], a[2], a[1], 0, 0, 0]);
  }
  assert.equal(
    D.scent(0, 0, [
      [0, 0, 0.5],
      [0, 1, 1],
    ]),
    1,
  );
  assert.equal(D.contact(0, 0, 1, 0, [[0.3, 0, 0.05, 0.02]]), 0.25);
  assert.equal(D.contact(0, 0, 0, 0, [[0.3, 0, 0.05, 0.02]]), Infinity);
});

test("opposite steering after the first feeler contact", () => {
  const world = fields.pocket[18];
  for (const [seed, meal, turn, changed] of [
    [350101, 72, 27, -1],
    [350102, 79, -27, 2],
  ]) {
    const net = D.compile(controllers[seed].mixed);
    const trip = D.run(world, net);
    const first = trip.rows.find((r) => r.readings[3] || r.readings[4]);
    assert.equal(trip.arrived, meal);
    assert.equal(first.after.t, 9);
    assert.deepEqual(first.readings.slice(3), [1, seed === 350102 ? 1 : 0, 0]);
    const other = D.step(world, first.before, net, "no_touch");
    const rotation = (r) =>
      Math.round((180 * r.decision.turn * D.anatomy.turn) / Math.PI);
    assert.equal(rotation(first), turn);
    assert.equal(rotation(other), changed);
    assert.deepEqual(first.readings.slice(0, 3), other.readings.slice(0, 3));
    assert.deepEqual(first.before, other.before);
    assert.throws(() => D.step(world, trip.last, net), /finished/);
    const grown = controllers[seed].centers;
    assert.equal(grown.length, 101);
    assert.deepEqual(grown[100], net.weights);
    assert.equal(D.run(world, D.compile(grown[0])).arrived, 0);
  }
});

test("a stopped step costs energy and cannot move the body along wood", () => {
  const w = {
    start: [0, 0, 0],
    wood: [[0.16, 0, 0.005, 2]],
    air: [],
    meals: [],
  };
  const step = D.move(w, D.start(w, 1), { turn: 1.5, hidden: [0, 0, 0, 0] });
  assert.deepEqual(
    [step.x, step.y, step.phi, step.bump, step.energy],
    [0, 0, 0.48, 1, 0],
  );
  assert.throws(() => D.move(w, step, { turn: 1 }), RangeError);
  assert.throws(() => D.start({ ...w, air: [[1, 0, -1]] }), RangeError);
  assert.throws(() => D.compile(new Array(48).fill(0)), TypeError);
  assert.throws(() => D.start(w, 1.2), RangeError);
});

test("all follow-up controllers choose a consistent side on the browser fields", () => {
  let upper = 0;
  for (const seed of brains.slice(2)) {
    const net = D.compile(controllers[seed].mixed);
    const side = D.run(fields.pocket[0], net).side;
    upper += Number(side === 1);
    for (const k of ["pocket", "upper", "lower", "neither"]) {
      for (const world of fields[k]) {
        const trip = D.run(world, net, "intact", { record: false });
        const success =
          k === "pocket" || k === (side === 1 ? "upper" : "lower");
        assert.equal(!!trip.arrived, success);
        assert.equal(trip.side, success ? side : 0);
        assert.equal(trip.rows, null);
      }
    }
  }
  assert.equal(upper, 19);
});
