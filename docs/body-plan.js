// A body plan selects physical mounting points, movement and contact recall.
// Changing the shape must not change the noise on any retained receptor.
"use strict";
const BodyPlan = (() => {
  const sim =
    typeof module === "undefined" ? BloomWorld : require("./bloom-world.js");
  const original = Object.freeze({
    arms: "10101010",
    reach: 1.2,
    walk: false,
    recall: true,
    version: 1,
  });
  const reaches = Object.freeze([0.8, 1.2, 1.8]);
  function validate(plan) {
    if (
      !plan ||
      typeof plan !== "object" ||
      plan.version !== 1 ||
      Object.keys(plan).length !== 5 ||
      typeof plan.arms !== "string" ||
      !/^[01]{8}$/.test(plan.arms) ||
      !plan.arms.includes("1") ||
      !reaches.includes(plan.reach) ||
      typeof plan.walk !== "boolean" ||
      typeof plan.recall !== "boolean"
    )
      throw new TypeError("Use a saved body plan with at least one arm.");
    return plan;
  }
  const mounts = (plan) =>
    Array.from(validate(plan).arms, (v, i) => (v === "1" ? i : -1)).filter(
      (x) => x !== -1,
    );
  function build(data, extra, plan, index = data.example) {
    const slots = mounts(plan);
    const w = sim.load(data, index),
      info = extra.worlds[index];
    if (!info || extra.version !== 1 || extra.seed !== data.seed)
      throw new TypeError("These mounts need the same shores as Nori.");
    const between = sim.array(info.between, w.steps * 4 * 6);
    const noise = [];
    for (let t = 0; t < w.steps; t++)
      for (const slot of slots) {
        const samples = slot % 2 ? between : w.noise;
        const start = (t * 4 + (slot >> 1)) * 6;
        for (let j = start; j < start + 6; j++) noise.push(samples[j]);
      }
    const offsets = slots.map((i) => info.points[plan.reach][i].slice());
    return { ...w, offsets, noise, slots };
  }
  function tryBody(data, extra, brain, plan, index) {
    const world = build(data, extra, plan, index);
    const rows = sim.run(world, brain, {
      walk: plan.walk,
      recall: plan.recall,
    });
    const last = rows.at(-1);
    const reason = last.alive
      ? "alive"
      : last.after[0] === 0
        ? "out of energy"
        : "too injured";
    return { world, rows, reason, alive: last.alive, length: rows.length };
  }
  function test(data, extra, brain, plan) {
    const runs = data.worlds.map((_, i) =>
      tryBody(data, extra, brain, plan, i),
    );
    return {
      runs,
      mean: runs.reduce((s, x) => s + x.length, 0) / runs.length,
      survived: runs.filter((x) => x.alive).length,
    };
  }
  // Keep the prefix, later chance draws and all habitat noise. At this one
  // decision, a whole interval of draws picks the same action. One real
  // continuation per nonempty interval therefore covers every possible draw.
  function alternatives(brain, run, t) {
    const { rows, world } = run;
    if (!Number.isInteger(t) || !rows[t])
      throw new RangeError("Choose a step in this life.");
    const { before, probabilities, canRecall, walk, growth } = rows[t];
    const parts = [];
    let sum = 0,
      lo = 0;
    for (const [action, p] of probabilities.entries()) {
      sum += p;
      const hi =
        action === probabilities.length - 1 ? 1 : Math.min(1, Math.fround(sum));
      if (hi <= lo) continue;
      const copy = { ...world, draws: world.draws.slice() };
      copy.draws[t] = (lo + hi) / 2;
      const life = rows.slice(0, t);
      let at = before;
      while (at.t < world.steps && at.alive) {
        const row = sim.step(copy, brain, at, {
          walk,
          recall: canRecall,
          growth,
        });
        life.push(row);
        at = row.next;
      }
      if (life[t].action !== action) throw Error("Choice outside its interval");
      const reason = at.alive
        ? "alive"
        : at.stores[0] === 0
          ? "out of energy"
          : "too injured";
      parts.push({
        lo,
        hi,
        action,
        alive: at.alive,
        length: life.length,
        reason,
        rows: life,
      });
      lo = hi;
    }
    return parts;
  }
  function atDraw(parts, x) {
    if (!Number.isFinite(x) || x < 0 || x >= 1)
      throw new RangeError("Draw must be between zero and one, excluding one.");
    return parts.find((p) => p.lo <= x && x < p.hi);
  }
  return {
    validate,
    mounts,
    original,
    reaches,
    build,
    tryBody,
    test,
    alternatives,
    atDraw,
  };
})();
if (typeof module !== "undefined") module.exports = BodyPlan;
