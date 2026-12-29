// Feeding tips on a periodic 8 x 8 field. Only observe() talks to
// the policy. The host owns the ground, stores and movement after each meal.
"use strict";
const BloomWorld = (() => {
  const f = Math.fround;
  const wrap = (x) => f(((x % 8) + 8) % 8);
  const reach = (position, offset) =>
    position.map((x, i) => wrap(f(x + offset[i])));
  const address = ([x, y]) => (Math.floor(x) % 8) * 8 + (Math.floor(y) % 8);
  const clamp = (x) => Math.max(0, Math.min(12, x));
  function array(text, n) {
    const bytes = Uint8Array.from(atob(text), (x) => x.charCodeAt(0));
    if (bytes.length !== n * 4) throw new TypeError("Unexpected habitat size");
    const view = new DataView(bytes.buffer);
    return Array.from({ length: n }, (_, i) => view.getFloat32(i * 4, true));
  }
  function load(data, index = data.example) {
    const raw = data.worlds[index];
    if (!raw || data.version !== 1) throw new TypeError("Unknown habitat");
    return {
      ...raw,
      index,
      steps: data.steps,
      texture: array(raw.texture, 64 * 6),
      noise: array(raw.noise, data.steps * 4 * 6),
      draws: array(raw.draws, data.steps),
    };
  }
  function start(habitat, brain) {
    return {
      position: habitat.position.slice(),
      stores: habitat.stores.slice(),
      alive: true,
      stock: Array(64).fill(5),
      feedback: [0, 0],
      state: brain ? brain.initial() : null,
      t: 0,
    };
  }
  function tips(world, position) {
    return world.offsets.map((offset) => reach(position, offset));
  }
  function observe(world, s) {
    const cells = tips(world, s.position).map(address);
    const sites = cells.map((cell, i) =>
      Array.from({ length: 6 }, (_, k) =>
        f(
          world.texture[cell * 6 + k] +
            world.noise[(s.t * cells.length + i) * 6 + k],
        ),
      ),
    );
    return {
      sites,
      internal: s.stores.map((x) => f(x / 12)),
      feedback: s.feedback.slice(),
    };
  }
  function step(world, brain, s, options = {}) {
    if (!s.alive || s.t >= world.steps)
      throw new RangeError("This life has ended");
    const obs = observe(world, s);
    const decision = brain.step(s.state, obs, world.draws[s.t], {
      recall: options.recall ?? true,
    });
    return { ...resolve(world, s, decision, options), sites: obs.sites };
  }
  // Shared physical transition for live decisions and archived commands.
  function resolve(
    world,
    s,
    decision,
    { walk = false, recall = true, growth = 0.25, drift = false } = {},
  ) {
    if (!s.alive || s.t >= world.steps)
      throw new RangeError("This life has ended");
    if (!Number.isFinite(growth) || growth < 0 || growth > 1)
      throw new RangeError("Supply a fraction from zero to one");
    const { action } = decision;
    if (
      !Number.isInteger(action) ||
      action < 0 ||
      action > world.offsets.length
    )
      throw new RangeError("Invalid intake action");
    const points = tips(world, s.position);
    const contact = action ? points[action - 1] : s.position.slice();
    const cell = address(contact);
    const received = action ? f(f(s.stock[cell] / 5) * 5) : 0;
    const safe = world.harmless[cell],
      damage = received * (1 - safe);
    const feedback = received ? [safe, 1 - safe] : [0, 0];
    const replenished = s.stock.map((value, i) => {
      const left = action && cell === i ? 0 : value;
      return f(left + f(growth * f(5 - left)));
    });
    const stock = drift
      ? replenished.slice(-8).concat(replenished.slice(0, -8))
      : replenished;
    const after = [
      clamp(f(f(s.stores[0] + received) - 2)),
      clamp(f(f(s.stores[1] + 1) - damage)),
    ];
    const position = walk ? contact : s.position;
    const alive = after.every((x) => x > 0);
    const next = {
      position,
      stores: after,
      alive,
      stock,
      feedback,
      state: decision.state,
      t: s.t + 1,
    };
    return {
      ...decision,
      contact,
      received,
      damage,
      after,
      alive,
      before: s,
      next,
      food: points.map((p) => s.stock[address(p)]),
      walk,
      canRecall: recall,
      growth,
      drift,
    };
  }
  function run(world, brain, options = {}) {
    let s = start(world, brain);
    const rows = [];
    while (s.alive && s.t < world.steps) {
      const row = step(
        world,
        brain,
        s,
        typeof options === "function" ? options(s.t) : options,
      );
      rows.push(row);
      s = row.next;
    }
    return rows;
  }
  // Keep the complete history to a selected decision. Reverse access to
  // contact memory only there, then let the two lives diverge freely.
  function branch(world, brain, rows, t) {
    if (!Number.isInteger(t) || !rows[t])
      throw new RangeError("Choose a decision in this life");
    const { walk, canRecall, growth, drift, before } = rows[t];
    const path = rows.slice(0, t);
    let s = before;
    while (s.alive && s.t < world.steps) {
      const row = step(world, brain, s, {
        walk,
        growth,
        drift,
        recall: s.t === t ? !canRecall : canRecall,
      });
      path.push(row);
      s = row.next;
    }
    return path;
  }
  return {
    load,
    start,
    observe,
    tips,
    address,
    step,
    run,
    branch,
    array,
    resolve,
  };
})();
if (typeof module !== "undefined") module.exports = BloomWorld;
