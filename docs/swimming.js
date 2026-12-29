// Load an actual training stage. There is no fitting or interpolating here.
// Python exports just the connections that were adjusted during the second
// training phase. The encoder, movement basis and internal dynamics stay fixed.
"use strict";
const Swimming = (() => {
  const C =
    typeof module === "undefined"
      ? CreatureBrain
      : require("./creature-brain.js");
  const W =
    typeof module === "undefined" ? PondWorld : require("./pond-world.js");
  const D =
    typeof module === "undefined"
      ? PondDecision
      : require("./pond-decision.js");

  function compile(model, archive, updates, wasm) {
    if (
      archive.format !== "artificial-life/swimming/1" ||
      model.seed !== archive.seed ||
      !Number.isInteger(updates) ||
      !Object.hasOwn(archive.stages, updates)
    )
      throw Error(
        "The swimmer and training stage must belong to the same run.",
      );
    const stage = archive.stages[updates];
    const names = Object.keys(model.weights).filter((k) =>
      /^(features|attend|regulator\.network|steer|rest)\./.test(k),
    );
    if (
      Object.keys(stage).length !== names.length ||
      !names.every((k) => Object.hasOwn(stage, k))
    )
      throw Error("Expected one complete set of adjusted connections.");
    return C.compile(
      { ...model, weights: { ...model.weights, ...stage } },
      wasm,
    );
  }

  // Give every network the same brief encounter. Hold the body still.
  // Only the neural state advances. It has no record of any other contact.
  function prepare(
    brain,
    seed,
    { where = null, before = 0, after = 0, record = null } = {},
  ) {
    if (
      ![before, after].every((n) => Number.isInteger(n) && n >= 0 && n <= 192)
    )
      throw RangeError(
        "Use at most 192 quiet decisions on each side of the bite.",
      );
    const world = W.create(brain, { seed, weather: false });
    world.fruit = [];
    const b = world.bodies[0];
    Object.assign(b, {
      x: W.width / 2,
      y: W.height / 2,
      energy: 0.65,
      health: 0.65,
      phi: 0,
    });
    function advance() {
      b.memory = W.decide(world, b, brain).memory;
      if (record) record(b.memory.pool.slice());
    }
    for (let i = 0; i < before; i++) advance();
    W.raid(world, { x: b.x + b.r + 0.255, y: b.y });
    advance();
    b.feedback = [0, 1];
    b.lastTouch = world.hunter.material.slice();
    world.hunter = null;
    for (let i = 0; i < 7 + after; i++) {
      advance();
      b.lastTouch = Array(6).fill(0);
      b.feedback = [0, 0];
    }
    world.events = [];
    W.raid(world, where);
    return world;
  }
  function pair(
    brain,
    seed,
    { details = false, where = null, snapshot = null } = {},
  ) {
    const before = prepare(brain, seed, { where });
    return ["full", "delete"].map((mode) =>
      D.run(before, brain, mode, { details, snapshot }),
    );
  }
  return { compile, prepare, pair };
})();
if (typeof module !== "undefined") module.exports = Swimming;
