// A matched comparison of earlier experience and current need.
// The controller, retina, body, collision detection and water are the pond's.
"use strict";
const FireflyWorld = (() => {
  const W =
    typeof module === "undefined" ? PondWorld : require("./pond-world.js");
  const duration = 4 * W.hz,
    radius = 2.2;
  const modes = ["same", "new", "hidden"];
  const levels = [22, 35, 50, 65, 85];
  const center = { x: W.width / 2, y: W.height / 2 };
  const at = (angle) => ({
    x: center.x + radius * Math.cos(angle),
    y: center.y + radius * Math.sin(angle),
  });
  function prepare(brain, seed, history) {
    if (!["food", "sting"].includes(history))
      throw new RangeError("Choose food or sting");
    const s = W.create(brain, { seed, weather: false });
    s.fruit = [];
    s.events = [];
    const b = s.bodies[0];
    Object.assign(b, center, { phi: 0, energy: 0.65, health: 0.65 });
    // The animal is held still at contact. No swimming, births, replenishment
    // or energy changes occur during these eight controlled sensory frames.
    W.apply(s, brain, { type: "light", x: b.x + 0.32, y: b.y });
    b.memory = W.decide(s, b, brain).memory;
    b.lastTouch = s.light.material.slice();
    b.feedback = history === "food" ? [1, 0] : [0, 1];
    s.light = null;
    s.events = [];
    for (let i = 0; i < 7; i++) {
      b.memory = W.decide(s, b, brain).memory;
      b.lastTouch = Array(6).fill(0);
      b.feedback = [0, 0];
    }
    if (
      b.memory.book.length !== 1 ||
      !W.known(b, { material: s.coats.light })?.[history === "food" ? 0 : 1]
    )
      throw Error("The contact did not enter memory");
    return s;
  }
  function start(prepared, { energy = 65, mode = "same", where = at(0) } = {}) {
    if (
      !Number.isFinite(energy) ||
      energy < 10 ||
      energy > 100 ||
      !modes.includes(mode)
    )
      throw new RangeError(
        "Use an energy percentage and a known return condition",
      );
    const s = W.clone(prepared),
      b = s.bodies[0];
    b.energy = energy / 100;
    s.recall = mode !== "hidden";
    W.apply(s, {}, { type: "light", x: where.x, y: where.y });
    s.light.probe = true;
    if (mode === "new") {
      s.light.material = s.coats.light.map(
        (_, i) => (i % 2 ? 1 : -1) * s.coats.light[i ^ 1],
      );
      s.light.recolored = true;
    }
    return s;
  }
  function run(prepared, brain, options = {}, snapshot = null) {
    const s = start(prepared, options),
      b = s.bodies[0];
    const origin = W.distance(s.light, b),
      target = { x: s.light.x, y: s.light.y };
    let progress = null;
    const frames = snapshot ? [snapshot(s, null)] : [];
    while (s.light && s.tick < duration) {
      W.advance(s, brain);
      if (s.tick === W.hz) progress = origin - W.distance(target, b);
      if (snapshot) frames.push(snapshot(s, frames.at(-1)));
    }
    if (
      !s.bodies.length ||
      s.bodies.length !== 1 ||
      (!s.light && s.events.at(-1).type !== "met")
    )
      throw Error("Unexpected history during return");
    return {
      contact: !s.light,
      steps: s.tick,
      progress,
      distance: W.distance(target, b),
      frames,
    };
  }
  return { prepare, start, run, center, duration, at, radius, modes, levels };
})();
if (typeof module !== "undefined") module.exports = FireflyWorld;
