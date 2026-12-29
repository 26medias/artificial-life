// Inspect one real decision. Keep the observer's list of surfaces, colors
// and labels out of the input to the network. Works without a renderer.
"use strict";
const PondSight = (() => {
  const W =
    typeof module === "undefined" ? PondWorld : require("./pond-world.js");

  // Start from a snapshot between steps, after any user actions. Include
  // the next automatic arrivals, exactly as the living pond will.
  function upcoming(world, brain) {
    return W.beginStep(W.clone(world), brain);
  }

  function sample(s, b, brain, optical) {
    const sources = [];
    const obs = W.sense(s, b, brain, optical, sources);
    const reply = brain.step(b.memory, obs, { blockRecall: !s.recall });
    const push = W.command(reply, brain);
    // Match the pause after feeding that the body applies before a stroke.
    const body = { ...b, rest: Math.max(0, b.rest - 1) };
    W.muscles(body, push);
    const rays = sources.map((p, i) => ({
      source: p,
      index: i,
      angle: Math.atan2(brain.axes[2 * i + 1], brain.axes[2 * i]),
      lit: obs.spectrum.subarray(6 * i, 6 * i + 6).some((x) => x !== 0),
      weight: reply.attention[i],
    }));
    return {
      obs,
      reply,
      rays,
      command: {
        ...push,
        strength: Math.hypot(push.x, push.y),
        angle: Math.atan2(push.y, push.x),
      },
      heading: body.phi,
      speed: body.speed,
    };
  }

  // This is the same input instant as W.resolve, before movement. Removing
  // one surface requires tracing all rays again, including what's behind it.
  function inspect(s, id, brain, requested = null) {
    if (brain.seed !== s.policy)
      throw Error("Use the brain that belongs to this pond.");
    const b = s.bodies.find((x) => x.id === id);
    if (!b) throw Error("Choose a swimmer living in this scene.");
    const all = W.surfaces(s);
    const view = sample(s, b, brain, all);
    const surfaces = [];
    for (const p of all) {
      if (p === b) continue;
      const kind =
        p === s.hunter
          ? "hunter"
          : p === s.light
            ? "light"
            : s.bodies.includes(p)
              ? "body"
              : "fruit";
      const raw = view.rays.filter((r) => r.source === p);
      const lit = raw.filter((r) => r.lit);
      surfaces.push({
        kind,
        key: kind + "-" + p.id,
        p,
        raw: raw.length,
        indices: lit.map((r) => r.index),
        weight: lit.reduce((n, r) => n + r.weight, 0),
      });
    }
    const item =
      requested == null
        ? surfaces.reduce((a, r) => (!a || r.weight > a.weight ? r : a), null)
        : surfaces.find((t) => t.key === requested);
    if (!item && requested != null)
      throw Error("Choose a surface in the current view.");
    const result = { body: b, view, surfaces, item };
    if (!item) return result;
    const without = sample(
      s,
      b,
      brain,
      all.filter((p) => p !== item.p),
    );
    const a = view.command,
      c = without.command;
    const bearing = W.angle(b, item.p);
    const project = (m) => m.x * Math.cos(bearing) + m.y * Math.sin(bearing);
    return {
      ...result,
      without,
      sameImage: view.obs.spectrum.every(
        (x, j) => x === without.obs.spectrum[j],
      ),
      toward: project(a),
      missingToward: project(c),
      change: Math.hypot(a.x - c.x, a.y - c.y),
      // The body keeps its heading when the request is too small.
      angle:
        a.strength > 0.025 && c.strength > 0.025
          ? Math.abs(W.turn(a.angle, c.angle))
          : null,
    };
  }

  // One offset unit is the angular separation between adjacent receptors.
  function position(b, bearing, offset) {
    const angle = bearing + (offset * Math.PI) / 32;
    return { x: b.x + 1.4 * Math.cos(angle), y: b.y + 1.4 * Math.sin(angle) };
  }
  function setup(world, brain) {
    if (
      world.policy !== brain.seed ||
      !world.hunter ||
      world.bodies.length !== 1
    )
      throw Error("Choose one swimmer and a biter.");
    const s = W.clone(world);
    const b = s.bodies[0],
      h = s.hunter;
    const bearing = W.angle(b, h);
    W.apply(s, brain, { type: "hatch", ...position(b, bearing, 0) });
    return { start: s, bearing, key: "hunter-" + h.id };
  }
  // A selected illustration. Freeze the pond just before the first
  // stroke of the return charge. Place a second swimmer on a circular arc.
  function encounter(brain) {
    const world = W.create(brain, { seed: 87 });
    while (world.tick < 17 * W.hz - 1) W.advance(world, brain);
    const s = upcoming(world, brain),
      h = s.hunter;
    if (!h || h.age !== W.hz || h.state !== "ready" || s.bodies.length !== 1)
      throw Error("Expected the return charge in pond 87.");
    return setup(s, brain);
  }
  function place(scene, offset) {
    if (!Number.isFinite(offset) || Math.abs(offset) > 12)
      throw RangeError("Use at most twelve eye directions on either side.");
    const s = W.clone(scene.start);
    Object.assign(s.bodies[1], position(s.bodies[0], scene.bearing, offset));
    return s;
  }
  return { upcoming, inspect, encounter, place, setup, position };
})();
if (typeof module !== "undefined") module.exports = PondSight;
