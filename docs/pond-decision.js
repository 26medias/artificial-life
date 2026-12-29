// Temporarily hide just one entry during a return. The neural policy never
// receives the intervention schedule, pursuit time, or the world snapshot.
"use strict";
const PondDecision = (() => {
  const W =
    typeof module === "undefined" ? PondWorld : require("./pond-world.js");
  const L = typeof module === "undefined" ? PondLab : require("./pond-lab.js");
  const start = W.hz * 16,
    end = W.hz * 3.25;
  const modes = {
    full: () => true,
    never: () => false,
    first: (n) => n === 1,
    aim: (n) => n <= W.hz,
    rush: (n) => n > W.hz,
    gap: (n) => n <= W.hz || n > W.hz * 2,
  };
  function opening(brain, seed = 87) {
    const life = new L.Life(brain, seed);
    while (life.world.tick < start) life.step();
    // A pre-contact snapshot taken by the normal replay machinery. Only
    // worlds with an actual earlier bite and a matching entry qualify.
    const before = life.pending?.before ?? null;
    if (
      before &&
      (before.tick !== start ||
        before.bodies.length !== 1 ||
        before.attacks !== 2 ||
        before.hunter.age !== 0)
    )
      throw Error("Unexpected state for the second approach.");
    return before;
  }
  function vector(brain, reply) {
    const { x, y } = W.command(reply, brain);
    return { x, y, length: Math.hypot(x, y), direction: Math.atan2(y, x) };
  }
  // Store just what the drawings need. Angle and velocity can lag far behind
  // the requested stroke. None of the positions below are inputs to step().
  function pose(s) {
    const { x, y, phi, vx, vy, effort, speed, r, rest, genes, health } =
      s.bodies[0];
    const { x: hx, y: hy, phi: ha, r: hr } = s.hunter;
    return {
      pip: {
        x,
        y,
        phi,
        vx,
        vy,
        effort,
        speed,
        r,
        rest,
        genes: [...genes],
        health,
      },
      hunter: { x: hx, y: hy, phi: ha, r: hr },
      fruit: s.fruit.map(({ x, y, r }) => ({ x, y, r })),
    };
  }
  function run(before, brain, mode, { details = false, snapshot = null } = {}) {
    if (!before || before.bodies.length !== 1 || before.policy !== brain.seed)
      throw Error("Choose an opening with one swimmer and the correct brain.");
    if (!Object.hasOwn(modes, mode) && mode !== "delete")
      throw Error("Unknown memory schedule.");
    const s = W.clone(before),
      id = s.hunter.id,
      swimmer = s.bodies[0];
    const entry = swimmer.memory.book.find((e) => L.matches(e, s.hunter));
    if (!entry) throw Error("The first bite is missing from memory.");
    if (mode === "delete") L.forget(s);
    let n = 0,
      first = null,
      calls = 0;
    const frames = [];
    const samples = snapshot ? [snapshot(s, null)] : null;
    // Keep the very same step implementation. Only lookup of the entry
    // selected above can be interrupted. Stop at the first bite or miss.
    const probe = {
      ...brain,
      step(state, obs, options) {
        calls++;
        const open = mode !== "delete" && modes[mode](n);
        const reply = brain.step(state, obs, {
          ...options,
          omitRecord: open ? null : entry,
          diagnostics: details,
        });
        if (n === 1) first = vector(brain, reply);
        if (details)
          frames.push({
            n,
            read: open && state.book.includes(entry),
            before: pose(s),
            state,
            obs,
            reply,
            target: vector(brain, reply),
          });
        return reply;
      },
    };
    for (n = 1; n <= end; n++) {
      if (n === 1) W.resolve(s, probe);
      else W.advance(s, probe);
      if (calls !== n) throw Error("Expected exactly one decision per step.");
      if (details) frames.at(-1).after = pose(s);
      if (snapshot) samples.push(snapshot(s, samples.at(-1)));
      const event = s.events.find(
        (e) => e.item === id && (e.type === "bite" || e.type === "miss"),
      );
      if (event) {
        if (event.tick !== before.tick + n - 1 || event.body !== swimmer.id)
          throw Error("Encounter resolved for a different swimmer or step.");
        const row = { outcome: event.type, step: n, first, frames };
        if (snapshot) row.samples = samples;
        return row;
      }
    }
    throw Error("The second encounter did not resolve.");
  }
  // Counterfactual at one instant. Pass the same observation and incoming
  // state to each copy. Do not carry any changes into the next decision.
  function probe(brain, frame, read = true) {
    const entry = frame.state.book.find((e) => e.effect[1] > 0);
    if (!entry) throw Error("Choose a frame after Pip’s first bite.");
    const reply = brain.step(frame.state, frame.obs, {
      diagnostics: true,
      omitRecord: read ? null : entry,
    });
    const target = vector(brain, reply);
    const body = { ...frame.before.pip };
    body.rest = Math.max(0, body.rest - 1);
    W.muscles(body, target);
    return { read, reply, target, body };
  }
  return { opening, run, probe, modes, start, end };
})();
if (typeof module !== "undefined") module.exports = PondDecision;
