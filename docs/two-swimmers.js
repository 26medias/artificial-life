// Follow an attack with one swimmer or two. The warning is copied once,
// before release. Neither steering network is told which test is running.
"use strict";
const TwoSwimmers = (() => {
  const W =
    typeof module === "undefined" ? PondWorld : require("./pond-world.js");
  const L = typeof module === "undefined" ? PondLab : require("./pond-lab.js");
  const S =
    typeof module === "undefined" ? PondSight : require("./pond-sight.js");
  const offsets = [0, 4, -4, 12, -12];
  const copies = ["empty", "warning", "hidden", "hiddenWarning"];

  function prepare(s, mode) {
    if (
      !copies.includes(mode) ||
      s.bodies.length !== 2 ||
      s.hunter?.target !== s.bodies[0].id ||
      s.hunter.state !== "ready" ||
      !s.recall
    )
      throw Error("Start with two swimmers and a biter aiming at the first.");
    const world = W.clone(s),
      [first, newcomer] = world.bodies;
    const warning = first.memory.book.find((row) =>
      L.matches(row, world.hunter),
    );
    if (
      !warning ||
      newcomer.memory.book.length ||
      newcomer.age !== 0 ||
      newcomer.active === false
    )
      throw Error("Use a familiar biter and a new swimmer.");
    if (mode === "warning" || mode === "hiddenWarning")
      newcomer.memory.book.push(W.clone(warning));
    // active only controls surface visibility in SurfaceEye. The swimmer
    // continues to sense, steer, collide and compete for physical contact.
    if (mode === "hidden" || mode === "hiddenWarning") newcomer.active = false;
    return world;
  }
  function run(start, brain, { snapshot = null, observe = null } = {}) {
    if (
      !start.hunter ||
      start.hunter.state !== "ready" ||
      start.hunter.target !== start.bodies[0]?.id ||
      brain.seed !== start.policy
    )
      throw Error("Choose a return and its own brain.");
    const s = W.clone(start),
      h = s.hunter;
    const frames = snapshot ? [snapshot(s, null)] : null;
    // The first body is evaluated first. Capture actual inputs and outputs
    // without making a second decision or modifying any inputs.
    let sample = null;
    const probe = observe
      ? {
          ...brain,
          step(state, obs, opts) {
            const reply = brain.step(state, obs, opts);
            if (!sample) sample = { obs, command: W.command(reply, brain) };
            return reply;
          },
        }
      : brain;
    W.resolve(s, probe);
    if (observe) observe(sample);
    if (snapshot) frames.push(snapshot(s, frames.at(-1)));
    while (h.state !== "leaving" && h.age < 39) {
      W.advance(s, brain);
      if (snapshot) frames.push(snapshot(s, frames.at(-1)));
    }
    const event = L.hit(s, h.id);
    if (!event || h.state !== "leaving" || h.age < 13 || h.age > 39)
      throw Error("Chase ended without a bite or miss.");
    const outcome =
      event.type === "miss"
        ? "safe"
        : event.body === start.bodies[0].id
          ? "first"
          : event.body === start.bodies[1]?.id
            ? "second"
            : null;
    if (!outcome) throw Error("Unexpected recipient.");
    return { outcome, step: h.age, frames };
  }
  function pair(
    scene,
    offset,
    brain,
    { snapshot = null, hidden = false } = {},
  ) {
    const base = S.place(scene, offset);
    return (hidden ? copies.slice(2) : copies.slice(0, 2)).map((mode) =>
      run(prepare(base, mode), brain, { snapshot }),
    );
  }
  // Indices are elapsed strokes since release. Work from recorded body
  // centers, so no animation, chosen camera scale or labels affect timing.
  function milestones([a, b]) {
    const at = (r, f) => {
      const i = r.frames.findIndex(f);
      return i < 0 ? null : i;
    };
    function touch({ bodies: [u, v] }) {
      return W.distance(u, v) <= u.r + v.r + 1e-9;
    }
    const changed = at(
      a,
      ({ bodies }, i) =>
        b.frames[i] && W.distance(bodies[0], b.frames[i].bodies[0]) > 1e-9,
    );
    return { changed, emptyTouch: at(a, touch), warnedTouch: at(b, touch) };
  }
  return { prepare, run, pair, milestones, copies, offsets };
})();
if (typeof module !== "undefined") module.exports = TwoSwimmers;
