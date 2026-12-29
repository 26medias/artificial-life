// Bring the same biter back after two different histories. A substitution
// happens once, before release, and only between copies of the same network.
"use strict";
const SecondChances = (() => {
  const W =
    typeof module === "undefined" ? PondWorld : require("./pond-world.js");
  const D =
    typeof module === "undefined"
      ? PondDecision
      : require("./pond-decision.js");
  const S = typeof module === "undefined" ? Swimming : require("./swimming.js");
  const L = typeof module === "undefined" ? PondLab : require("./pond-lab.js");
  const modes = [
    "keep",
    "signals",
    "book",
    "body",
    "both",
    "one",
    "two",
    "three",
    "four",
    "delete",
  ];
  const sources = ["isolated", "pond"];
  function histories(brain, seed) {
    const pond = D.opening(brain, seed);
    if (!pond) return null;
    const isolated = S.prepare(brain, seed);
    if (
      !isolated.hunter.material.every(
        (x, i) => x === pond.hunter.material[i],
      ) ||
      sources.some((k) => {
        const s = k === "isolated" ? isolated : pond;
        return !s.bodies[0].memory.book.some((e) => L.matches(e, s.hunter));
      })
    )
      throw Error("Both histories need the same familiar biter");
    return { isolated, pond };
  }
  function exchange(worlds, source, mode) {
    if (!worlds || !sources.includes(source) || !modes.includes(mode))
      throw Error("Choose a history and a known intervention");
    const before = worlds[source],
      after = W.clone(before);
    const other = worlds[source === "pond" ? "isolated" : "pond"];
    if (other.seed !== before.seed || other.policy !== before.policy)
      throw Error("Match the two animals first");
    const b = after.bodies[0],
      v = other.bodies[0];
    if (mode === "signals" || mode === "both")
      b.memory.pool = v.memory.pool.slice();
    if (mode === "body" || mode === "both") {
      b.energy = v.energy;
      b.health = v.health;
    }
    if (mode === "book") b.memory.book = W.clone(v.memory.book);
    const i = ["one", "two", "three", "four"].indexOf(mode);
    if (i >= 0) b.memory.pool[i] = v.memory.pool[i];
    return after;
  }
  function run(worlds, brain, source, mode, options) {
    const input = exchange(worlds, source, mode);
    return D.run(input, brain, mode === "delete" ? "delete" : "full", options);
  }
  // The number of neural decisions changes. The body and host clock wait.
  function quiet(brain, seed, delay, record = null) {
    if (!["short", "before", "after"].includes(delay))
      throw RangeError("Choose when to add the quiet period.");
    return S.prepare(brain, seed, {
      before: delay === "before" ? 48 : 0,
      after: delay === "after" ? 48 : 0,
      record,
    });
  }
  function restoreFourth(long, short) {
    if (long.seed !== short.seed || long.policy !== short.policy)
      throw Error("Use matched histories.");
    const copy = W.clone(long);
    copy.bodies[0].memory.pool[3] = short.bodies[0].memory.pool[3];
    return copy;
  }
  // Keep the scene, body, memory and other signals in the receiving
  // world intact. The fourth value is replaced once at the return.
  function compare(
    brain,
    seed,
    delay = "before",
    restore = false,
    options = {},
  ) {
    if (!["before", "after"].includes(delay))
      throw Error("Choose a time to wait.");
    const a = quiet(brain, seed, "short"),
      b = quiet(brain, seed, delay);
    const starts = restore ? [b, restoreFourth(b, a)] : [a, b];
    return starts.map((s) => ({
      start: s.bodies[0].memory.pool.slice(),
      ...D.run(s, brain, "full", options),
    }));
  }
  return {
    modes,
    sources,
    histories,
    exchange,
    run,
    quiet,
    restoreFourth,
    compare,
  };
})();
if (typeof module !== "undefined") module.exports = SecondChances;
