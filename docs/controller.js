// Single-NPC API for games. All state is JSON serializable. Share weights, never state.
const Forager = (() => {
  const neural =
    typeof module !== "undefined"
      ? require("./sim.js")
      : { infer, contactUpdate };
  function readRisk(m, hue, mode) {
    if (mode === "blocked") return 0;
    if (mode === "slot") return m.last === hue ? 1 : 0;
    const p = m.risk[hue > 0 ? 1 : 0];
    return mode === "binary" ? Number(p > 0.5) : p;
  }

  function frame(a, other, dx, dy) {
    const range = other ? Math.hypot(other.x - a.x, other.y - a.y) : 2;
    const ex = other ? (other.x - a.x) / (range || 1) : Math.cos(a.heading);
    const ey = other ? (other.y - a.y) / (range || 1) : Math.sin(a.heading);
    const vx = a.vx * ex + a.vy * ey,
      vy = a.vy * ex - a.vx * ey;
    const closing = other ? vx - other.vx * ex - other.vy * ey : 0;
    return {
      ex,
      ey,
      other,
      obs: {
        d: range - 1,
        c: closing * 8,
        hue: other?.hue ?? 0,
        x: Math.tanh(dx * ex + dy * ey),
        y: Math.tanh(dy * ex - dx * ey),
        vx,
        vy,
        food: a.food,
        energy: a.energy,
        pain: a.pain,
      },
    };
  }

  function decide(
    policy,
    brain,
    memory,
    { ex, ey, other, obs },
    mode,
    retention,
  ) {
    const out = neural.infer(
      policy,
      brain,
      obs,
      (h) =>
        other
          ? readRisk(memory, other.hue, mode) *
            Math.exp(-2 * (h - other.hue) ** 2)
          : 0,
      "full",
      retention,
    );
    return { ...out, move: [ex * out.u - ey * out.w, ey * out.u + ex * out.w] };
  }
  function learn(weights, memory, cue, hurt) {
    return {
      ...neural.contactUpdate(weights, memory.hidden, cue, hurt),
      last: hurt ? cue : memory.last,
    };
  }
  function create({ policy, contact, mode = "slot", retention = 0.8, state }) {
    if (
      !policy ||
      !contact ||
      !["slot", "gru", "binary", "blocked"].includes(mode) ||
      !(retention >= 0 && retention <= 1)
    )
      throw Error("Invalid controller options");
    const local = state
      ? structuredClone(state)
      : { brain: {}, memory: { hidden: null, risk: [0, 0], last: null } };
    return {
      act({ self, visitor = null, goal }) {
        const body = {
          vx: 0,
          vy: 0,
          heading: 0,
          food: 0,
          pain: 0,
          energy: 1,
          ...self,
        };
        const other = visitor ? { vx: 0, vy: 0, ...visitor } : null;
        if (other && ![1, -1].includes(other.hue))
          throw Error("Visitor hue must be +1 or -1");
        const sensors = frame(body, other, goal.x - body.x, goal.y - body.y);
        if (!Object.values(sensors.obs).every(Number.isFinite))
          throw Error("Invalid sensory inputs");
        const { move, recall, affect } = decide(
          policy,
          local.brain,
          local.memory,
          sensors,
          mode,
          retention,
        );
        return {
          move,
          recall,
          affect,
          alarm: local.brain.alarm,
          stress: local.brain.stress,
        };
      },
      contact(hue, hurt) {
        if (![1, -1].includes(hue) || typeof hurt !== "boolean")
          throw Error("Expected color and injury flag");
        local.memory = learn(contact, local.memory, hue, hurt);
      },
      save() {
        return structuredClone(local);
      },
    };
  }
  return { create, frame, decide, readRisk, learn };
})();
if (typeof module !== "undefined") module.exports = Forager;
