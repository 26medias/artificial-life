// Replay one decision without advancing a host or spending another random draw.
// A capture contains sensory evidence and private state. No body IDs or coordinates.
"use strict";
const DecisionProbe = (() => {
  const format = "artificial-life/decision/1";

  function check(p) {
    if (
      !Array.isArray(p) ||
      !p.length ||
      p.some((x) => !Number.isFinite(x) || x < 0 || x > 1) ||
      Math.abs(p.reduce((x, y) => x + y, 0) - 1) > 1e-10
    )
      throw new Error("Invalid action probabilities.");
  }

  // Total variation is order invariant. For our actual sampler the command
  // order matters. Integrate every overlap of corresponding CDF intervals.
  function difference(p, q) {
    check(p);
    check(q);
    if (p.length !== q.length) throw new Error("Use the same commands.");
    let left = 0,
      right = 0,
      distance = 0,
      changed = 0;
    for (let i = 0; i < p.length; i++) {
      const a = i + 1 === p.length ? 1 : Math.min(1, left + p[i]);
      const b = i + 1 === p.length ? 1 : Math.min(1, right + q[i]);
      const common = Math.max(0, Math.min(a, b) - Math.max(left, right));
      distance += Math.abs(p[i] - q[i]);
      changed += a - left - common;
      left = a;
      right = b;
    }
    return {
      variation: Math.min(1, distance / 2),
      changed: Math.min(1, Math.max(0, changed)),
    };
  }

  function choose(brain, { state, obs, options }) {
    if (
      !Number.isFinite(options.draw) ||
      typeof options.blockRecall !== "boolean"
    )
      throw new Error("Specify the motor draw and recall setting.");
    const { action, probabilities } = brain.step(
      brain.validate(state),
      obs,
      options,
    );
    check(probabilities);
    return { action, probabilities };
  }

  function capture(
    brain,
    { state, obs, options, alternate = null, repaint = null },
  ) {
    const copy = (x) => Array.from(x);
    // Whitelist the fields that the network can use. The alternative image
    // is provided by the host and is never supplied with the real reading.
    const record = {
      format,
      policy: brain.seed,
      state: {
        panoramas: copy(state.panoramas),
        history: copy(state.history),
        pool: copy(state.pool),
        book: state.book.map(({ key, effect }) => ({
          key: copy(key),
          effect: copy(effect),
        })),
      },
      obs: {
        spectrum: copy(obs.spectrum),
        lastTouch: copy(obs.lastTouch),
        feedback: copy(obs.feedback),
        internal: copy(obs.internal),
      },
      options: {
        draw: options.draw,
        blockRecall: options.blockRecall ?? false,
        connections:
          options.connections == null ? null : copy(options.connections),
      },
      alternate: alternate === null ? null : copy(alternate),
      repaint: repaint === null ? null : copy(repaint),
    };
    record.prediction = choose(brain, record);
    return record;
  }

  function replay(brain, record) {
    if (record.format !== format || record.policy !== brain.seed)
      throw new Error("Use the recorded controller for this decision.");
    const { state, obs, options, alternate, prediction } = record;
    const factual = choose(brain, record);
    if (
      factual.action !== prediction.action ||
      difference(factual.probabilities, prediction.probabilities).variation >
        1e-9
    )
      throw new Error("The recorded decision did not reproduce.");
    const variants = {
      recall: { options: { ...options, blockRecall: !options.blockRecall } },
      inherited: { options: { ...options, connections: null } },
      full: { obs: { ...obs, internal: [1, 1] } },
      signals: { state: { ...state, pool: brain.initial().pool } },
      still: {
        state: {
          ...state,
          panoramas: [...obs.spectrum, ...obs.spectrum, ...obs.spectrum],
        },
      },
    };
    if (alternate !== null)
      variants.scene = { obs: { ...obs, spectrum: alternate } };
    if (record.repaint != null)
      variants.repaint = { obs: { ...obs, spectrum: record.repaint } };
    const tests = {};
    for (const [key, edit] of Object.entries(variants)) {
      const result = choose(brain, { state, obs, options, ...edit });
      tests[key] = {
        ...result,
        ...difference(factual.probabilities, result.probabilities),
      };
      if (key === "scene" || key === "repaint") {
        const touched = new Set();
        edit.obs.spectrum.forEach((x, i) => {
          if (x !== obs.spectrum[i]) touched.add(Math.floor(i / 6));
        });
        tests[key].rays = touched.size;
      }
    }
    return { factual, tests };
  }

  return { format, capture, replay, difference };
})();
if (typeof module !== "undefined") module.exports = DecisionProbe;
