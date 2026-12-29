"use strict";
importScripts(
  "creature-brain.js",
  "surface-eye.js",
  "living-world.js",
  "decision-probe.js",
);
const engine = LivingWorld;
const acceleration = (async () => {
  try {
    const response = await fetch("vision.wasm");
    if (response.ok)
      return await WebAssembly.compile(await response.arrayBuffer());
  } catch {
    /* Without SIMD, keep the same arithmetic in JavaScript. */
  }
  return null;
})();
let brain, pair;
async function load(seed) {
  if (!engine.policies.includes(seed)) throw new Error("Unknown controller.");
  if (brain?.seed === seed) return brain;
  const response = await fetch("brains/" + seed + ".json");
  if (!response.ok)
    throw new Error("Could not load the controller. Please reload.");
  const next = CreatureBrain.compile(await response.json(), await acceleration);
  if (next.seed !== seed) throw new Error("Wrong model for this save.");
  return next;
}

// The view receives measurements and render positions. Only a download
// or a requested decision replay transfers private sensory history.
function project(s, detail) {
  return {
    seed: s.seed,
    policy: s.policy,
    tick: s.tick,
    supply: s.supply,
    mutation: s.mutation,
    recall: s.recall,
    reversed: s.reversed,
    visitor: s.visitor,
    safe: s.safe.map((x) => x !== s.reversed),
    now: engine.census(s),
    history: s.history,
    field: s.field
      .map((p, i) =>
        p.active
          ? { i, x: p.x, y: p.y, kind: p.kind, vx: p.vx, vy: p.vy }
          : null,
      )
      .filter(Boolean),
    bodies: s.bodies.filter(Boolean).map((b) => {
      const { memory, material, marker, lastTouch, ...details } = b;
      const visible = {
        id: b.id,
        family: b.family,
        x: b.x,
        y: b.y,
        vx: b.vx,
        vy: b.vy,
        age: b.age,
        feedback: b.feedback,
      };
      if (!detail) return visible;
      const book = memory.book.map(({ key, effect }) => {
        let score = 0.999,
          index = -1;
        for (const [i, color] of [...s.spectra, ...s.guestColors].entries()) {
          const match = key.reduce((v, x, j) => v + x * color[j], 0);
          if (match > score) {
            score = match;
            index = i;
          }
        }
        return { index, effect };
      });
      return { ...details, pool: memory.pool, book };
    }),
    log: detail ? s.log.slice(0, 28) : [],
  };
}

async function request(data) {
  if (data.op === "load" || data.op === "new") {
    const seed =
      data.op === "load" ? JSON.parse(data.file)?.current?.policy : data.policy;
    const model = await load(seed);
    const next =
      data.op === "load"
        ? engine.restore(data.file, model)
        : engine.begin(model, data.seed);
    // Recreate the point where the visitor can take over the recorded tree.
    // The two worlds get their own full state, never the outcomes in the file.
    if (data.op === "new" && data.family) {
      const recipe = await (await fetch("family-tree.json")).json();
      if (
        recipe.seed !== data.seed ||
        recipe.brain !== seed ||
        !Object.hasOwn(recipe.choices, data.family)
      )
        throw new Error("Unknown family experiment.");
      for (let i = 0; i < recipe.split; i++) engine.tick(next, model);
      engine.fork(next);
      const change = recipe.choices[data.family];
      if (change) engine.apply(next.current, model, change);
    }
    brain = model;
    pair = next;
  } else {
    if (!pair) throw new Error("Open a world first.");
    switch (data.op) {
      case "step":
        engine.tick(pair, brain);
        break;
      case "edit":
        engine.apply(pair.current, brain, data.action);
        break;
      case "fork":
        engine.fork(pair);
        break;
      case "finish":
        engine.finish(pair, data.choice);
        break;
      case "probe": {
        const s = pair.current;
        const record = DecisionProbe.capture(
          brain,
          engine.observe(s, brain, data.id),
        );
        self.postMessage({
          op: "probe",
          sequence: data.sequence,
          tick: s.tick,
          id: data.id,
          result: DecisionProbe.replay(brain, record),
          record,
        });
        return;
      }
      case "save":
        self.postMessage({
          op: "save",
          name:
            "vivarium-" + pair.current.seed + "-" + pair.current.tick + ".json",
          file: JSON.stringify(pair),
        });
        return;
      default:
        throw new Error("Unknown request.");
    }
  }
  self.postMessage({
    op: data.op,
    current: project(pair.current, true),
    control: pair.control && project(pair.control, false),
    origin: pair.origin && engine.census(pair.origin),
  });
}

// An in-flight model load cannot race a later edit or step.
let work = Promise.resolve();
self.onmessage = ({ data }) => {
  work = work
    .then(() => request(data))
    .catch((error) =>
      self.postMessage({
        op: "error",
        request: data.op,
        message: error.message,
      }),
    );
};
