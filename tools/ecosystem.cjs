// Run exactly the browser simulation without a graphical environment.
const fs = require("node:fs"),
  path = require("node:path");
const { parseArgs } = require("node:util");
const eco = require("../docs/ecology.js");
function load(name) {
  const src = fs.readFileSync(
    path.join(__dirname, "../docs/" + name + ".js"),
    "utf8",
  );
  return JSON.parse(src.slice(src.indexOf("=") + 1, src.lastIndexOf(";")));
}
const models = { policies: load("weights"), contact: load("contact") };
function run(state, steps, flipAt = 0) {
  for (let i = 0; i < steps; i++) {
    if (flipAt && state.tick === flipAt) eco.reverse(state);
    eco.tick(state, models);
  }
  return state;
}
if (require.main === module) {
  const { values: v } = parseArgs({
    options: {
      seed: { type: "string", default: "31" },
      steps: { type: "string", default: "1800" },
      reverse: { type: "string" },
      mode: { type: "string" },
      save: { type: "string" },
      load: { type: "string" },
      csv: { type: "string" },
    },
  });
  if (!Number.isSafeInteger(+v.seed) || +v.seed < 0 || +v.seed > 4294967295)
    throw Error("Seed must be an unsigned 32-bit integer");
  if (
    v.reverse !== undefined &&
    (!Number.isSafeInteger(+v.reverse) || +v.reverse <= 0)
  )
    throw Error("Reversal must be a positive integer tick");
  const state = v.load
    ? eco.restore(fs.readFileSync(v.load, "utf8"))
    : eco.create(+v.seed);
  if (v.mode) state.mode = v.mode;
  if (
    !eco.modes.includes(state.mode) ||
    !Number.isSafeInteger(+v.steps) ||
    +v.steps < 0
  )
    throw Error("Invalid mode or step count");
  run(state, +v.steps, +v.reverse);
  if (v.save) fs.writeFileSync(v.save, JSON.stringify(state));
  if (v.csv && state.history.length)
    fs.writeFileSync(
      v.csv,
      [
        Object.keys(state.history[0]).join(","),
        ...state.history.map((r) => Object.values(r).join(",")),
      ].join("\n") + "\n",
    );
  console.log(
    JSON.stringify({
      seed: state.seed,
      mode: state.mode,
      tick: state.tick,
      alive: state.agents.length,
      births: state.births,
      deaths: state.deaths,
      bites: state.bites,
      generation: state.generation,
      founderLines: new Set(state.agents.map((a) => a.lineage)).size,
    }),
  );
}
module.exports = { models, eco, run };
