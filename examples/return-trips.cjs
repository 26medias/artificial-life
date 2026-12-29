// Run inside a checkout or inside the unpacked creature kit.
const M = require("../docs/trip-memory.js");
const { controllers, fields } = require("../docs/return-trips.json");

function experiment(seed = 360101, training = "changing", clearing = 2) {
  const brain = M.compile(controllers[seed][training]);
  const world = fields[clearing - 1];
  let memory = M.initial();
  const arrivals = [];
  for (let trip = 1; trip <= 5; trip++) {
    // The host changes the far end on the fifth walk. The private update
    // receives only the old three values and the true or altered meal bit.
    const terrain = trip < 5 ? world.lower : world.upper;
    const outcome = M.visit(brain, terrain, memory);
    arrivals.push(outcome.trip.arrived);
    if (trip === 5) {
      const real = M.visit(brain, world.upper, outcome.next);
      const edited = brain.update(memory, !outcome.trip.arrived);
      const opposite = M.visit(brain, world.upper, edited);
      return { arrivals, real, opposite };
    }
    memory = outcome.next;
  }
}
if (require.main === module) {
  const { arrivals, real, opposite } = experiment();
  console.log("First five trips", arrivals.map((t) => t || "miss").join(", "));
  for (const [name, row] of [
    ["Real result", real],
    ["False result", opposite],
  ]) {
    const state = row.before.map((x) => x.toFixed(2)).join(", ");
    const meal = row.trip.arrived
      ? "ate on step " + row.trip.arrived
      : "missed in 120 steps";
    console.log(name, "→", state, "→", meal);
  }
}
module.exports = { experiment };
