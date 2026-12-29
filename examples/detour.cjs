// Run from the checkout or unpacked creature kit with node examples/detour.cjs
const ground = require("../docs/detour-world.js");
const { fields, controllers } = require("../docs/detours.json");

const degrees = (row) =>
  (row.decision.turn * ground.anatomy.turn * 180) / Math.PI;
for (const [name, seed] of [
  ["Bean", 350102],
  ["Fig", 350101],
]) {
  const brain = ground.compile(controllers[seed].mixed);
  for (const shape of ["pocket", "lower"]) {
    // "lower" means only the lower route is short. Replace this object with
    // the start, wood, scent sources and meals from your own world.
    const world = fields[shape][18];
    const trip = ground.run(world, brain);
    const first = trip.rows.find((r) => r.readings[3] || r.readings[4]);
    const other = ground.step(world, first.before, brain, "no_touch");
    const result = trip.arrived ? `meal on step ${trip.arrived}` : "no meal";
    console.log(
      `${name}, ${shape} → ${result}. First contact on step ${first.after.t}, ` +
        `${degrees(first).toFixed(1)}° vs ${degrees(other).toFixed(1)}° without touch.`,
    );
  }
}
