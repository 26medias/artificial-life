// Run with Node. In a browser load creature-brain.js and surface-eye.js with
// script tags and replace require for the selected model with fetch(...).json().
const brain = require("../docs/creature-brain.js").compile(
  require("../docs/brains/197011.json"),
);
const eye = require("../docs/surface-eye.js");
const amber = [1, 0, 0, 0, 0, 0],
  lilac = [0, 1, 0, 0, 0, 0];

function decide(
  memory,
  body,
  scene,
  { touch = null, energy = 24, integrity = 28, draw } = {},
) {
  const readings = {
    spectrum: eye.sense(body, scene, brain.axes),
    lastTouch: touch?.material ?? [0, 0, 0, 0, 0, 0],
    feedback: touch?.effect ?? [0, 0],
    internal: [energy / 24, integrity / 28],
  };
  const response = brain.step(memory, readings, { draw });
  const [x, y] = brain.commands[response.action];
  return {
    memory: response.state,
    vx: 0.065 * x,
    vy: 0.065 * y,
    probabilities: response.probabilities,
  };
}

// This small host fixes the first contact and the current bodily needs.
// On the second approach the body is free to move. Only the host holds
// the visitor, path and contact rules. A recorded draw can be replayed.
function visit(effect, coating = amber) {
  const body = { x: 0, y: 0, r: 0.085, vx: 0, vy: 0 };
  const guest = { x: 0.25, y: 0, r: 0.115, vx: -0.13, vy: 0, material: amber };
  let { memory } = decide(brain.initial(), body, [guest]);
  if (!Number.isFinite(eye.entry(body, guest)))
    throw Error("Expected initial contact");
  const touch = { material: guest.material, effect };
  for (let i = 0; i < 7; i++) {
    ({ memory } = decide(memory, body, [], {
      touch: i === 0 ? touch : null,
      energy: 24 - i,
    }));
  }
  guest.x = 0.9;
  guest.material = coating;
  const path = [];
  for (const draw of [0.2, 0.8, 0.4, 0.6, 0.45, 0.55, 0.3, 0.7]) {
    const move = decide(memory, body, [guest], {
      energy: 24 - path.length,
      integrity: 6 + path.length,
      draw,
    });
    memory = move.memory;
    body.vx = move.vx;
    body.vy = move.vy;
    const t = eye.entry(body, guest);
    body.x += body.vx;
    body.y += body.vy;
    guest.x += guest.vx;
    guest.y += guest.vy;
    path.push([body.x, body.y]);
    if (Number.isFinite(t)) return { contact: true, path };
  }
  return { contact: false, path };
}

if (require.main === module) {
  for (const [label, effect] of [
    ["Meal", [1, 0]],
    ["Injury", [0, 1]],
  ]) {
    for (const [look, coating] of [
      ["same", amber],
      ["changed", lilac],
    ]) {
      const result = visit(effect, coating);
      console.log(
        label,
        look,
        result.contact ? "contact" : "miss",
        "after",
        result.path.length,
        "moves",
      );
    }
  }
}
module.exports = { visit, decide };
