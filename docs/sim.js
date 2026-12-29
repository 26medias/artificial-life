// Portable deterministic inference. Keep in sync with alife/model.py and world.py.
function createTrial(weights, options) {
  const {
    key = null,
    strength = 1,
    deferred = false,
    mode = "full",
    hue = 1,
    danger = 1,
    target = [0.15, -0.18],
    speed = 0.052,
    angle = 0.22,
    distance = 0.96,
  } = options;
  const dot = (x, y) => x.reduce((s, v, i) => s + v * y[i], 0);
  const length = (x) => Math.max(1e-6, Math.hypot(...x));
  const mul = (x, a) => x.map((v) => v * a);
  const add = (x, y, a = 1) => x.map((v, i) => v + a * y[i]);

  let memory = key,
    pos = [0, 0],
    vel = [0, 0],
    other = mul([Math.cos(angle), Math.sin(angle)], distance);
  let alarm = 0,
    stress = 0,
    pain = 0,
    food = 0,
    energy = 1,
    hit = false,
    harvest = 0;
  const brain = {};
  const states = [];
  const save = (recall, affect, injury, contact = false) =>
    states.push({
      pos,
      other,
      target,
      hue,
      energy,
      food,
      harvest,
      recall,
      alarm,
      stress,
      affect,
      memory,
      hit,
      injury,
      contact,
    });
  save(0, [0, 0, 1, 0], false);
  for (let t = 0; t < 32; t++) {
    const delta = add(other, pos, -1);
    const axis = mul(delta, 1 / length(delta)),
      side = [-axis[1], axis[0]];
    const gradient = add(target, pos, -1);
    const d = Math.min(2, length(delta)) - 1,
      vx = dot(vel, axis),
      c = (speed + vx) * 8;
    const x = Math.tanh(dot(gradient, axis)),
      y = Math.tanh(dot(gradient, side));
    const { u, w, affect, recall, decodedHue } = infer(
      weights,
      brain,
      { d, c, hue, x, y, vx, vy: dot(vel, side), food, energy, pain },
      (h) =>
        memory === null ? 0 : strength * Math.exp(-2 * (memory - h) ** 2),
      mode,
    );
    alarm = brain.alarm;
    stress = brain.stress;
    vel = add(mul(vel, 0.35), add(mul(axis, u), side, w), 0.65 * 0.078);
    pos = add(pos, vel);
    other = add(other, axis, -speed);
    const contact = length(add(pos, other, -1)) < 0.115;
    const injury = !hit && hue === danger && contact;
    if (injury) {
      hit = true;
      if (!deferred) memory = decodedHue;
    }
    pain = injury ? 1 : pain * 0.7;
    food = Math.exp(-24 * length(add(pos, target, -1)) ** 2);
    harvest += food;
    energy = Math.max(
      0,
      Math.min(
        1,
        energy + 0.02 * food - 0.012 * (u * u + w * w) - 0.25 * Number(injury),
      ),
    );
    save(recall, affect, injury, contact);
  }
  return states;
}
if (typeof module !== "undefined") {
  module.exports = createTrial;
  module.exports.infer = infer;
  module.exports.contactUpdate = contactUpdate;
  module.exports.runReversal = runReversal;
}

// Same observation, controller and 32-step body as the first experiment.
// As in alife/reversal.py, only a touch can update the memory between bouts.
// The schedule supplies a visitor and the physical outcome IF contact occurs.
function runReversal(weights, contactNet, schedule, mode = "slot") {
  if (!["slot", "frozen", "blocked", "gru", "binary"].includes(mode))
    throw new Error("Unknown reversal memory");
  let last = null,
    cell;
  const learned = mode === "gru" || mode === "binary";
  return schedule.map(({ hue, danger, ...geometry }, i) => {
    const key = learned ? hue : last;
    const score = cell?.risk[hue > 0 ? 1 : 0] ?? 0;
    const strength = !learned
      ? 1
      : mode === "binary"
        ? Number(score > 0.5)
        : score;
    const frames = createTrial(weights, {
      ...geometry,
      hue,
      danger,
      key,
      strength,
      deferred: true,
      mode: mode === "blocked" ? "amnesia" : "full",
    });
    const touched = frames.some((f) => f.contact);
    const hit = frames.at(-1).hit;
    if (learned && touched)
      cell = contactUpdate(contactNet, cell?.hidden, hue, hit);
    if (hit && (mode === "slot" || (mode === "frozen" && i < 8))) last = hue;
    return { frames, touched, hit, last, risk: cell?.risk ?? [0, 0] };
  });
}

// Stateless weights, private state. The host supplies egocentric observations,
// a color-to-risk function and the current bodily state. No access to the world.
function linear(W, b, x) {
  const y = new Array(b.length);
  for (let j = 0; j < b.length; j++) {
    const row = W[j];
    let sum = 0;
    for (let i = 0; i < x.length; i++) sum += row[i] * x[i];
    y[j] = b[j] + sum;
  }
  return y;
}
const sigmoid = (x) => 1 / (1 + Math.exp(-x));
function infer(weights, state, obs, lookup, mode = "full", retention = 0.8) {
  const layer = (name, x) =>
    linear(weights[name + ".weight"], weights[name + ".bias"], x);
  const hidden = (name, x) => layer(name + ".0", x).map(Math.tanh);
  const net = (name, x) => layer(name + ".2", hidden(name, x));
  const { d, c, hue, x, y, vx, vy, food, energy, pain } = obs;
  const z = net("encoder", [
    d,
    c,
    hue,
    x,
    y,
    vx * 12,
    vy * 12,
    d * d,
    Math.exp(-4 * (x * x + y * y)),
    c * d,
  ]);
  const history = state.history
    ? [state.history[1], state.history[2], z]
    : [z, z, z];
  state.history = history;
  const v = net("decoder", z);
  const recall =
    mode === "amnesia" ? 0 : lookup(mode === "reversed" ? -v[2] : v[2]);
  const gland = (r) =>
    hidden("gland", [...history[0], ...history[1], ...history[2], r, pain]);
  const h = gland(recall);
  const [a, b] = layer("gland.2", h).map((q) =>
    mode === "no_hormones" ? 0 : sigmoid(q),
  );
  state.alarm = 1 - (1 - (state.alarm ?? 0) * retention) * (1 - a);
  state.stress = 1 - (1 - (state.stress ?? 0) * 0.95) * (1 - 0.2 * b);
  const latent = mode === "hormones_only" ? gland(0) : h;
  state.latent = (state.latent ?? [0, 0, 0, 0]).map(
    (v, i) => 0.65 * v + 0.35 * latent[i],
  );
  const affect = [
    food - state.stress - pain,
    state.alarm,
    (1 - state.stress) * energy,
    mode === "hormones_only" ? 0 : 4 * recall * (1 - recall),
  ];
  const raw = net("actor", [
    v[0],
    v[1],
    v[3],
    v[4],
    v[5],
    v[6],
    ...affect,
    ...state.latent,
  ]);
  const scale = Math.max(1, Math.hypot(...raw));
  return {
    u: raw[0] / scale,
    w: raw[1] / scale,
    affect,
    recall,
    decodedHue: v[2],
  };
}

// PyTorch GRU gates are packed in reset/update/new order.
function contactUpdate(weights, previous, cue, injury) {
  const h = previous ?? new Array(8).fill(0);
  const gates = (k, x) =>
    linear(
      weights["cell.weight_" + k + "_l0"],
      weights["cell.bias_" + k + "_l0"],
      x,
    );
  const input = gates("ih", [cue, Number(injury)]),
    recurrent = gates("hh", h);
  const hidden = h.map((old, i) => {
    const r = sigmoid(input[i] + recurrent[i]);
    const z = sigmoid(input[i + 8] + recurrent[i + 8]);
    return z * old + (1 - z) * Math.tanh(input[i + 16] + r * recurrent[i + 16]);
  });
  return {
    hidden,
    risk: linear(weights["head.weight"], weights["head.bias"], hidden).map(
      sigmoid,
    ),
  };
}
