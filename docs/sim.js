// Portable deterministic inference. Keep in sync with alife/model.py and world.py.
function createTrial(weights, options) {
  const {
    key = null,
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
  const layer = (name, x) =>
    weights[name + ".weight"].map(
      (row, i) => weights[name + ".bias"][i] + dot(x, row),
    );
  const hidden = (name, x) => layer(name + ".0", x).map(Math.tanh);
  const net = (name, x) => layer(name + ".2", hidden(name, x));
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
  let history,
    latent = [0, 0, 0, 0];
  const states = [];
  const save = (recall, affect, injury) =>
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
    const z = net("encoder", [
      d,
      c,
      hue,
      x,
      y,
      vx * 12,
      dot(vel, side) * 12,
      d * d,
      Math.exp(-4 * (x * x + y * y)),
      c * d,
    ]);
    history = history ? [...history.slice(1), z] : [z, z, z];
    const v = net("decoder", z);
    const match = memory - (mode === "reversed" ? -v[2] : v[2]);
    const recall =
      memory === null || mode === "amnesia" ? 0 : Math.exp(-2 * match * match);
    const gland = (r) => hidden("gland", [...history.flat(), r, pain]);
    const h = gland(recall);
    const [a, b] = layer("gland.2", h).map((q) =>
      mode === "no_hormones" ? 0 : 1 / (1 + Math.exp(-q)),
    );
    alarm = 1 - (1 - alarm * 0.8) * (1 - a);
    stress = 1 - (1 - stress * 0.95) * (1 - 0.2 * b);
    latent = add(
      mul(latent, 0.65),
      mode === "hormones_only" ? gland(0) : h,
      0.35,
    );
    const affect = [
      food - stress - pain,
      alarm,
      (1 - stress) * energy,
      mode === "hormones_only" ? 0 : 4 * recall * (1 - recall),
    ];
    const raw = net("actor", [
      ...[0, 1, 3, 4, 5, 6].map((i) => v[i]),
      ...affect,
      ...latent,
    ]);
    const [u, w] = mul(raw, 1 / Math.max(1, length(raw)));
    vel = add(mul(vel, 0.35), add(mul(axis, u), side, w), 0.65 * 0.078);
    pos = add(pos, vel);
    other = add(other, axis, -speed);
    const injury =
      !hit && hue === danger && length(add(pos, other, -1)) < 0.115;
    if (injury) {
      hit = true;
      memory = v[2];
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
    save(recall, affect, injury);
  }
  return states;
}
if (typeof module !== "undefined") module.exports = createTrial;
