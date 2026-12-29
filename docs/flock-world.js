// Browser and Node host for study 65. A network sees measurements in its own
// frame. The center of the group, other animals' positions and the success
// measures never enter the network. No renderer, DOM or model service required.
"use strict";
const FlockWorld = (() => {
  const tau = Math.PI * 2;
  const { cos, sin, hypot, tanh, sqrt } = Math;
  const wrap = (x, side) => x - side * Math.floor(x / side);
  const delta = (x, side) =>
    x > side / 2 ? x - side : x < -side / 2 ? x + side : x;
  const length = (a, b, side) =>
    hypot(delta(b.x - a.x, side), delta(b.y - a.y, side));
  function mix(x) {
    x = Math.imul(x ^ (x >>> 16), 0x7feb352d);
    x = Math.imul(x ^ (x >>> 15), 0x846ca68b);
    return (x ^ (x >>> 16)) >>> 0;
  }
  // Noise is addressed by time and body, including when the other branch
  // has a different number of survivors or a different kind of eye.
  function unit(seed, t, id, channel) {
    return (
      (mix(mix(seed) ^ mix(t + 90127) ^ mix(31 * id + channel + 104729)) +
        0.5) /
      4294967296
    );
  }
  const noise = (s, i) =>
    sqrt(-2 * Math.log(unit(s.seed, s.tick, i, 3))) *
    cos(tau * unit(s.seed, s.tick, i, 4));
  function body(x, y, angle, hunter = false) {
    return { x, y, angle, alive: true, hunter, energy: 0, hit: -1e6 };
  }
  function create(
    asset,
    {
      seed = 1,
      brain = 175104,
      pressure = "both",
      vision = "see",
      lethal = false,
    } = {},
  ) {
    if (
      asset.format !== "alife.flock.v1" ||
      !Number.isInteger(seed) ||
      !asset.brains[brain] ||
      !["both", "capture", "starve", "occluded"].includes(pressure) ||
      !["see", "mask", "scramble"].includes(vision)
    )
      throw Error("Unknown flock setting");
    const { arena: a, ground: g } = asset;
    const animals = Array.from({ length: a.count }, (_, i) => ({
      ...body(
        unit(seed, 0, i, 0) * a.side,
        unit(seed, 0, i, 1) * a.side,
        unit(seed, 0, i, 2) * tau,
      ),
      energy: g.reserve,
    }));
    const s = {
      asset,
      seed,
      brain,
      pressure,
      vision,
      lethal,
      animals,
      tick: 0,
      hunter: null,
      cooldown: 0,
      catches: 0,
      starved: 0,
      stock: new Float64Array(g.cells * g.cells).fill(1),
      access: new Float64Array(g.cells * g.cells).fill(asset.cover.initial),
      heads: [],
      history: [],
      latest: null,
    };
    s.latest = measure(s);
    return s;
  }
  function fork(s, { vision = s.vision } = {}) {
    if (!["see", "mask", "scramble"].includes(vision))
      throw Error("Choose a vision setting");
    const { asset, ...state } = s;
    return { ...structuredClone(state), asset, vision };
  }
  function release(s, x, y, angle = unit(s.seed, s.tick, 0, 9) * tau) {
    const side = s.asset.arena.side;
    if (![x, y, angle].every(Number.isFinite))
      throw Error("Expected a position and heading");
    s.hunter = body(wrap(x, side), wrap(y, side), angle, true);
    s.cooldown = 0;
  }
  function scatter(s) {
    s.animals.forEach((b, i) => {
      if (b.alive) b.angle = unit(s.seed, s.tick, i, 8) * tau;
    });
    s.heads = [];
    s.latest = measure(s);
  }
  function field(s, x, y) {
    const n = s.asset.ground.cells,
      scale = n / s.asset.arena.side;
    const a = x * scale - 0.5,
      b = y * scale - 0.5;
    const i = Math.floor(a),
      j = Math.floor(b);
    const u = a - i,
      v = b - j;
    const p = wrap(i, n) * n,
      q = wrap(i + 1, n) * n,
      r = wrap(j, n),
      t = wrap(j + 1, n);
    const get = (f) =>
      (1 - u) * ((1 - v) * f[p + r] + v * f[p + t]) +
      u * ((1 - v) * f[q + r] + v * f[q + t]);
    return [get(s.stock), get(s.access)];
  }
  const dirs = new Map();
  function points(n) {
    if (!dirs.has(n))
      dirs.set(
        n,
        Array.from({ length: n }, (_, i) => [
          cos((tau * i) / n),
          sin((tau * i) / n),
        ]),
      );
    return dirs.get(n);
  }
  // Surface identifiers are used only for self-exclusion at the lens. The
  // returned records describe the first intersection on each ray.
  function observe(s, b) {
    const { arena: a, ground: g } = s.asset,
      ca = cos(b.angle),
      sa = sin(b.angle);
    const reach = b.hunter ? a.detection : a.reach;
    const speed = b.hunter ? a.hazard_speed : a.speed;
    const mask = !b.hunter && s.vision === "mask";
    const distort = !b.hunter && s.vision === "scramble";
    const nearby = [];
    const available = s.hunter ? [...s.animals, s.hunter] : s.animals;
    for (let j = 0; j < available.length; j++) {
      const o = available[j];
      if (o === b || !o.alive) continue;
      const radius = o.hunter ? a.hazard_radius : a.radius;
      const x = delta(o.x - b.x, a.side),
        y = delta(o.y - b.y, a.side);
      if (x * x + y * y > (reach + radius) ** 2) continue;
      const phi =
        (distort && !o.hunter ? unit(s.seed, s.tick, j, 6) * tau : o.angle) -
        b.angle;
      const v = o.hunter ? a.hazard_speed : a.speed;
      nearby.push({
        x,
        y,
        c: x * x + y * y - radius * radius,
        material: o.hunter ? 0.86 : 0.22,
        forward: v * cos(phi) - speed,
        lateral: v * sin(phi),
      });
    }
    return points(a.rays).map(([u, v]) => {
      const dx = u * ca - v * sa,
        dy = u * sa + v * ca;
      let d = reach,
        seen = null;
      for (const o of nearby) {
        const along = dx * o.x + dy * o.y;
        if (along < 0) continue;
        const disc = along * along - o.c;
        if (disc < 0) continue;
        const entry = Math.max(0, along - sqrt(disc));
        if (entry < d) {
          d = entry;
          seen = o;
        }
      }
      // A dim body still occludes whatever is behind it when vision is masked.
      if (mask && seen && seen.material <= 0.5) seen = null;
      return {
        u,
        v,
        near: seen ? 1 - d / reach : 0,
        light: seen?.material ?? 0,
        forward: seen?.forward ?? 0,
        lateral: seen?.lateral ?? 0,
        present: !!seen,
        samples: b.hunter
          ? null
          : field(s, b.x + g.span * dx, b.y + g.span * dy),
      };
    });
  }
  // AngularPolicy in alife/neural/steering.py. The two local contributions
  // share all five hidden units. Their difference changes sign in a mirror.
  function decide(weights, eye, diagnostics = false) {
    const ground = weights.length === 50,
      bias = weights.length - 10;
    if (!ground && weights.length !== 40)
      throw Error("Invalid steering weights");
    const votes = diagnostics ? [] : null;
    let sum = 0;
    for (const ray of eye) {
      let vote = 0;
      if (ground || ray.present)
        for (let k = 0; k < 5; k++) {
          let same =
            weights[bias + k] +
            weights[k] * ray.near +
            weights[k + 5] * (2 * ray.light - 1) +
            weights[k + 10] * ray.u +
            (weights[k + 20] * ray.forward) / 0.13;
          if (ground)
            same +=
              weights[k + 30] * ray.samples[0] +
              weights[k + 35] * ray.samples[1];
          const flip =
            weights[k + 15] * ray.v + (weights[k + 25] * ray.lateral) / 0.13;
          vote +=
            weights[bias + 5 + k] * (tanh(same + flip) - tanh(same - flip));
        }
      sum += vote;
      if (votes) votes.push(vote);
    }
    return { turn: tanh(0.65 * sum), votes };
  }
  function sense(s, b, details = false) {
    const eye = observe(s, b);
    const weights = s.asset.brains[s.brain][b.hunter ? "hunter" : s.pressure];
    const decision = decide(weights, eye, details);
    return details ? { ...decision, eye } : decision.turn;
  }
  function separate(animals, a) {
    if (!a.collisions) return;
    const n = animals.length,
      dx = new Float64Array(n),
      dy = new Float64Array(n),
      diam = 2 * a.radius;
    for (let k = 0; k < a.projection_steps; k++) {
      dx.fill(0);
      dy.fill(0);
      let contact = false;
      for (let i = 0; i < n; i++)
        for (let j = i + 1; j < n; j++) {
          const b = animals[i],
            o = animals[j];
          const x = delta(b.x - o.x, a.side),
            y = delta(b.y - o.y, a.side);
          if (x * x + y * y >= diam * diam) continue;
          contact = true;
          const d = Math.max(1e-6, hypot(x, y)),
            step = (0.5 * (diam - d)) / d;
          dx[i] += x * step;
          dy[i] += y * step;
          dx[j] -= x * step;
          dy[j] -= y * step;
        }
      if (!contact) break;
      for (let i = 0; i < n; i++) {
        const b = animals[i];
        b.x = wrap(b.x + dx[i], a.side);
        b.y = wrap(b.y + dy[i], a.side);
      }
    }
  }
  function feed(s, animals, caught) {
    const { ground: g, cover: f, arena: a } = s.asset;
    const n = g.cells;
    const ids = animals.map(
      (b) =>
        Math.floor((b.x * n) / a.side) * n + Math.floor((b.y * n) / a.side),
    );
    const demand = new Uint16Array(n * n),
      share = new Float64Array(n * n);
    for (const i of ids) demand[i]++;
    for (let i = 0; i < n * n; i++) {
      const supply = s.stock[i] + (1 - s.stock[i]) * f.refill;
      s.access[i] = Math.min(
        1,
        s.access[i] * (1 - f.closure) + demand[i] * f.wear,
      );
      if (demand[i])
        share[i] = Math.min(s.access[i] * f.rate, supply / demand[i]);
      s.stock[i] = Math.max(0, supply - share[i] * demand[i]);
    }
    animals.forEach((b, i) => {
      b.energy = Math.max(
        0,
        Math.min(g.capacity, b.energy + share[ids[i]] - g.cost),
      );
      if (s.lethal && (b === caught || !b.energy)) {
        b.alive = false;
        if (b !== caught) s.starved++;
      }
    });
  }
  function move(a, b, turn, perturbation) {
    const speed = b.hunter ? a.hazard_speed : a.speed,
      limit = b.hunter ? a.hazard_turn : a.turn;
    b.angle += limit * turn + (b.hunter ? 0.04 : a.noise) * perturbation;
    b.x = wrap(b.x + speed * cos(b.angle), a.side);
    b.y = wrap(b.y + speed * sin(b.angle), a.side);
  }
  function step(s, perturbations = null) {
    const a = s.asset.arena,
      h = s.hunter;
    const turns = s.animals.map((b) => (b.alive ? sense(s, b) : 0));
    const ht = h ? sense(s, h) : 0;
    s.animals.forEach((b, i) => {
      if (b.alive) move(a, b, turns[i], perturbations?.[i] ?? noise(s, i));
    });
    const active = s.animals.filter((b) => b.alive);
    separate(active, a);
    if (h) move(a, h, ht, perturbations?.[a.count] ?? noise(s, a.count));
    let closest = Infinity,
      caught = null;
    if (h && !s.cooldown)
      for (const b of active) {
        const d = length(b, h, a.side);
        if (d <= a.radius + a.hazard_radius && d < closest) {
          closest = d;
          caught = b;
        }
      }
    s.tick++;
    if (caught) {
      s.cooldown = a.cooldown;
      s.catches++;
      caught.hit = s.tick;
    } else s.cooldown = Math.max(0, s.cooldown - 1);
    feed(s, active, caught);
    s.latest = measure(s, true);
    s.history.push(s.latest.together);
    if (s.history.length > 96) s.history.shift();
    return s.latest;
  }
  function measure(s, advance = false) {
    const active = s.animals.filter((b) => b.alive),
      n = active.length;
    const side = s.asset.arena.side;
    let x = 0,
      y = 0,
      nearest = 0;
    for (const b of active) {
      x += cos(b.angle) / n;
      y += sin(b.angle) / n;
      let d = Infinity;
      for (const other of active)
        if (other !== b) d = Math.min(d, length(b, other, side));
      nearest += d / n;
    }
    if (advance) {
      s.heads.push([x, y]);
      if (s.heads.length > 16) s.heads.shift();
    }
    let u = 0,
      v = 0;
    for (const [a, b] of s.heads) {
      u += a;
      v += b;
    }
    const agreement = hypot(x, y),
      progress = s.heads.length === 16 ? hypot(u, v) / 16 : 0;
    const aligned = n > 1 && agreement > 0.9,
      close = n > 1 && nearest < 0.35,
      moving = n > 1 && progress > 0.8;
    return {
      n,
      agreement,
      nearest,
      progress,
      aligned,
      close,
      moving,
      together: aligned && close && moving,
    };
  }
  return {
    create,
    field,
    step,
    observe,
    decide,
    sense,
    measure,
    fork,
    release,
    scatter,
    delta,
    wrap,
  };
})();
if (typeof module !== "undefined") module.exports = FlockWorld;
