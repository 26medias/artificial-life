// Headless simulation. Each tick uses one world snapshot for all decisions.
// No DOM, external clocks or implicit randomness. Units are shared with Arena.
const Ecosystem = (() => {
  const controller =
    typeof module !== "undefined" ? require("./controller.js") : Forager;
  const W = 10,
    H = 6,
    NX = 60,
    NY = 36,
    TAU = 2 * Math.PI,
    DAY = 900,
    LIMIT = 100;
  const clamp = (v, min = 0, max = 1) => Math.max(min, Math.min(max, v));
  const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
  const color = (h) => (h > 0 ? "coral" : "blue");
  const traits = {
    speed: [0.84, 1.16],
    sight: [1.02, 1.86],
    retention: [0.66, 0.94],
    smell: [0.65, 1.45],
    plasticity: [0.06, 0.32],
  };
  const modes = ["slot", "gru", "binary", "blocked"];
  const founders = [
    "cost4-seed2",
    "cost4-seed5",
    "varied-seed1",
    "varied-seed3",
    "cost4-seed1",
  ];
  function random(s) {
    s.rng = (Math.imul(s.rng, 1664525) + 1013904223) >>> 0;
    return s.rng / 4294967296;
  }
  function spot(s, pad = 0.15) {
    for (let i = 0; i < 200; i++) {
      const p = {
        x: pad + random(s) * (W - 2 * pad),
        y: pad + random(s) * (H - 2 * pad),
      };
      if (s.rocks.every((r) => dist(r, p) > r.r + pad)) return p;
    }
    throw Error("No open ground");
  }
  function log(s, message) {
    s.events.unshift({ tick: s.tick, message });
    if (s.events.length > 60) s.events.pop();
  }
  function plant(s, p) {
    if (s.plants.length >= 100 || s.rocks.some((r) => dist(r, p) < r.r + 0.07))
      return false;
    s.plants.push({
      x: clamp(p.x, 0.1, W - 0.1),
      y: clamp(p.y, 0.1, H - 0.1),
      flavor: Number(random(s) > 0.5),
      mass: 0.5 + 0.5 * random(s),
    });
    return true;
  }
  function spawn(s, p, parent = null) {
    if (s.agents.length >= LIMIT) return;
    const genes = {};
    for (const [name, [lo, hi]] of Object.entries(traits)) {
      const u = random(s) - 0.5;
      genes[name] = clamp(
        (parent ? parent.genes[name] : (lo + hi) / 2) +
          u * (hi - lo) * (parent ? (s.mutation ? 0.18 : 0) : 0.8),
        lo,
        hi,
      );
    }
    const id = s.next++;
    const a = {
      id,
      x: p.x,
      y: p.y,
      vx: 0,
      vy: 0,
      heading: random(s) * TAU,
      drift: random(s) * TAU,
      genes,
      age: 0,
      generation: parent ? parent.generation + 1 : 0,
      parent: parent?.id ?? null,
      lineage: parent?.lineage ?? id,
      policy: parent?.policy ?? founders[(id - 1) % founders.length],
      energy: parent ? 0.44 : 0.57 + random(s) * 0.28,
      health: 1,
      food: 0,
      pain: 0,
      births: 0,
      lastBirth: -400,
      bites: 0,
      contacts: 0,
      brain: { alarm: 0, stress: 0 },
      taste: [0.5, 0.5],
      experience: [],
      memory: { hidden: null, risk: [0, 0], last: null },
      recall: 0,
      focus: null,
      trail: [],
      signals: [],
      scent: 0,
      visible: 0,
      vision: genes.sight,
    };
    s.agents.push(a);
    if (parent) {
      parent.births++;
      parent.lastBirth = s.tick;
      parent.energy -= 0.46;
      s.births++;
      s.generation = Math.max(s.generation, a.generation);
      log(
        s,
        "#" +
          parent.id +
          " produced #" +
          a.id +
          " · generation " +
          a.generation,
      );
    }
    return a;
  }
  function visitor(s, p, hue) {
    if (s.visitors.length >= 20) return;
    s.visitors.push({
      id: s.next++,
      ...p,
      hue,
      heading: random(s) * TAU,
      vx: 0,
      vy: 0,
      cool: 0,
      target: null,
    });
  }
  function create(seed = 31, count = 20) {
    const s = {
      version: 1,
      seed,
      rng: seed >>> 0,
      tick: 0,
      next: 1,
      mode: "slot",
      danger: 1,
      good: 0,
      growth: 1,
      freeze: false,
      births: 0,
      deaths: 0,
      bites: 0,
      generation: 0,
      light: 1,
      mutation: true,
      plants: [],
      rocks: [],
      agents: [],
      visitors: [],
      events: [],
      history: [],
      scent: new Array(NX * NY).fill(0),
    };
    for (let i = 0; i < 10; i++)
      s.rocks.push({ ...spot(s, 0.52), r: 0.15 + 0.22 * random(s) });
    for (let i = 0; i < 38; i++) plant(s, spot(s));
    for (let i = 0; i < count; i++) spawn(s, spot(s));
    for (let i = 0; i < 6; i++) visitor(s, spot(s), i % 2 ? 1 : -1);
    log(s, "Colony founded · seed " + seed);
    return s;
  }
  function lightAt(t) {
    return 0.68 + 0.32 * Math.cos((TAU * t) / DAY);
  }
  function visible(s, a, p) {
    const dx = p.x - a.x,
      dy = p.y - a.y,
      den = dx * dx + dy * dy || 1;
    return !s.rocks.some((r) => {
      const u = clamp(((r.x - a.x) * dx + (r.y - a.y) * dy) / den);
      return (a.x + u * dx - r.x) ** 2 + (a.y + u * dy - r.y) ** 2 < r.r * r.r;
    });
  }
  function smell(s, x, y) {
    const i = clamp(Math.floor((x * NX) / W), 0, NX - 1),
      j = clamp(Math.floor((y * NY) / H), 0, NY - 1);
    return s.scent[i + j * NX];
  }
  function diffuse(s) {
    const old = s.scent,
      result = new Array(old.length);
    for (let j = 0; j < NY; j++)
      for (let i = 0; i < NX; i++) {
        const k = i + j * NX;
        const around =
          old[i ? k - 1 : k] +
          old[i < NX - 1 ? k + 1 : k] +
          old[j ? k - NX : k] +
          old[j < NY - 1 ? k + NX : k];
        result[k] = 0.29 * old[k] + 0.16 * around;
      }
    for (const p of s.plants) {
      const k = Math.floor((p.x * NX) / W) + NX * Math.floor((p.y * NY) / H);
      result[k] += 0.38 * p.mass;
    }
    s.scent = result;
  }
  function risk(s, a, hue) {
    return controller.readRisk(a.memory, hue, s.mode);
  }
  function learn(s, a, cue, hurt, model) {
    a.contacts++;
    if (!s.freeze) {
      a.memory = controller.learn(model, a.memory, cue, hurt);
    }
    if (hurt) {
      a.health -= 0.27;
      a.energy -= 0.065;
      a.pain = 1;
      a.bites++;
      s.bites++;
      log(s, "#" + a.id + " bitten by " + color(cue));
    }
    a.experience.unshift({ tick: s.tick, cue, hurt });
    if (a.experience.length > 10) a.experience.pop();
  }
  // Food cues compete on predicted reward, travel distance and remaining biomass.
  // Each animal learns its own two readout weights from meals.
  function perceive(s, a) {
    const sight = a.genes.sight * (0.52 + 0.48 * s.light);
    a.vision = sight;
    let best = 0,
      target = null,
      score = -Infinity,
      other = null,
      visibleCount = 0;
    for (const p of s.plants) {
      const d = dist(a, p);
      if (p.mass < 0.045 || d > sight || !visible(s, a, p)) continue;
      const value =
        ((0.16 + a.taste[p.flavor]) * Math.sqrt(p.mass)) / (0.12 + d);
      if (value > best) {
        best = value;
        target = p;
      }
    }
    for (const v of s.visitors) {
      const d = dist(a, v);
      if (d > sight || !visible(s, a, v)) continue;
      visibleCount++;
      const value = (0.45 + risk(s, a, v.hue)) / (0.17 + d);
      if (value > score) {
        score = value;
        other = v;
      }
    }
    a.visible = visibleCount;
    a.drift += 0.38 * (random(s) - 0.5);
    const gx = smell(s, a.x + 0.17, a.y) - smell(s, a.x - 0.17, a.y);
    const gy = smell(s, a.x, a.y + 0.17) - smell(s, a.x, a.y - 0.17);
    a.scent = smell(s, a.x, a.y);
    const gradient = Math.hypot(gx, gy);
    const sniff = clamp(gradient * 150 * a.genes.smell);
    const dx = target
      ? target.x - a.x
      : 0.42 *
        (Math.cos(a.drift) * (1 - sniff) + (sniff * gx) / (gradient || 1));
    const dy = target
      ? target.y - a.y
      : 0.42 *
        (Math.sin(a.drift) * (1 - sniff) + (sniff * gy) / (gradient || 1));
    a.focus = other?.id ?? null;
    a.goal = [a.x + dx, a.y + dy];
    a.tracking = target ? "sight" : sniff > 0.5 ? "scent" : "exploration";
    return controller.frame(a, other, dx, dy);
  }
  function think(s, a, models) {
    const [group, seed] = a.policy.split("-");
    const out = controller.decide(
      models.policies[group][seed],
      a.brain,
      a.memory,
      perceive(s, a),
      s.mode,
      a.genes.retention,
    );
    a.recall = out.recall;
    a.affect = out.affect;
    return out.move;
  }
  function hunt(s, v) {
    let chosen = null,
      range = 1.65;
    if (v.cool <= 0)
      for (const a of s.agents) {
        const d = dist(v, a);
        if (d < range && visible(s, v, a)) {
          range = d;
          chosen = a;
        }
      }
    v.target = chosen?.id ?? null;
    if (chosen)
      return [(chosen.x - v.x) / (range || 1), (chosen.y - v.y) / (range || 1)];
    const theta = v.heading + 0.58 * (random(s) - 0.5);
    return [0.63 * Math.cos(theta), 0.63 * Math.sin(theta)];
  }
  function move(s, a, command, speed) {
    let [u, v] = command;
    // Shared locomotor constraints and local collision avoidance.
    u += clamp((0.28 - a.x) * 4) - clamp((a.x - W + 0.28) * 4);
    v += clamp((0.28 - a.y) * 4) - clamp((a.y - H + 0.28) * 4);
    for (const r of s.rocks) {
      const d = dist(a, r) || 1;
      if (d < r.r + 0.2) {
        const push = clamp((r.r + 0.2 - d) * 6);
        u += (push * (a.x - r.x)) / d;
        v += (push * (a.y - r.y)) / d;
      }
    }
    const scale = speed / Math.max(1, Math.hypot(u, v));
    a.vx = 0.35 * a.vx + 0.65 * u * scale;
    a.vy = 0.35 * a.vy + 0.65 * v * scale;
    a.x += a.vx;
    a.y += a.vy;
    for (const r of s.rocks) {
      const d = dist(a, r);
      if (d < r.r + 0.065) {
        const angle = Math.atan2(a.y - r.y, a.x - r.x);
        a.x = r.x + (r.r + 0.065) * Math.cos(angle);
        a.y = r.y + (r.r + 0.065) * Math.sin(angle);
      }
    }
    a.x = clamp(a.x, 0.07, W - 0.07);
    a.y = clamp(a.y, 0.07, H - 0.07);
    if (Math.hypot(a.vx, a.vy) > 0.003) a.heading = Math.atan2(a.vy, a.vx);
  }
  function digest(s, a) {
    a.age++;
    a.food = 0;
    a.pain *= 0.7;
    const effort = (a.vx * a.vx + a.vy * a.vy) / 0.078 ** 2;
    a.energy -=
      0.00055 +
      0.00096 * effort +
      0.00012 * a.genes.sight +
      0.00008 * a.genes.smell;
    for (const p of s.plants) {
      if (p.mass <= 0.003 || dist(p, a) > 0.16) continue;
      const amount = Math.min(0.028, p.mass);
      p.mass -= amount;
      const quality = p.flavor === s.good ? 1 : 0.28;
      a.food = (quality * amount) / 0.028;
      if (!s.freeze)
        a.taste[p.flavor] += a.genes.plasticity * (quality - a.taste[p.flavor]);
      a.energy = clamp(a.energy + 0.014 * a.food);
      break;
    }
    if (a.health > 0 && a.energy > 0.45)
      a.health = Math.min(1, a.health + 0.00085);
    if (s.tick % 3 === 0) {
      a.trail.push([a.x, a.y]);
      if (a.trail.length > 36) a.trail.shift();
      a.signals.push([a.brain.alarm, a.brain.stress, a.energy]);
      if (a.signals.length > 90) a.signals.shift();
    }
  }
  function tick(s, models) {
    s.tick++;
    s.light = lightAt(s.tick);
    for (const p of s.plants)
      p.mass = clamp(p.mass + 0.0045 * s.light * s.growth);
    if (s.tick % 3 === 1) diffuse(s);
    const actions = s.agents.map((a) => think(s, a, models));
    const drives = s.visitors.map((v) => hunt(s, v));
    s.agents.forEach((a, i) => move(s, a, actions[i], 0.078 * a.genes.speed));
    s.visitors.forEach((v, i) => {
      move(s, v, drives[i], 0.052);
      if (--v.cool > 0) return;
      const a = s.agents.find((a) => dist(a, v) < 0.132);
      if (a) {
        learn(
          s,
          a,
          v.hue,
          v.hue === s.danger && random(s) < 0.8,
          models.contact,
        );
        v.cool = 50;
        v.heading += Math.PI;
      }
    });
    // Rotate feeding priority so the founding order does not control access.
    if (s.agents.length) s.agents.push(s.agents.shift());
    for (const a of s.agents) digest(s, a);
    s.agents = s.agents.filter((a) => {
      const cause =
        a.health <= 0
          ? "injury"
          : a.energy <= 0
            ? "hunger"
            : a.age >= 3200
              ? "age"
              : null;
      if (cause) {
        s.deaths++;
        log(s, "#" + a.id + " died · " + cause);
      }
      return !cause;
    });
    for (const a of [...s.agents]) {
      if (
        a.energy > 0.89 &&
        a.health > 0.5 &&
        a.age >= 240 &&
        s.tick - a.lastBirth > 350 &&
        s.agents.length < LIMIT
      ) {
        spawn(s, { x: a.x, y: a.y }, a);
      }
    }
    if (s.tick % 25 === 0) {
      const n = s.agents.length;
      const avg = (fn) => s.agents.reduce((v, a) => v + fn(a), 0) / (n || 1);
      s.history.push({
        tick: s.tick,
        count: n,
        energy: avg((a) => a.energy),
        speed: avg((a) => a.genes.speed),
        biomass: s.plants.reduce((v, p) => v + p.mass, 0),
        bites: s.bites,
        births: s.births,
        deaths: s.deaths,
      });
      if (s.history.length > 500) s.history.shift();
    }
    return s;
  }
  function reverse(s) {
    s.danger *= -1;
    log(s, "Danger switched to " + color(s.danger));
  }
  function restore(text) {
    const s = JSON.parse(text);
    const valid = (ok) => {
      if (!ok) throw Error("Invalid colony snapshot or unsupported version");
    };
    const unit = (v) => Number.isFinite(v) && v >= 0 && v <= 1;
    const uint = (v) => Number.isSafeInteger(v) && v >= 0;
    const point = (p) => unit(p.x / W) && unit(p.y / H);
    const vector = (v, n) =>
      Array.isArray(v) && v.length === n && v.every(Number.isFinite);
    const lists = {
      agents: LIMIT,
      visitors: 20,
      plants: 100,
      rocks: 10,
      scent: NX * NY,
      history: 500,
      events: 60,
    };
    valid(
      s?.version === 1 &&
        modes.includes(s.mode) &&
        uint(s.rng) &&
        uint(s.tick) &&
        uint(s.next) &&
        uint(s.seed),
    );
    for (const [k, n] of Object.entries(lists))
      valid(Array.isArray(s[k]) && s[k].length <= n);
    valid(
      [s.births, s.deaths, s.bites, s.generation].every(uint) &&
        unit(s.light) &&
        unit(s.growth / 3),
    );
    valid(
      [1, -1].includes(s.danger) &&
        [0, 1].includes(s.good) &&
        vector(s.scent, NX * NY),
    );
    for (const p of s.plants)
      valid(
        point(p) &&
          p.x < W &&
          p.y < H &&
          unit(p.mass) &&
          [0, 1].includes(p.flavor),
      );
    for (const p of s.rocks) valid(point(p) && unit(p.r));
    for (const v of [...s.agents, ...s.visitors])
      valid(
        point(v) &&
          uint(v.id) &&
          [v.vx, v.vy, v.heading].every(Number.isFinite),
      );
    for (const v of s.visitors)
      valid([1, -1].includes(v.hue) && Number.isFinite(v.cool));
    for (const a of s.agents) {
      valid(
        founders.includes(a.policy) &&
          uint(a.age) &&
          unit(a.energy) &&
          unit(a.health) &&
          unit(a.brain.alarm) &&
          unit(a.brain.stress),
      );
      valid(
        vector(a.memory.risk, 2) &&
          (!a.memory.hidden || vector(a.memory.hidden, 8)) &&
          vector(a.taste, 2),
      );
      valid(
        !a.brain.history ||
          (a.brain.history.length === 3 &&
            a.brain.history.every((v) => vector(v, 8)) &&
            vector(a.brain.latent, 4)),
      );
      valid(
        a.signals.length <= 90 &&
          a.signals.every((v) => vector(v, 3)) &&
          a.trail.length <= 36 &&
          a.trail.every((v) => vector(v, 2)),
      );
      valid(
        Array.isArray(a.experience) &&
          a.experience.length <= 10 &&
          a.experience.every((v) => uint(v.tick)),
      );
      valid([a.food, a.pain, a.drift, a.lastBirth].every(Number.isFinite));
      for (const [key, [lo, hi]] of Object.entries(traits))
        valid(
          a.genes[key] >= lo &&
            a.genes[key] <= hi &&
            Number.isFinite(a.genes[key]),
        );
    }
    valid(s.events.every((e) => uint(e.tick) && typeof e.message === "string"));
    valid(
      s.history.every((r) =>
        [
          r.tick,
          r.count,
          r.energy,
          r.speed,
          r.biomass,
          r.bites,
          r.births,
          r.deaths,
        ].every(Number.isFinite),
      ),
    );
    return s;
  }
  return {
    restore,
    W,
    H,
    NX,
    NY,
    DAY,
    LIMIT,
    traits,
    modes,
    create,
    tick,
    plant,
    spawn,
    visitor,
    reverse,
    visible,
    learn,
    risk,
    perceive,
    log,
    dist,
  };
})();
if (typeof module !== "undefined") module.exports = Ecosystem;
