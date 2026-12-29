// A bounded habitat for the same visual controllers as the population study.
// Only sense() crosses into the brain. Food, species, names, player intent
// and the meaning of each surface stay on the host side of that boundary.
"use strict";
const PondWorld = (() => {
  const eye =
    typeof module === "undefined" ? SurfaceEye : require("./surface-eye.js");
  const width = 7.6,
    height = 4.8,
    hz = 12,
    dt = 1 / hz,
    tau = Math.PI * 2;
  const format = "artificial-life/pond/1";
  const cap = 6;
  const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
  const distance = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
  const angle = (a, b) => Math.atan2(b.y - a.y, b.x - a.x);
  const turn = (a, b) => Math.atan2(Math.sin(b - a), Math.cos(b - a));
  const direction = (x, y, r, t) => ({
    x: x + r * Math.cos(t),
    y: y + r * Math.sin(t),
  });
  const point = (p, pad = 0.36) => ({
    x: clamp(p.x, pad, width - pad),
    y: clamp(p.y, pad, height - pad),
  });
  const empty = () => [0, 0, 0, 0, 0, 0];
  const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
  const unit = (a) => a.map((v) => v / Math.max(1e-9, Math.hypot(...a)));
  const clone = (s) => structuredClone(s);
  // Independent keyed draws keep a fork repeatable even if a birth is prevented.
  function mix(x) {
    x = Math.imul(x ^ (x >>> 16), 0x7feb352d);
    x = Math.imul(x ^ (x >>> 15), 0x846ca68b);
    return (x ^ (x >>> 16)) >>> 0;
  }
  function rand(s, where, k = 0, when = s.tick) {
    return (
      (mix(s.seed ^ mix(where * 13927 + k) ^ mix(when + 1023)) + 0.5) /
      4294967296
    );
  }
  function spectrum(s, i) {
    return unit(empty().map((_, j) => 2 * rand(s, 9, i * 6 + j, 0) - 1));
  }
  function note(s, type, b, p = null, data = {}) {
    s.events.push({
      id: s.seq++,
      tick: s.tick,
      type,
      body: b?.id ?? null,
      x: p?.x ?? b?.x ?? 0,
      y: p?.y ?? b?.y ?? 0,
      ...data,
    });
    if (s.events.length > 64) s.events.shift();
  }
  const surfaces = (s) =>
    s.bodies.concat(s.fruit, s.hunter ?? [], s.light ?? []);
  function location(s, index, pad = 0.6) {
    let best = -1,
      place = null;
    const items = surfaces(s);
    for (let i = 0; i < 10; i++) {
      const p = {
        x: pad + (width - 2 * pad) * rand(s, index, 2 * i),
        y: pad + (height - 2 * pad) * rand(s, index, 2 * i + 1),
      };
      const d = Math.min(8, ...items.map((b) => distance(b, p) - b.r));
      if (d > best) {
        best = d;
        place = p;
      }
      if (d > 1.4) break;
    }
    return place;
  }
  function hatch(s, brain, where, parent = null) {
    const id = s.next++;
    const phi = parent
      ? angle(parent, where)
      : id === 1
        ? -0.17
        : rand(s, 12, id) * tau;
    const change = (k) => 2 * rand(s, 13 + k, id) - 1;
    const build = (k) =>
      clamp((parent?.genes[k] ?? 1) + 0.065 * change(k), 0.78, 1.24);
    const b = {
      id,
      parent: parent?.id ?? null,
      generation: parent ? parent.generation + 1 : 0,
      family: parent?.family ?? id,
      age: 0,
      children: 0,
      rest: 0,
      hurt: 0,
      cooldown: 0,
      meals: 0,
      wounds: 0,
      help: 0,
      escapes: 0,
      ...point(where),
      phi,
      vx: 0,
      vy: 0,
      r: parent ? 0.135 : 0.2,
      material: s.coats.body,
      genes: parent || id > 1 ? [build(0), build(1)] : [1, 1],
      energy: parent ? 0.32 : 0.23,
      health: 1,
      memory: brain.initial(),
      lastTouch: empty(),
      feedback: [0, 0],
      speed: 0,
      effort: 0,
      neutral: [],
    };
    if (parent) {
      parent.energy -= 0.39;
      parent.cooldown = 60 * hz;
      parent.children++;
      s.births++;
    }
    s.bodies.push(b);
    note(s, "hatch", b, null, { parent: b.parent, generation: b.generation });
    return b;
  }
  function addFruit(s, where, source = "wild") {
    const fruit = {
      id: s.item++,
      ...point(where, 0.42),
      r: 0.14,
      material: s.coats.fruit,
      vx: 0,
      vy: 0,
      born: s.tick,
      source,
    };
    if (s.fruit.length >= 10) s.fruit.shift();
    s.fruit.push(fruit);
    note(s, "fruit", null, fruit, { source, item: fruit.id });
    return fruit;
  }
  function create(brain, { seed = 87, weather = true, recall = true } = {}) {
    if (!Number.isSafeInteger(seed) || seed < 0 || seed > 0xffffffff)
      throw Error("Choose a valid pond seed.");
    const s = {
      format,
      policy: brain.seed,
      seed,
      tick: 0,
      next: 1,
      item: 1,
      seq: 1,
      weather,
      recall,
      bodies: [],
      hunter: null,
      light: null,
      fruit: [],
      events: [],
      births: 0,
      deaths: 0,
      attacks: 0,
      ripeAt: 10 * hz,
      raidAt: 6 * hz,
      coats: {},
    };
    // Physical spectra change with the pond. Characters and illustrations
    // represent our view. There is no stable color for "good" or "bad".
    for (const [i, key] of ["fruit", "hunter", "light", "body"].entries())
      s.coats[key] = spectrum(s, i);
    hatch(s, brain, { x: 1.82, y: 2.64 });
    addFruit(s, { x: 5.54, y: 2.06 });
    return s;
  }

  function known(b, surface) {
    return (
      b.memory.book.find((e) => dot(e.key, surface.material) > 0.9)?.effect ??
      null
    );
  }
  function nearest(items, p) {
    let best = Infinity,
      target = null;
    for (const q of items) {
      const d = distance(q, p);
      if (d < best) {
        best = d;
        target = q;
      }
    }
    return target;
  }
  function raid(s, where = null) {
    if ((s.hunter && s.hunter.state !== "leaving") || !s.bodies.length)
      return false;
    // The pursuer is an authored experimental stimulus. It takes a bearing,
    // telegraphs its strike, lunges, then leaves. It gets no second aim.
    const mark = where
      ? nearest(s.bodies, where)
      : s.bodies[Math.floor(rand(s, 61) * s.bodies.length)];
    if (!where) {
      const a = rand(s, 62) * tau;
      const places = Array.from({ length: 12 }, (_, i) =>
        point(direction(mark.x, mark.y, 2.7, a + (i * tau) / 12), 0.56),
      );
      where = places.find((p) => distance(mark, p) >= 2.65) ?? places[0];
    }
    const p = point(where, 0.33);
    s.hunter = {
      ...p,
      id: s.item++,
      r: 0.255,
      material: s.coats.hunter,
      vx: 0,
      vy: 0,
      phi: angle(p, mark),
      age: 0,
      state: "ready",
      target: mark.id,
      contact: null,
      source: s.tick === s.raidAt ? "wild" : "visitor",
      left: 0,
    };
    s.attacks++;
    s.raidAt = s.tick + (s.attacks === 1 ? 10 : 29) * hz;
    note(s, "arrive", mark, p, {
      item: s.hunter.id,
      known: !!known(mark, s.hunter),
    });
    return true;
  }
  function apply(s, brain, action) {
    const pos = () => {
      if (![action.x, action.y].every(Number.isFinite))
        throw Error("Choose a spot in the pond.");
      return point(action, 0.24);
    };
    switch (action.type) {
      case "fruit":
        return addFruit(s, pos(), "hand");
      case "hunter":
        return raid(s, pos());
      case "hatch":
        return s.bodies.length < cap ? hatch(s, brain, pos()) : false;
      case "recall":
      case "weather":
        if (typeof action.on !== "boolean") throw Error("Choose on or off.");
        s[action.type] = action.on;
        return true;
      case "light": {
        const p = pos();
        if (!s.light) {
          s.light = {
            ...p,
            r: 0.132,
            id: s.item++,
            material: s.coats.light,
            vx: 0,
            vy: 0,
            phi: 0,
            seenAt: s.tick,
          };
          note(s, "shine", null, p);
        }
        // This changes only what contact will do. The eye still receives
        // exactly the same material, shape and motion from the firefly.
        s.light.sting = action.sting === true;
        s.light.to = p;
        return true;
      }
      case "dark":
        s.light = null;
        return true;
      default:
        throw Error("Unknown pond intervention.");
    }
  }
  const lenses = new WeakMap();
  function lens(brain) {
    if (!lenses.has(brain)) {
      const sets = [-1, 0, 1].map((i) => {
        const theta = (tau * i) / 192,
          x = Math.cos(theta),
          y = Math.sin(theta);
        return Float64Array.from(
          brain.axes,
          (v, k) => x * v + (k % 2 ? 1 : -1) * y * brain.axes[k ^ 1],
        );
      });
      lenses.set(brain, sets);
    }
    return lenses.get(brain);
  }
  // A receptor has finite width. Of three samples that fall on it retain
  // the nearest. A fruit at the far end can otherwise fall between rays.
  function retina(b, brain, optical, trace = null) {
    const sources = trace ? new Array(64) : null;
    if (trace) trace.length = 64;
    const depth = new Float64Array(64).fill(Infinity),
      depths = new Float64Array(64);
    const image = new Float32Array(384);
    for (const axes of lens(brain)) {
      const band = eye.sense(b, optical, axes, { reach: 8.8, depths, sources });
      for (let k = 0; k < 64; k++)
        if (depths[k] < depth[k]) {
          depth[k] = depths[k];
          if (trace) trace[k] = sources[k];
          for (let j = k * 6; j < k * 6 + 6; j++) image[j] = band[j];
        }
    }
    return image;
  }
  // Habituation acts on an already occluded image. Surfaces which have
  // repeatedly produced touch without intake or pain lose salience.
  function adapt(image, b) {
    if (!b.neutral.length) return image;
    for (let i = 0; i < 384; i += 6) {
      const key = image.subarray(i, i + 6);
      for (const row of b.neutral)
        if (row.n >= 2 && dot(row.key, key) > 0.9) key.fill(0);
    }
    return image;
  }
  function pressure(b, p) {
    let row = b.neutral.find((q) => dot(q.key, p.material) > 0.9);
    if (row) row.n++;
    else
      b.neutral = [{ key: p.material.slice(), n: 1 }, ...b.neutral.slice(0, 3)];
  }
  function sense(s, b, brain, optical = surfaces(s), trace = null) {
    return {
      spectrum: adapt(retina(b, brain, optical, trace), b),
      internal: [b.energy, b.health],
      lastTouch: b.lastTouch.slice(),
      feedback: b.feedback.slice(),
    };
  }
  function command(reply, brain) {
    let x = 0,
      y = 0;
    // The actuator accepts graded drive. Sum the nine motor outputs in their
    // physical directions instead of sampling an unrelated compass step.
    for (let i = 0; i < reply.probabilities.length; i++) {
      const p = reply.probabilities[i];
      x += brain.commands[i][0] * p;
      y += brain.commands[i][1] * p;
    }
    return { x, y };
  }
  function decide(s, b, brain, optical = surfaces(s), recall = s.recall) {
    const obs = sense(s, b, brain, optical);
    const reply = brain.step(b.memory, obs, { blockRecall: !recall });
    return {
      ...command(reply, brain),
      memory: reply.state,
      attention: reply.attention,
    };
  }
  function muscles(b, m) {
    const strength = Math.hypot(m.x, m.y);
    const target = strength > 0.025 ? Math.atan2(m.y, m.x) : b.phi;
    const diff = turn(b.phi, target);
    // A stroke turns the body by a limited angle. The body coasts through
    // a turn. Handling a meal occupies the mouth and briefly damps thrust.
    b.phi += clamp(diff, -0.44 * b.genes[1], 0.44 * b.genes[1]);
    const pace = clamp(1.45 * strength, 0.13, 1);
    const demand =
      pace * (0.05 + 0.95 * clamp(Math.cos(diff))) * (b.rest ? 0.04 : 1);
    const speed = b.genes[0] * (1.18 + 0.25 * clamp(1 - b.health));
    b.speed +=
      (demand * speed - b.speed) * (demand * speed > b.speed ? 0.22 : 0.39);
    b.vx = b.speed * Math.cos(b.phi) * dt;
    b.vy = b.speed * Math.sin(b.phi) * dt;
    b.effort = strength;
  }
  function move(b) {
    const next = point({ x: b.x + b.vx, y: b.y + b.vy }, b.r + 0.175);
    b.x = next.x;
    b.y = next.y;
  }
  function hunterMove(s, h) {
    h.age++;
    const mark = s.bodies.find((b) => b.id === h.target);
    if (h.state === "ready") {
      if (mark) h.phi = angle(h, mark);
      if (h.age <= hz) return;
      h.state = "rush";
      note(s, "rush", mark, h, { item: h.id });
    }
    if (h.state === "rush") {
      h.vx = dt * 2.02 * Math.cos(h.phi);
      h.vy = dt * 2.02 * Math.sin(h.phi);
    } else {
      h.vx *= 0.85;
      h.vy *= 0.85;
    }
  }
  function lightMove(p) {
    const d = distance(p, p.to),
      k = Math.min(1, (dt * 3.4) / (d || 1));
    p.vx = k * (p.to.x - p.x);
    p.vy = k * (p.to.y - p.y);
    if (d > 0.01) p.phi = angle(p, p.to);
  }
  function encounter(s, p) {
    let first = Infinity,
      recipient = null;
    for (const b of s.bodies) {
      if (b.engaged) continue;
      const time = eye.entry(b, p);
      if (time < first) {
        first = time;
        recipient = b;
      }
    }
    return recipient;
  }
  function touch(s, b, surface, kind) {
    const hurt = kind === "bite" || kind === "sting";
    const energy = b.energy,
      health = b.health;
    const familiar = !!known(b, surface);
    b.lastTouch = surface.material.slice();
    b.neutral = b.neutral.filter((e) => dot(e.key, b.lastTouch) <= 0.9);
    b.feedback = hurt ? [0, 1] : [1, 0];
    b.engaged = true;
    if (hurt) {
      b.health = clamp(b.health - 0.36);
      b.wounds++;
      b.lastInjury = kind;
      b.hurt = hz;
      b.rest = 0;
    } else {
      b.energy = clamp(b.energy + 0.225);
      b.health = clamp(b.health + 0.045);
      b.meals++;
      b.rest = Math.round(hz * 0.85);
      if (kind === "gift") b.help++;
    }
    note(s, kind, b, surface, {
      item: surface.id,
      source: surface.source ?? "hand",
      energy: b.energy - energy,
      health: b.health - health,
      familiar,
    });
  }

  function settle(s, bodies, brain) {
    const survivors = [];
    for (const b of bodies) {
      b.age++;
      b.cooldown = Math.max(0, b.cooldown - 1);
      b.energy = clamp(b.energy - dt * (0.0065 + 0.0045 * b.speed * b.speed));
      if (!b.hurt) b.health = clamp(b.health + dt * 0.00095);
      if (b.parent) b.r = 0.135 + 0.065 * clamp(b.age / (hz * 22));
      if (b.health <= 0 || b.energy <= 0 || b.age >= hz * 300) {
        const cause =
          b.health <= 0
            ? (b.lastInjury ?? "bite")
            : b.energy <= 0
              ? "hunger"
              : "age";
        s.deaths++;
        note(s, "death", b, null, { cause, age: b.age });
      } else survivors.push(b);
    }
    s.bodies = survivors;
    for (const b of survivors.slice()) {
      if (s.bodies.length >= cap) break;
      if (
        b.energy > 0.845 &&
        b.age >= 36 * hz &&
        !b.cooldown &&
        b.health > 0.25
      ) {
        const theta = rand(s, 22, b.id) * tau;
        const spots = Array.from({ length: 8 }, (_, i) =>
          point(direction(b.x, b.y, 0.55, theta + (tau * i) / 8)),
        );
        const p = spots.find((p) =>
          s.bodies.every((q) => distance(p, q) > 0.37),
        );
        if (p) hatch(s, brain, p, b);
      }
    }
  }
  function weather(s) {
    if (!s.weather || !s.bodies.length) return;
    if (s.tick >= s.ripeAt) {
      if (s.fruit.length < Math.min(4, s.bodies.length + 1))
        addFruit(s, location(s, 23));
      s.ripeAt =
        s.tick + Math.round((hz * (10 + rand(s, 24) * 4)) / s.bodies.length);
    }
    if (s.tick >= s.raidAt) raid(s);
  }
  function beginStep(s, brain) {
    if (s.policy !== brain.seed)
      throw Error("Use the brain that belongs to this pond.");
    s.tick++;
    weather(s);
    return s;
  }
  function advance(s, brain, onApproach = null) {
    beginStep(s, brain);
    if (onApproach && s.hunter?.age === 0) onApproach(s);
    return resolve(s, brain);
  }
  // A replay checkpoint already includes any arrivals on its first tick.
  function resolve(s, brain) {
    const optical = surfaces(s);
    const decisions = s.bodies.map((b) => decide(s, b, brain, optical));
    for (const [i, b] of s.bodies.entries()) {
      b.rest = Math.max(0, b.rest - 1);
      b.hurt = Math.max(0, b.hurt - 1);
      b.memory = decisions[i].memory;
      b.lastTouch = empty();
      b.feedback = [0, 0];
      b.engaged = false;
      muscles(b, decisions[i]);
    }
    const h = s.hunter;
    if (h) {
      hunterMove(s, h);
      if (h.state === "rush") {
        const b = encounter(s, h);
        if (b) {
          touch(s, b, h, "bite");
          h.contact = b.id;
          h.state = "leaving";
        } else if (
          h.age >= hz * 3.25 ||
          h.x < 0.1 ||
          h.y < 0.1 ||
          h.x > width - 0.1 ||
          h.y > height - 0.1
        ) {
          const mark = s.bodies.find((b) => b.id === h.target);
          if (mark) {
            mark.escapes++;
            note(s, "miss", mark, h, { item: h.id });
          }
          h.state = "leaving";
        }
      }
      h.x += h.vx;
      h.y += h.vy;
      if (h.state === "leaving" && ++h.left >= 9) s.hunter = null;
    }
    const v = s.light;
    if (v) {
      lightMove(v);
      const b = encounter(s, v);
      if (b) {
        // An isolated return test ends at first contact, before an outcome.
        if (v.probe) note(s, "met", b, v, { item: v.id });
        else touch(s, b, v, v.sting ? "sting" : "gift");
        s.light = null;
      } else {
        v.x += v.vx;
        v.y += v.vy;
      }
    }
    s.fruit = s.fruit.filter((p) => {
      const b = encounter(s, p);
      if (b) touch(s, b, p, "eat");
      return !b && s.tick - p.born < 55 * hz;
    });
    for (const b of s.bodies) move(b);
    // Body contact displaces both surfaces. This is a mechanical constraint,
    // never a request to steer toward or away from a member of a species.
    for (let i = 0; i < s.bodies.length; i++)
      for (let j = 0; j < i; j++) {
        const a = s.bodies[i],
          b = s.bodies[j],
          d = distance(a, b);
        if (d < a.r + b.r) {
          if (!a.engaged) pressure(a, b);
          if (!b.engaged) pressure(b, a);
          const k = (a.r + b.r - d) / 2,
            t = angle(a, b);
          Object.assign(
            a,
            point(direction(a.x, a.y, k, t + Math.PI), a.r + 0.175),
          );
          Object.assign(b, point(direction(b.x, b.y, k, t), b.r + 0.175));
        }
      }
    settle(s, s.bodies, brain);
    return s;
  }
  return {
    create,
    apply,
    beginStep,
    advance,
    resolve,
    sense,
    retina,
    command,
    decide,
    muscles,
    known,
    clone,
    nearest,
    raid,
    angle,
    turn,
    distance,
    point,
    surfaces,
    dt,
    hz,
    width,
    height,
    cap,
    format,
  };
})();
if (typeof module !== "undefined") module.exports = PondWorld;
