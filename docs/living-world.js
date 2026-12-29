// A host for the visual controller. One sensory snapshot, simultaneous
// decisions, swept contacts, survival, paid births, then material renewal.
// There is no renderer, wall clock or source of implicit randomness here.
"use strict";
const LivingWorld = (() => {
  const eye =
    typeof module === "undefined" ? SurfaceEye : require("./surface-eye.js");
  const side = 5.2,
    slots = 16,
    surfaces = 144,
    tau = 2 * Math.PI,
    format = "artificial-life/nursery/1";
  const policies = [
    197011, 197017, 197029, 197037, 197049, 197061, 197071, 197079,
  ];
  const rates = [0, 0.04, 0.2, 0.5];
  const array = (n, f) => Array.from({ length: n }, (_, i) => f(i));
  const zero = (n) => Array(n).fill(0);
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  const wrap = (x) => eye.wrap(x, side);
  const delta = (x) => eye.delta(x, side);

  // Draws depend on a named use, tick and physical slot. An extra child,
  // missed meal or user action in one branch never consumes another draw.
  function mix(x) {
    x = Math.imul(x ^ (x >>> 16), 0x7feb352d);
    x = Math.imul(x ^ (x >>> 15), 0x846ca68b);
    return (x ^ (x >>> 16)) >>> 0;
  }
  function stream(s, kind, index = 0) {
    let x = mix(mix(s.seed) ^ mix(kind * 65537 + index) ^ mix(s.tick + 1019));
    return () => {
      x = (x + 0x9e3779b9) >>> 0;
      return (mix(x) + 0.5) / 4294967296;
    };
  }
  const normal = (u) => Math.sqrt(-2 * Math.log(u())) * Math.cos(tau * u());
  const unit = (a) => {
    const n = Math.hypot(...a);
    return a.map((x) => x / n);
  };
  function record(s, kind, message) {
    s.log.unshift({ kind, message, tick: s.tick });
    if (s.log.length > 80) s.log.pop();
  }
  function point(x, y) {
    return { x, y };
  }
  function pigment(s, material) {
    return s.spectra[material];
  }
  function particle(s, u, index = null, at = null) {
    const kind = index ?? Math.floor(4 * u());
    const speed = 0.105 + 0.05 * u(),
      angle = tau * u();
    return {
      kind,
      r: 0.115,
      ...(at ?? point(u() * side, u() * side)),
      vx: speed * Math.cos(angle),
      vy: speed * Math.sin(angle),
      material: pigment(s, kind).map((x) => x + 0.035 * normal(u)),
      active: true,
    };
  }
  function available(p, bodies) {
    return bodies.every(
      (b) =>
        !b || delta(p.x - b.x) ** 2 + delta(p.y - b.y) ** 2 > (p.r + b.r) ** 2,
    );
  }
  function mutate(values, u, enabled) {
    return values.map((x) =>
      enabled && u() < 1 / 18 ? clamp(x + 0.16 * normal(u), -1.5, 1.5) : x,
    );
  }
  function develop(s, brain, slot, at, parent = null) {
    const id = s.nextId++;
    const child = !!parent;
    const connections = child
      ? mutate(parent.connections, stream(s, 10, slot), s.mutation)
      : zero(18);
    const marker = child
      ? mutate(parent.marker, stream(s, 11, slot), s.mutation)
      : zero(18);
    const changes = child
      ? connections.filter((v, i) => v !== parent.connections[i]).length
      : 0;
    if (child) {
      parent.energy -= 12;
      parent.children++;
      s.counts.births++;
      s.counts.mutations += changes;
    }
    return {
      id,
      family: parent?.family ?? id,
      parent: parent?.id ?? 0,
      ancestors: child ? parent.ancestors.concat(parent.id).slice(-12) : [],
      generation: child ? parent.generation + 1 : 0,
      age: 0,
      children: 0,
      changes,
      ...at,
      vx: 0,
      vy: 0,
      r: 0.085,
      material: s.coating,
      energy: child ? 12 : 16,
      integrity: 28,
      lastTouch: zero(6),
      feedback: [0, 0],
      memory: brain.initial(),
      connections,
      marker,
      attention: zero(64),
      depths: zero(64),
      lastAction: 0,
      meals: 0,
      injuries: 0,
      guestMeals: 0,
      guestInjuries: 0,
    };
  }
  function census(s) {
    const live = s.bodies.filter(Boolean);
    const families = {};
    for (const b of live) families[b.family] = (families[b.family] ?? 0) + 1;
    return {
      tick: s.tick,
      living: live.length,
      families,
      generation: Math.max(0, ...live.map((b) => b.generation)),
      ...s.counts,
    };
  }
  function remember(s) {
    s.history.push(census(s));
    if (s.history.length > 256) s.history.shift();
  }
  function create(brain, seed = 31415) {
    if (
      !Number.isSafeInteger(seed) ||
      seed < 0 ||
      seed > 0xffffffff ||
      !policies.includes(brain.seed)
    )
      throw new Error("Unknown seed or policy");
    const s = {
      format,
      seed,
      policy: brain.seed,
      tick: 0,
      nextId: 1,
      edits: 0,
      supply: 2,
      mutation: true,
      recall: true,
      reversed: false,
      history: [],
      log: [],
      counts: {
        births: 0,
        deaths: 0,
        meals: 0,
        injuries: 0,
        mutations: 0,
        guestMeals: 0,
        guestInjuries: 0,
        introduced: 0,
      },
    };
    const u = stream(s, 1);
    s.spectra = array(4, () => unit(array(6, () => normal(u))));
    // Shuffle two nourishing and two damaging types, independently of light.
    const rank = array(4, () => u());
    const threshold = rank.slice().sort((a, b) => a - b)[1];
    s.safe = rank.map((x) => x <= threshold);
    s.coating = unit(array(6, () => normal(u)));
    const a = unit(array(6, () => normal(u))),
      b = array(6, () => normal(u));
    const projection = b.reduce((v, x, i) => v + x * a[i], 0);
    s.guestColors = [a, unit(b.map((x, i) => x - projection * a[i]))];
    s.visitor = {
      active: false,
      appearance: 0,
      mode: "meal",
      r: 0.115,
      x: side / 2,
      y: side / 2,
      vx: 0,
      vy: 0,
      to: null,
      ready: true,
      material: s.guestColors[0].slice(),
    };
    s.bodies = array(slots, (i) =>
      i < 12 ? develop(s, brain, i, point(u() * side, u() * side)) : null,
    );
    s.field = array(surfaces, (i) => {
      const p = particle(s, stream(s, 2, i));
      p.active = available(p, s.bodies);
      return p;
    });
    record(s, "start", "Twelve founders entered with empty contact memories.");
    remember(s);
    return s;
  }

  function safe(s, p) {
    return s.safe[p.kind] !== s.reversed;
  }
  function apply(s, brain, action) {
    if (s.policy !== brain.seed)
      throw new Error("Use this world's own network");
    const v = s.visitor;
    const pos = () => {
      if (
        ![action.x, action.y].every(
          (x) => Number.isFinite(x) && x >= 0 && x <= side,
        )
      )
        throw new Error("Choose a point inside the habitat");
      return point(wrap(action.x), wrap(action.y));
    };
    switch (action.type) {
      case "visitor":
        if (typeof action.on !== "boolean")
          throw new Error("Use an active flag");
        if (v.active === action.on) return;
        v.active = action.on;
        v.ready = true;
        v.to = null;
        v.vx = 0;
        v.vy = 0;
        record(
          s,
          "visitor",
          v.active
            ? "Visitor entered the habitat."
            : "Visitor left the habitat.",
        );
        break;
      case "target":
        if (!v.active) throw new Error("Enter the habitat first");
        v.to = pos();
        break;
      case "mode":
        if (!["pass", "meal", "injury"].includes(action.mode))
          throw new Error("Unknown contact");
        v.mode = action.mode;
        break;
      case "appearance":
        if (![0, 1].includes(action.index))
          throw new Error("Unknown appearance");
        v.appearance = action.index;
        v.material = s.guestColors[v.appearance].slice();
        record(
          s,
          "visitor",
          "Visitor now wears " + (v.appearance ? "violet." : "gold."),
        );
        break;
      case "supply":
        if (
          !Number.isInteger(action.level) ||
          rates[action.level] === undefined
        )
          throw new Error("Unknown supply rate");
        s.supply = action.level;
        record(
          s,
          "change",
          "Replenishment changed to " +
            100 * rates[s.supply] +
            "% per empty slot.",
        );
        break;
      case "mutation":
      case "recall":
      case "reversed":
        if (typeof action.on !== "boolean")
          throw new Error("Use an on or off setting");
        s[action.type] = action.on;
        record(
          s,
          "change",
          action.type === "reversed"
            ? s.reversed
              ? "Material effects reversed."
              : "Original effects restored."
            : (action.type === "recall"
                ? "Contact recall"
                : "Mutation at birth") +
                (action.on ? " enabled." : " disabled."),
        );
        break;
      case "plant": {
        const where = pos(),
          u = stream(s, 20, s.edits++);
        const options = array(4, (i) => i).filter(
          (i) => s.safe[i] !== s.reversed,
        );
        const kind = options[Math.floor(u() * options.length)];
        const free = s.field.findIndex((p) => !p.active);
        s.field[free < 0 ? Math.floor(u() * surfaces) : free] = particle(
          s,
          u,
          kind,
          where,
        );
        record(s, "change", "Added one safe meal.");
        break;
      }
      case "introduce": {
        const free = s.bodies.indexOf(null);
        if (free < 0) throw new Error("All sixteen places are occupied.");
        const b = develop(s, brain, free, pos());
        s.bodies[free] = b;
        s.counts.introduced++;
        record(s, "birth", "Introduced founder #" + b.id + ".");
        break;
      }
      default:
        throw new Error("Unknown intervention");
    }
  }
  function steerVisitor(v) {
    v.vx = 0;
    v.vy = 0;
    if (!v.active || !v.to) return;
    const dx = delta(v.to.x - v.x),
      dy = delta(v.to.y - v.y);
    const d = Math.hypot(dx, dy),
      f = d > 0.13 ? 0.13 / d : 1;
    v.vx = f * dx;
    v.vy = f * dy;
    if (f === 1) v.to = null;
  }
  function contact(s, objects, p, index) {
    let winner = -1,
      first = Infinity,
      priority = Infinity;
    const draw = stream(s, 6, index);
    for (let i = 0; i < slots; i++) {
      const choice = draw(),
        b = objects[i];
      if (!b) continue;
      const t = eye.entry(b, p, side);
      if (
        Number.isFinite(t) &&
        (t < first || (t === first && choice < priority))
      ) {
        winner = i;
        first = t;
        priority = choice;
      }
    }
    return winner;
  }
  function move(p) {
    p.x = wrap(p.x + p.vx);
    p.y = wrap(p.y + p.vy);
  }
  function readings(s, brain, i, optical, depths = null) {
    const b = s.bodies[i];
    return {
      state: b.memory,
      obs: {
        spectrum: eye.sense(b, optical, brain.axes, { side, depths }),
        lastTouch: b.lastTouch,
        feedback: b.feedback,
        internal: [b.energy / 24, b.integrity / 28],
      },
      options: {
        draw: stream(s, 3, i)(),
        connections: b.connections,
        blockRecall: !s.recall,
      },
    };
  }
  // Use the same scene and motor quantile as the next decision. A visitor's
  // intent can change its velocity, but never its position before sensing.
  function observe(s, brain, id) {
    if (s.policy !== brain.seed)
      throw new Error("Use this world's own network");
    const i = s.bodies.findIndex((b) => b && b.id === id);
    if (i < 0) throw new Error("Choose a living creature.");
    const rest = s.bodies.filter(Boolean).concat(s.field);
    const inputs = readings(s, brain, i, rest.concat(s.visitor));
    if (s.visitor.active) {
      inputs.alternate = eye.sense(s.bodies[i], rest, brain.axes, { side });
      const coating = s.guestColors[1 - s.visitor.appearance];
      inputs.repaint = eye.sense(
        s.bodies[i],
        rest.concat({ ...s.visitor, material: coating }),
        brain.axes,
        { side },
      );
    }
    return structuredClone(inputs);
  }
  function advance(s, brain) {
    if (s.policy !== brain.seed)
      throw new Error("Use this world's own network");
    const v = s.visitor;
    steerVisitor(v);
    const optical = s.bodies.filter(Boolean).concat(s.field, v);
    const hits = array(slots, () => []);
    for (let i = 0; i < slots; i++) {
      const b = s.bodies[i];
      if (!b) continue;
      // Only the chosen velocity, attention and private state change here.
      // Optics depend on positions and materials, all still unchanged.
      const input = readings(s, brain, i, optical, b.depths);
      const reply = brain.step(input.state, input.obs, input.options);
      b.memory = reply.state;
      b.attention = reply.attention;
      b.lastAction = reply.action;
      const [dx, dy] = brain.commands[reply.action];
      b.vx = 0.065 * dx;
      b.vy = 0.065 * dy;
    }
    const used = new Set();
    s.field.forEach((p, i) => {
      if (!p.active) return;
      const k = contact(s, s.bodies, p, i);
      if (k < 0) return;
      hits[k].push({
        spectrum: pigment(s, p.kind),
        meal: 1,
        harm: Number(!safe(s, p)),
      });
      used.add(i);
    });
    if (v.active) {
      const k = contact(s, s.bodies, v, surfaces);
      // At most one pulse per encounter. The visitor needs to move clear
      // of all bodies before another pulse can be delivered.
      if (k < 0) v.ready = true;
      else if (v.ready && v.mode !== "pass") {
        const b = s.bodies[k],
          harm = Number(v.mode === "injury"),
          meal = 1 - harm;
        hits[k].push({ spectrum: v.material, meal, harm });
        b.guestMeals += meal;
        b.guestInjuries += harm;
        s.counts.guestMeals += meal;
        s.counts.guestInjuries += harm;
        v.ready = false;
        record(
          s,
          "visitor",
          "Visitor " + (harm ? "injured" : "fed") + " #" + b.id + ".",
        );
      }
      move(v);
    }

    const bids = [];
    for (let i = 0; i < slots; i++) {
      const b = s.bodies[i];
      if (!b) continue;
      move(b);
      const key = zero(6);
      let meals = 0,
        injuries = 0;
      for (const hit of hits[i]) {
        for (let k = 0; k < 6; k++) key[k] += hit.spectrum[k] / hits[i].length;
        meals += hit.meal;
        injuries += hit.harm;
      }
      b.lastTouch = key;
      b.feedback = [meals, injuries];
      b.meals += meals;
      b.injuries += injuries;
      s.counts.meals += meals;
      s.counts.injuries += injuries;
      b.energy = clamp(b.energy - 1 + 14 * meals, 0, 24);
      b.integrity = clamp(b.integrity + 1 - 18 * injuries, 0, 28);
      b.age++;
      if (!b.energy || !b.integrity || b.age >= 128) {
        s.bodies[i] = null;
        s.counts.deaths++;
        record(
          s,
          "death",
          "#" +
            b.id +
            (!b.energy
              ? " ran out of energy."
              : !b.integrity
                ? " died of injuries."
                : " reached its lifespan."),
        );
      } else if (b.age >= 8 && b.energy >= 18)
        bids.push({ b, rank: stream(s, 7, i)(), slot: i });
    }
    // Avoid all surviving bodies during release. Children appear only
    // after the current movement, and start with empty private state.
    s.field.forEach((p, i) => {
      const u = stream(s, 8, i),
        trial = u();
      if (p.active) {
        move(p);
        if (used.has(i) || trial < 0.0125) p.active = false;
      } else if (trial < rates[s.supply]) {
        const q = particle(s, stream(s, 9, i));
        if (available(q, s.bodies)) s.field[i] = q;
      }
    });
    bids.sort((a, b) => a.rank - b.rank);
    for (const { b, slot } of bids) {
      const i = s.bodies.indexOf(null);
      if (i === -1) break;
      const angle = tau * stream(s, 12, slot)();
      const origin = point(
        wrap(b.x + 0.3 * Math.cos(angle)),
        wrap(b.y + 0.3 * Math.sin(angle)),
      );
      const child = develop(s, brain, i, origin, b);
      s.bodies[i] = child;
      record(
        s,
        "birth",
        "#" +
          b.id +
          " had #" +
          child.id +
          " · generation " +
          child.generation +
          ".",
      );
    }
    s.tick++;
    if (s.tick % 4 === 0) remember(s);
    return s;
  }

  const int = (x, lo = 0, hi = Number.MAX_SAFE_INTEGER) =>
    Number.isSafeInteger(x) && x >= lo && x <= hi;
  const valid = (x, min, max) => Number.isFinite(x) && x >= min && x <= max;
  function check(ok) {
    if (!ok) throw new Error("Invalid or incompatible vivarium save.");
  }
  const list = (x, n) => Array.isArray(x) && x.length === n;
  const vec = (x, n, lo, hi) => list(x, n) && x.every((a) => valid(a, lo, hi));
  const spectrum = (x) =>
    vec(x, 6, -1.0001, 1.0001) && Math.abs(Math.hypot(...x) - 1) < 0.00001;
  const location = (p) => p && valid(p.x, 0, side) && valid(p.y, 0, side);
  const bool = (x) => typeof x === "boolean";
  const countKeys = [
    "births",
    "deaths",
    "mutations",
    "meals",
    "injuries",
    "guestMeals",
    "guestInjuries",
    "introduced",
  ];
  function validate(s, brain) {
    check(
      s &&
        s.format === format &&
        s.policy === brain.seed &&
        policies.includes(s.policy) &&
        int(s.seed, 0, 0xffffffff) &&
        int(s.tick) &&
        int(s.edits) &&
        int(s.nextId, 13) &&
        int(s.supply, 0, 3),
    );
    check(
      [s.mutation, s.recall, s.reversed].every(bool) &&
        list(s.safe, 4) &&
        s.safe.every(bool) &&
        s.safe.filter(Boolean).length === 2,
    );
    check(
      list(s.spectra, 4) &&
        list(s.guestColors, 2) &&
        s.spectra.concat(s.guestColors).every(spectrum) &&
        spectrum(s.coating),
    );
    check(
      list(s.bodies, slots) &&
        list(s.field, surfaces) &&
        countKeys.every((k) => int(s.counts[k])),
    );
    function motion(p, r) {
      check(
        location(p) &&
          p.r === r &&
          valid(p.vx, -0.16, 0.16) &&
          valid(p.vy, -0.16, 0.16) &&
          vec(p.material, 6, -2, 2),
      );
    }
    const v = s.visitor;
    motion(v, 0.115);
    check(
      bool(v.ready) &&
        bool(v.active) &&
        int(v.appearance, 0, 1) &&
        ["pass", "meal", "injury"].includes(v.mode) &&
        (v.to === null || location(v.to)) &&
        v.material.every((x, i) => x === s.guestColors[v.appearance][i]),
    );
    for (const p of s.field) {
      motion(p, 0.115);
      check(bool(p.active) && int(p.kind, 0, 3));
    }
    const seen = new Set();
    for (const b of s.bodies) {
      if (b === null) continue;
      motion(b, 0.085);
      check(
        int(b.id, 1, s.nextId - 1) &&
          !seen.has(b.id) &&
          int(b.family, 1, b.id) &&
          int(b.parent, 0, b.id - 1) &&
          int(b.age, 0, 127) &&
          int(b.integrity, 1, 28) &&
          int(b.energy, 1, 24) &&
          int(b.changes, 0, 18) &&
          int(b.generation, 0, s.tick) &&
          int(b.lastAction, 0, 8),
      );
      check(
        vec(b.connections, 18, -1.5, 1.5) &&
          vec(b.marker, 18, -1.5, 1.5) &&
          vec(b.lastTouch, 6, -1.001, 1.001) &&
          vec(b.feedback, 2, 0, surfaces + 1) &&
          vec(b.attention, 64, 0, 1) &&
          vec(b.depths, 64, 0, 2.2) &&
          list(b.ancestors, Math.min(12, b.generation)) &&
          b.ancestors.every((x) => int(x, 1, b.id - 1)) &&
          (b.ancestors.at(-1) ?? 0) === b.parent &&
          b.material.every((x, i) => x === s.coating[i]),
      );
      check(
        ["meals", "injuries", "children", "guestMeals", "guestInjuries"].every(
          (k) => int(b[k]),
        ),
      );
      brain.validate(b.memory);
      seen.add(b.id);
    }
    check(
      s.nextId === 13 + s.counts.births + s.counts.introduced &&
        seen.size + s.counts.deaths === s.nextId - 1,
    );
    check(
      Array.isArray(s.log) &&
        s.log.length <= 80 &&
        s.log.every(
          (row) =>
            int(row.tick, 0, s.tick) &&
            ["start", "birth", "death", "change", "visitor"].includes(
              row.kind,
            ) &&
            typeof row.message === "string" &&
            row.message.length < 200,
        ),
    );
    check(
      Array.isArray(s.history) &&
        s.history.length <= 256 &&
        s.history.length >= 1,
    );
    for (const row of s.history) {
      check(
        int(row.tick, 0, s.tick) &&
          int(row.living, 0, slots) &&
          int(row.generation, 0, row.tick) &&
          countKeys.every((k) => int(row[k])),
      );
      let n = 0;
      for (const [id, count] of Object.entries(row.families)) {
        check(
          String(+id) === id &&
            int(+id, 1, s.nextId - 1) &&
            int(count, 1, slots),
        );
        n += count;
      }
      check(n === row.living);
    }
    return s;
  }

  // One editable world, its optional unedited continuation and a snapshot
  // from which either branch can be tried again. No observer state is sensed.
  const begin = (brain, seed) => ({
    current: create(brain, seed),
    control: null,
    origin: null,
  });
  function fork(pair) {
    if (pair.control) throw new Error("Finish the current comparison first.");
    pair.control = structuredClone(pair.current);
    pair.origin = structuredClone(pair.current);
  }
  function finish(pair, choice) {
    if (!pair.control || !["keep", "control", "retry"].includes(choice))
      throw new Error("Select a comparison to finish.");
    if (choice === "retry") {
      pair.current = structuredClone(pair.origin);
      pair.control = structuredClone(pair.origin);
      return;
    }
    if (choice === "control") pair.current = pair.control;
    pair.origin = null;
    pair.control = null;
  }
  function tick(pair, brain) {
    if (pair.control) advance(pair.control, brain);
    return advance(pair.current, brain);
  }
  function restore(json, brain) {
    if (typeof json !== "string" || json.length > 8000000)
      throw new Error("Use a vivarium save up to 8 MB.");
    const pair = JSON.parse(json);
    const current = validate(pair.current, brain);
    if (pair.control !== null || pair.origin !== null) {
      const a = validate(pair.control, brain),
        b = validate(pair.origin, brain);
      check(
        current.seed === a.seed &&
          current.seed === b.seed &&
          current.tick === a.tick &&
          b.tick <= a.tick,
      );
    }
    return pair;
  }
  return {
    side,
    slots,
    surfaces,
    format,
    policies,
    rates,
    create,
    observe,
    census,
    apply,
    advance,
    validate,
    begin,
    fork,
    finish,
    tick,
    restore,
    safe,
    wrap,
    delta,
  };
})();
if (typeof module !== "undefined") module.exports = LivingWorld;
