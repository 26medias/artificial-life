// Keep a replayable record of the *host's* actions. The learner doesn't
// see a seed, a timestamp, a log, an attack timer or any drawing metadata.
"use strict";
const PondLab = (() => {
  const W =
    typeof module === "undefined" ? PondWorld : require("./pond-world.js");
  const policies = Object.freeze({
    Pip: 197011,
    A: 197017,
    B: 197029,
    C: 197037,
    D: 197049,
    E: 197061,
    F: 197071,
    G: 197079,
  });
  const policyName = (seed) =>
    Object.keys(policies).find((k) => policies[k] === seed);
  const tapeFormat = "artificial-life/pond-tape/1";
  const held = Object.freeze(["fruit", "hatch", "hunter", "light"]);
  function edit(action) {
    if (!action || typeof action.type !== "string")
      throw Error("Unknown intervention.");
    const { type, x, y, on } = action;
    if (
      held.includes(type) &&
      Number.isFinite(x) &&
      Number.isFinite(y) &&
      x >= -W.width &&
      y >= -W.height &&
      x <= W.width * 2 &&
      y <= W.height * 2
    ) {
      if (type === "light" && action.sting !== undefined) {
        if (typeof action.sting !== "boolean")
          throw Error("Choose food or a sting.");
        if (action.sting) return { type, x, y, sting: true };
      }
      return { type, x, y };
    }
    if (["recall", "weather"].includes(type) && typeof on === "boolean")
      return { type, on };
    if (type === "dark") return { type };
    throw Error("Unknown pond intervention.");
  }
  const get = (world, id) => world.bodies.find((b) => b.id === id);
  function matches(row, p) {
    return (
      p.material.reduce((s, x, i) => s + x * row.key[i], 0) > 0.999999 &&
      row.effect[1] > 0
    );
  }
  function forget(s) {
    const b = get(s, s.hunter.target);
    const i = b.memory.book.findIndex((e) => matches(e, s.hunter));
    if (i < 0) throw Error("This individual has no bite to forget.");
    b.memory.book.splice(i, 1);
  }
  function hit(s, item) {
    return (
      s.events.find(
        (e) => e.item === item && ["miss", "bite"].includes(e.type),
      ) ?? null
    );
  }
  // An observer, separate from the state that decides, moves and reproduces.
  // Keep one small row per life even after its last event has scrolled away.
  function atBirth(s, body) {
    return {
      id: body.id,
      genes: body.genes.slice(),
      contacts: body.memory.book.length,
      warning: body.memory.book.some((e) =>
        matches(e, { material: s.coats.hunter }),
      ),
    };
  }
  class Life {
    constructor(brain, seed = 87) {
      this.brain = brain;
      this.world = W.create(brain, { seed });
      this.actions = [];
      this.encounters = [];
      this.pending = null;
      this.history = new Map();
      this.birthChases = new Map();
      this.observe(1);
    }
    observe(start) {
      const s = this.world;
      if (s.seq === start) return;
      for (const e of s.events) {
        if (e.id < start || !e.body) continue;
        if (e.type === "hatch") {
          const b = get(s, e.body);
          const parent = e.parent ? atBirth(s, get(s, e.parent)) : null;
          this.history.set(b.id, {
            ...atBirth(s, b),
            born: e.tick,
            generation: b.generation,
            parent,
            meals: 0,
            bites: 0,
            firstMeal: null,
            firstBite: null,
            death: null,
          });
          // As with ordinary encounters, retain at most eight full snapshots.
          if (parent?.warning && s.recall && (s.weather || charging(s))) {
            this.birthChases.set(b.id, { before: W.clone(s), target: b.id });
            if (this.birthChases.size > 8)
              this.birthChases.delete(this.birthChases.keys().next().value);
          }
          continue;
        }
        const row = this.history.get(e.body);
        if (e.type === "eat" || e.type === "gift") {
          row.firstMeal ??= e.tick;
          row.meals++;
        } else if (e.type === "bite") {
          row.firstBite ??= e.tick;
          row.bites++;
        } else if (e.type === "death") {
          row.death = { tick: e.tick, cause: e.cause };
        }
      }
    }
    intervene(action) {
      const fields = edit(action),
        s = this.world;
      const start = s.seq;
      const result = W.apply(s, this.brain, fields);
      if (!result) return false;
      this.observe(start);
      const entry = { ...fields, tick: s.tick };
      this.actions.push(entry);
      if (this.pending) this.pending.actions.push(entry);
      return true;
    }
    approach(s) {
      const { target, id } = s.hunter;
      if (
        !s.recall ||
        get(s, target).feedback[1] > 0 ||
        !get(s, target).memory.book.some((e) => matches(e, s.hunter))
      )
        return;
      this.pending = {
        before: W.clone(s),
        id,
        target,
        actions: [],
        result: null,
      };
    }
    step() {
      const start = this.world.seq;
      const s = W.advance(this.world, this.brain, (w) => this.approach(w));
      this.observe(start);
      if (this.pending) {
        const seen = hit(s, this.pending.id);
        if (seen) {
          this.pending.result = seen;
          this.encounters.push(this.pending);
          if (this.encounters.length > 8) this.encounters.shift();
          this.pending = null;
        } else if (!s.hunter) this.pending = null;
      }
      return s;
    }
    forBody(id) {
      return this.encounters.findLast((e) => e.target === id) ?? null;
    }
    tape() {
      const { seed, policy, tick } = this.world;
      return {
        format: tapeFormat,
        seed,
        policy,
        tick,
        actions: this.actions.map((a) => ({ ...a })),
      };
    }
  }
  // Evaluate the exact approach twice. Keep light, previous frames, food
  // memory, injury, internal signals, genes and the player's actions intact.
  // The host never directs the swimmer. It only moves the approaching jaws.
  function* compareSteps(record, brain, snapshot, where = null) {
    const { before, id, target, actions } = record;
    const a = W.clone(before),
      b = W.clone(before);
    forget(b);
    const pair = [a, b].map((world) => {
      if (where) {
        const p = W.point(
          edit({ type: "hunter", x: where.x, y: where.y }),
          0.33,
        );
        Object.assign(world.hunter, p);
        world.hunter.phi = W.angle(p, get(world, target));
        const shown = world.events.find(
          (e) => e.type === "arrive" && e.item === id,
        );
        if (shown) Object.assign(shown, p);
      }
      return { world, frames: [snapshot(world, null)], result: null };
    });
    let n = 0;
    const end = Math.ceil(W.hz * 3.25);
    for (let i = 0; i < end; i++) {
      if (i)
        while (n < actions.length && actions[n].tick === a.tick) {
          for (const { world } of pair) W.apply(world, brain, actions[n]);
          n++;
        }
      for (const row of pair) {
        if (i === 0) W.resolve(row.world, brain);
        else W.advance(row.world, brain);
        row.frames.push(snapshot(row.world, row.frames.at(-1)));
        row.result ??= hit(row.world, id);
      }
      yield i;
    }
    if (
      !where &&
      (pair[0].result?.type !== record.result.type ||
        pair[0].result?.body !== record.result.body ||
        pair[0].result?.tick !== record.result.tick)
    )
      throw Error("The recording could not be reproduced.");
    return pair;
  }
  const simple = (s) => ({
    tick: s.tick,
    bodies: s.bodies.map((b) => ({
      id: b.id,
      x: b.x,
      y: b.y,
      health: b.health,
    })),
  });
  // Start immediately after birth. Hold the whole pond fixed up to that
  // moment, then let both copies run without any further host actions.
  function charging(s) {
    return s.hunter && s.hunter.state !== "leaving" ? s.hunter : null;
  }
  function* birthSteps({ before, target }, brain, snapshot = simple) {
    const baby = get(before, target);
    const parent = get(before, baby?.parent);
    const warning = parent?.memory.book.find((e) =>
      matches(e, { material: before.coats.hunter }),
    );
    if (
      !warning ||
      !before.recall ||
      baby.age !== 0 ||
      baby.memory.book.length ||
      (!before.weather && !charging(before))
    )
      throw Error(
        "Choose a newborn with a parental warning and an active or scheduled attack.",
      );
    const pair = [];
    for (const copy of [false, true]) {
      const world = W.clone(before);
      if (copy) get(world, target).memory.book.push(W.clone(warning));
      const frames = snapshot ? [snapshot(world, null)] : null;
      let biter = charging(world);
      let start = biter ? 0 : null;
      while (world.bodies.length && world.tick - before.tick < 33 * W.hz) {
        W.advance(world, brain);
        if (snapshot) frames.push(snapshot(world, frames.at(-1)));
        if (!biter && charging(world)) {
          biter = world.hunter;
          start = world.tick - before.tick;
        }
        if (biter?.state === "leaving") break;
        yield world.tick - before.tick;
      }
      if (world.bodies.length && biter?.state !== "leaving")
        throw Error("An attack did not resolve in 33 seconds.");
      // A miss may have no event if the target died before the biter left.
      pair.push({
        world,
        frames,
        start,
        result: biter ? hit(world, biter.id) : null,
      });
    }
    return pair;
  }
  function birthPair(record, brain, snapshot = simple) {
    const it = birthSteps(record, brain, snapshot);
    let next;
    do {
      next = it.next();
    } while (!next.done);
    return next.value;
  }
  function compare(record, brain, snapshot = simple, where = null) {
    const it = compareSteps(record, brain, snapshot, where);
    let r;
    do {
      r = it.next();
    } while (!r.done);
    return r.value;
  }
  function* restoreSteps(brain, tape) {
    if (
      tape?.format !== tapeFormat ||
      tape.policy !== brain.seed ||
      !Number.isSafeInteger(tape.tick) ||
      tape.tick < 0 ||
      tape.tick > 12 * 60 * 60 * 8 ||
      !Array.isArray(tape.actions) ||
      tape.actions.length > 100000
    )
      throw Error("Choose a pond recording made by this version.");
    const life = new Life(brain, tape.seed);
    let i = 0;
    for (let t = 0; t <= tape.tick; t++) {
      while (i < tape.actions.length && tape.actions[i]?.tick === t) {
        if (!life.intervene(tape.actions[i++]))
          throw Error("The pond could not repeat an action.");
      }
      if (t === tape.tick) break;
      life.step();
      yield t;
    }
    if (i !== tape.actions.length)
      throw Error("This pond has out-of-order events.");
    return life;
  }
  return {
    Life,
    get,
    matches,
    hit,
    forget,
    compareSteps,
    compare,
    birthSteps,
    birthPair,
    restoreSteps,
    tapeFormat,
    policies,
    policyName,
  };
})();
if (typeof module !== "undefined") module.exports = PondLab;
