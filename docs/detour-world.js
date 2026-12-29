// Portable ground animal. Only the six readings and four private values
// reach motor(). Collision, arrival and the arena remain with the host.
"use strict";
const DetourWorld = (() => {
  const anatomy = Object.freeze({
    pace: 0.12,
    turn: 0.48,
    radius: 0.115,
    forward: 0.41,
    spread: 0.27,
    mouth: 0.265,
  });
  const modes = [
    "intact",
    "no_touch",
    "no_whiskers",
    "no_bump",
    "no_smell",
    "swap_whiskers",
    "swap_smell",
    "no_recurrence",
  ];
  function finite(x, n) {
    if (!Array.isArray(x) || x.length !== n || !x.every(Number.isFinite))
      throw TypeError("Invalid vector in a field or network");
    return x;
  }
  function validate(world) {
    finite(world.start, 3);
    for (const p of world.wood)
      if (finite(p, 4)[2] <= 0 || p[3] <= 0)
        throw RangeError("Barrier needs a positive width and height");
    for (const p of world.air)
      if (finite(p, 3)[2] < 0) throw RangeError("Negative emission");
    for (const p of world.meals) finite(p, 2);
    return world;
  }
  // Clip the attempted movement to the two coordinate slabs. The same test
  // works for a feeler and for the path of the center of a square body.
  function contact(x, y, dx, dy, blocks, margin = 0) {
    let nearest = Infinity;
    for (let j = 0; j < blocks.length; j++) {
      const b = blocks[j],
        a = b[0] - x,
        c = b[1] - y,
        h = b[2] + margin,
        g = b[3] + margin;
      let lo = 0,
        hi = 1;
      if (dx === 0) {
        if (Math.abs(a) > h) continue;
      } else {
        const u = (a - h) / dx,
          v = (a + h) / dx;
        lo = Math.max(lo, Math.min(u, v));
        hi = Math.min(hi, Math.max(u, v));
        if (lo > hi) continue;
      }
      if (dy === 0) {
        if (Math.abs(c) > g) continue;
      } else {
        const u = (c - g) / dy,
          v = (c + g) / dy;
        lo = Math.max(lo, Math.min(u, v));
        hi = Math.min(hi, Math.max(u, v));
      }
      if (lo <= hi && lo < nearest) nearest = lo;
    }
    return nearest;
  }
  function scent(x, y, sources) {
    let sum = 0;
    for (let i = 0; i < sources.length; i++) {
      const p = sources[i],
        dx = p[0] - x,
        dy = p[1] - y;
      sum += p[2] / (1 + (dx * dx + dy * dy));
    }
    return sum;
  }
  function tips(s, body = anatomy) {
    const vx = Math.cos(s.phi),
      vy = Math.sin(s.phi);
    const x = body.forward * vx,
      y = body.forward * vy,
      u = body.spread * vy,
      v = body.spread * vx;
    return [
      [x + u, y - v],
      [x - u, y + v],
    ];
  }
  function sense(world, s, mode = "intact", body = anatomy) {
    const { wood, air } = world,
      { x, y } = s;
    const base = scent(x, y, air);
    const ends = tips(s, body);
    const obs = [base, 0, 0, 0, 0, s.bump];
    for (let i = 0; i < 2; i++) {
      const dx = ends[i][0],
        dy = ends[i][1];
      const value = scent(x + dx, y + dy, air);
      obs[1 + i] = (4 * (value - base)) / (value + base + 1e-6);
      obs[3 + i] = +(contact(x, y, dx, dy, wood) <= 1);
    }
    if (mode === "no_touch" || mode === "no_whiskers") obs[3] = obs[4] = 0;
    if (mode === "no_touch" || mode === "no_bump") obs[5] = 0;
    if (mode === "no_smell") obs[0] = obs[1] = obs[2] = 0;
    if (mode === "swap_smell") [obs[1], obs[2]] = [obs[2], obs[1]];
    if (mode === "swap_whiskers") [obs[3], obs[4]] = [obs[4], obs[3]];
    return obs;
  }
  function compile(weights) {
    const w = finite(weights, 49).slice();
    // Each of the first four units has six receptor weights, four
    // recurrent weights and a bias. The last five numbers steer the legs.
    function motor(obs, last, recall = true) {
      const h = [0, 0, 0, 0];
      for (let i = 0; i < 4; i++) {
        let sum = 0;
        const k = i * 11;
        for (let j = 0; j < 6; j++) sum += w[k + j] * obs[j];
        if (recall) for (let j = 0; j < 4; j++) sum += w[k + 6 + j] * last[j];
        h[i] = Math.tanh(sum + w[k + 10]);
      }
      let drive = 0;
      for (let i = 0; i < 4; i++) drive += h[i] * w[44 + i];
      return { hidden: h, turn: Math.tanh(drive + w[48]) };
    }
    return { motor, weights: Object.freeze(w) };
  }
  function start(world, energy = 120) {
    if (!Number.isInteger(energy) || energy < 1)
      throw RangeError("Supply positive whole steps");
    validate(world);
    const [x, y, phi] = world.start;
    return {
      x,
      y,
      phi,
      bump: 0,
      hidden: [0, 0, 0, 0],
      fed: false,
      energy,
      t: 0,
    };
  }
  function move(world, s, decision, body = anatomy) {
    if (s.fed || !s.energy) throw RangeError("This trip has finished");
    const phi = s.phi + body.turn * Math.min(1, Math.max(-1, decision.turn));
    const dx = body.pace * Math.cos(phi),
      dy = body.pace * Math.sin(phi);
    const bump = +(contact(s.x, s.y, dx, dy, world.wood, body.radius) <= 1);
    const x = s.x + (bump ? 0 : dx),
      y = s.y + (bump ? 0 : dy);
    let fed = false;
    for (let i = 0; i < world.meals.length; i++) {
      const a = x - world.meals[i][0],
        b = y - world.meals[i][1];
      if (a * a + b * b <= body.mouth ** 2) {
        fed = true;
        break;
      }
    }
    return {
      x,
      y,
      phi,
      bump,
      fed,
      energy: s.energy - 1,
      t: s.t + 1,
      hidden: decision.hidden,
    };
  }
  function step(world, s, brain, mode = "intact", body = anatomy) {
    if (!modes.includes(mode)) throw RangeError("Unrecognized intervention");
    const readings = sense(world, s, mode, body);
    const decision = brain.motor(readings, s.hidden, mode !== "no_recurrence");
    return {
      before: s,
      readings,
      decision,
      after: move(world, s, decision, body),
    };
  }
  const d2 = (s, p) => (s.x - p[0]) ** 2 + (s.y - p[1]) ** 2;
  function run(
    world,
    brain,
    mode = "intact",
    { energy = 120, body = anatomy, record = true } = {},
  ) {
    const rows = record ? [] : null;
    let s = start(world, energy),
      side = 0,
      away = 0,
      blocked = 0;
    const wall = world.wood[0],
      fruit = world.meals[0];
    while (!s.fed && s.energy) {
      const result = step(world, s, brain, mode, body);
      const next = result.after;
      if (record) rows.push(result);
      if (fruit && d2(next, fruit) > d2(s, fruit) + 1e-10) away++;
      if (next.bump) blocked++;
      if (!side && wall && next.x >= wall[0]) side = next.y < wall[1] ? 1 : 2;
      s = next;
    }
    return {
      world,
      rows,
      mode,
      arrived: s.fed ? s.t : 0,
      side: s.fed ? side : 0,
      away,
      blocked,
      last: s,
    };
  }
  return {
    anatomy,
    modes,
    validate,
    contact,
    scent,
    tips,
    sense,
    compile,
    start,
    move,
    step,
    run,
  };
})();
if (typeof module !== "undefined") module.exports = DetourWorld;
