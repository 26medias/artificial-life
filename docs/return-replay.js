// Independent movement and swept-circle scorer for the recorded plane test.
// Each command is private to its recorded controller. The measurements below
// use observer geometry and never select a command.
"use strict";
const ReturnReplay = (() => {
  const routes = ["forward", "reverse", "side"];
  const add = (a, b) => [a[0] + b[0], a[1] + b[1]];
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1];

  function entry(start, v, point, radius) {
    const delta = sub(point, start);
    const c = dot(delta, delta) - radius * radius;
    if (c <= 0) return 0;
    const b = dot(v, delta);
    if (b <= 0) return Infinity;
    const h = b * b - c * dot(v, v);
    if (h < 0) return Infinity;
    const u = c / (b + Math.sqrt(h));
    return u <= 1 ? u : Infinity;
  }

  function bytes(text, length) {
    const data = Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
    if (data.length !== length) throw Error("Incomplete recording.");
    return data;
  }
  function action(data, i) {
    return (data[i >> 2] >> (2 * (i & 3))) & 3;
  }

  function open(index, raw) {
    const { count: n, scale, moves, systems, radius } = index;
    const row = index.fits.find((x) => x.seed === raw.seed);
    if (
      index.format !== "artificial-life/returns/1" ||
      !row ||
      row.source !== raw.source ||
      moves !== 6 ||
      n !== 512 ||
      scale !== 65536 ||
      radius !== 0.5
    )
      throw Error("Recording does not match the study.");
    const board = new DataView(bytes(raw.geometry, n * 24 * 4).buffer);
    const read = (i) => board.getInt32(4 * i, true) / scale;
    const tables = {};
    for (const name of routes) {
      const f = raw.paths[name];
      tables[name] = {
        guide: bytes(f.incoming, n),
        policies: Object.fromEntries(
          systems.map((k) => [k, bytes(f.policies[k], n * moves)]),
        ),
      };
    }
    const worlds = Array.from({ length: n }, (_, i) => {
      const pair = (k) => [read(i * 24 + 2 * k), read(i * 24 + 2 * k + 1)];
      const motors = [0, 1, 2, 3].map(pair),
        sites = [4, 5].map(pair);
      const wind = Array.from({ length: moves }, (_, j) => pair(6 + j));
      const paths = {};
      for (const name of routes) {
        const from = [[0, 0]];
        for (let j = 3; j >= 0; j--) {
          const k = action(tables[name].guide, 4 * i + j);
          from.unshift(sub(from[0], motors[k]));
        }
        if (from[0][0] !== sites[1][0] || from[0][1] !== sites[1][1])
          throw Error("Guide no longer connects the site and release.");
        paths[name] = from;
      }
      return { motors, sites, wind, paths };
    });

    function trace(i, route, system, first, need) {
      if (
        !Number.isInteger(i) ||
        i < 0 ||
        i >= n ||
        !routes.includes(route) ||
        !systems.includes(system) ||
        ![0, 1].includes(first) ||
        ![0, 1].includes(need)
      )
        throw Error("Choose a recorded situation, policy and pair.");
      const { motors, sites, wind, paths } = worlds[i];
      const orders = tables[route].policies[system];
      const base = ((2 * first + need) * n + i) * moves;
      const points = [[0, 0]];
      let site = 2,
        hit = null;
      for (let j = 0; j < moves; j++) {
        const v = add(motors[action(orders, base + j)], wind[j]);
        const p = points[j];
        if (site === 2) {
          const a = entry(p, v, sites[0], radius),
            b = entry(p, v, sites[1], radius);
          if (Number.isFinite(Math.min(a, b))) {
            site = a === b ? 3 : Number(b < a);
            hit = j + Math.min(a, b);
          }
        }
        points.push(add(p, v));
      }
      return {
        points,
        site,
        hit,
        sites,
        approach: paths[route],
        target: first ^ need,
      };
    }

    function measure(route, system) {
      const hits = [0, 0, 0, 0],
        total = n * 4;
      let correct = 0,
        wrong = 0,
        both = 0,
        opposite = 0;
      for (let i = 0; i < n; i++)
        for (let first = 0; first < 2; first++) {
          let successes = 0,
            failures = 0;
          for (let need = 0; need < 2; need++) {
            const { site, target } = trace(i, route, system, first, need);
            hits[site]++;
            successes += Number(site === target);
            failures += Number(site === 1 - target);
          }
          both += Number(successes === 2);
          opposite += Number(failures === 2);
          correct += successes;
          wrong += failures;
        }
      const values = {
        score: (correct - wrong) / total,
        correct: correct / total,
        wrong: wrong / total,
        miss: hits[2] / total,
        tie: hits[3] / total,
        both: (2 * both) / total,
        opposite: (2 * opposite) / total,
        first_site: hits[0] / total,
        second_site: hits[1] / total,
      };
      for (const [k, value] of Object.entries(values))
        if (value !== row.scores[route][system][index.metrics.indexOf(k)])
          throw Error("The reconstructed paths disagree with the study.");
      return values;
    }

    function project(i) {
      // Rotate the later site to the right. Reflect the vertical axis only
      // for display, so the crosswise guided route always ends moving up.
      const world = worlds[i],
        basis = world.sites[1];
      const x = basis.map((z) => z / Math.hypot(...basis));
      const y = [-x[1], x[0]];
      const sign = dot(y, world.paths.side[3]) < 0 ? -1 : 1;
      return (p) => [dot(p, x), sign * dot(p, y)];
    }
    return { trace, measure, project, seed: row.seed };
  }
  return { open, entry };
})();
if (typeof module !== "undefined") module.exports = ReturnReplay;
