// Compare every recorded movement and parent with the study archive.
// Recompute live choices from the portable neural network in the fresh worlds.
"use strict";
const assert = require("node:assert/strict");
const read = (p) =>
  JSON.parse(
    require("node:zlib").gunzipSync(require("node:fs").readFileSync(p)),
  );
const A = require("../docs/angles-world.js");
const d = require("../docs/ancestry/shores.json");
const brain = require("../docs/feeding-brain.js").compile(
  require("../docs/feeding-brain.json"),
);
const path = "results/angles/";
const S = require("../docs/bloom-world.js");
const trials = read(path + "generations/187102.json.gz").populations;
trials.neutral = read(path + "neutral.json.gz");
const raw = (s) => Buffer.from(s, "base64");
const fail = (what, k, t, i) => {
  throw Error([what, k, t, i].join(" "));
};
let decisions = 0,
  links = 0,
  lives = 0,
  steps = 0;
for (const k of A.kinds) {
  for (let j = 0; j < 4; j++) {
    const source = trials[k].fresh[j],
      acts = raw(source.commands);
    for (let i = 0; i < d.worlds.length; i++) {
      const { rows } = A.live(d, brain, k, j, i);
      assert.equal(rows.length, raw(source.steps)[i]);
      assert.equal(+rows.at(-1).alive, raw(source.survivors)[i]);
      for (const [t, r] of rows.entries()) {
        assert.equal(r.action, acts[t * 2048 + i], [k, j, i, t].join(" "));
        decisions++;
      }
    }
  }
}
console.log(
  "Trained brain matched",
  decisions,
  "live decisions across",
  d.worlds.length * 4 * A.kinds.length,
  "lives",
);
const physical = {};
for (let n = 1; n <= 16; n++) {
  const pop = A.population(require("../docs/ancestry/" + n + ".json"));
  const start = (n - 1) * 64;
  for (const [kind, set] of Object.entries(trials)) {
    const families = pop.trees[kind];
    assert.deepEqual(
      Array.from(families[24].angles),
      Array.from(raw(set.final).subarray(start, start + 64)),
    );
    for (const [t, g] of set.generations.entries()) {
      const a = raw(g.angle),
        parents = raw(g.parent);
      const { angles, children } = families[t];
      const act = g.lives && raw(g.lives.commands),
        length = g.lives && raw(g.lives.steps),
        alive = g.lives && raw(g.lives.survivors);
      const key = kind + "-" + t;
      const totals = (physical[key] ??= {
        eligible: 0,
        returns: 0,
        deaths: [0, 0, 0],
      });
      for (let i = 0; i < 64; i++) {
        const j = start + i;
        if (
          angles[i] !== a[j] ||
          !children[parents[j]].includes(i) ||
          families[t].parents[i] !== parents[j]
        )
          fail("parent or shape", kind, t, j);
        links++;
        if (!act) continue;
        const { rows } = A.replay(pop, kind, t, i);
        if (rows.length !== length[j] || +rows.at(-1).alive !== alive[j])
          fail("lifetime", kind, t, j);
        if (!rows.at(-1).alive) {
          const [energy, health] = rows.at(-1).after;
          totals.deaths[energy === 0 ? (health === 0 ? 2 : 0) : 1]++;
        }
        const cells = [];
        for (let s = 0; s < rows.length; s++) {
          if (rows[s].action !== act[j + 1024 * s]) fail("action", kind, t, j);
          if (rows[s].received) cells.push(S.address(rows[s].contact));
        }
        for (let j = 2; j < cells.length; j++) {
          totals.eligible++;
          if (cells[j] === cells[j - 2]) totals.returns++;
        }
        if (n === 16 && i === 63)
          for (const field of ["eligible", "returns", "deaths"])
            assert.deepEqual(totals[field], g.lives[field]);
        steps += rows.length;
        lives++;
      }
    }
  }
}
console.log(
  "Reconstructed",
  links,
  "parent links and",
  steps,
  "steps in",
  lives,
  "lives. Deaths and return counts match.",
);
