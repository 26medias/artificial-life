const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const { gunzipSync } = require("node:zlib");
const test = require("node:test");
const book = require("../docs/route-book.js");
const raw = readFileSync(
  resolve(__dirname, "../docs/records/routes/207101.json.gz"),
);
const archive = JSON.parse(gunzipSync(raw));

test("the browser uses the first full published fit without edits", () => {
  assert.deepEqual(
    raw,
    readFileSync(resolve(__dirname, "../results/routes/207101.json.gz")),
  );
  assert.deepEqual(archive.settings.policies, book.policies);
  assert.equal(archive.settings.seed, 207101);
});
test("each reconstructed decision agrees with the observer and report", () => {
  const summary = JSON.parse(
    readFileSync(resolve(__dirname, "../results/routes/summary.json")),
  );
  for (const body of ["plane", "volume", "network"])
    for (const material of ["distinct", "repeated"]) {
      const batch = book.parse(archive, body, material);
      const totals = Object.fromEntries(
        book.policies.map((name) => [name, Array(batch.steps).fill(0)]),
      );
      let wrong = 0;
      for (let i = 0; i < batch.worlds; i++) {
        const life = book.individual(batch, i);
        const past = book.explore(life);
        wrong += past.errors;
        for (let k = 0; k < 2; k++) {
          let initial;
          for (const policy of book.policies) {
            const frames = book.branch(life, policy, k, past);
            initial ??= frames[0].nodes;
            assert.deepEqual(frames[0].nodes, initial);
            frames.forEach((f, step) => {
              totals[policy][step] += f.row.stores[k];
              assert.equal(f.scores[f.row.command], Math.max(...f.scores));
              if (f.path.length)
                assert.equal(
                  f.scores[f.row.command],
                  life.spec.discount ** (f.path.length - 1),
                );
            });
            assert.equal(
              book.arrival(life, policy, k),
              frames.findIndex((f) => f.row.stores[k]) + 1,
            );
          }
        }
      }
      const name = body + "." + material + ".";
      assert.equal(
        wrong / (batch.worlds * batch.explore),
        summary.fits[name + "wrong"][0][0],
      );
      for (const policy of book.policies)
        assert.deepEqual(
          totals[policy].map((x) => x / (2 * batch.worlds)),
          summary.fits[name + policy + ".success"][0],
        );
    }
});
test("the example has two distinct choices and a false recognition after the material change", () => {
  const visit = (kind) =>
    book.individual(book.parse(archive, "plane", kind), 8);
  const life = visit("distinct"),
    other = visit("repeated");
  assert.equal(book.arrival(life, "plan", 0), 3);
  assert.equal(book.arrival(life, "plan", 1), 2);
  assert.equal(book.arrival(other, "plan", 0), 0);
  assert.notEqual(
    book.branch(life, "plan", 0)[0].row.command,
    book.branch(life, "plan", 1)[0].row.command,
  );
  const f = book.branch(other, "plan", 0)[0];
  assert.notEqual(f.nodes[f.row.key].origin, f.site);
  for (const step of [0, 1, 10, 191]) {
    const v = book.during(life, step);
    assert.equal(v.row.arrival, life.past[step].arrival);
    assert.equal(
      v.nodes.reduce((total, n) => total + n.uses, 0),
      step + 1,
    );
  }
  const first = book.branch(life, "plan", 0)[0];
  const row = life.branches.plan[0][0];
  row.command = first.scores.indexOf(Math.min(...first.scores));
  assert.throws(() => book.branch(life, "plan", 0), /better prediction/);
  assert.throws(() => book.during(life, 192));
});
