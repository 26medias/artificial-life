const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const test = require("node:test");
const R = require("../docs/recording.js");
function read(name) {
  return JSON.parse(
    readFileSync(resolve(__dirname, "../docs/records", name), "utf8"),
  );
}

test("paired spatial records have synchronized times and matching initial bodies", () => {
  const catalog = read("catalog.json");
  assert.equal(catalog.filter((r) => !r.group).length, 16);
  assert.ok(catalog.some((r) => r.group === "Individual learning"));
  assert.equal(new Set(catalog.map((x) => x.file)).size, catalog.length);
  for (const item of catalog) {
    const pair = R.validate(read(item.file));
    assert.equal(pair.name, item.title);
    const [a, b] = pair.panels;
    assert.deepEqual(
      a.frames[0][2].map((x) => x.slice(0, 5)),
      b.frames[0][2].map((x) => x.slice(0, 5)),
    );
    if (
      ["encounter-", "priors-", "motion-"].some((prefix) =>
        item.file.startsWith(prefix),
      )
    ) {
      assert.equal(a.frames.length, 28);
      assert.equal(a.frames[6][1][0], 1);
      assert.equal(b.frames[6][1][0], -1);
      assert.equal(a.frames[14][3].length, 1);
      assert.deepEqual(a.frames[14][3], b.frames[14][3]);
      assert.deepEqual(
        a.frames[14][2][0].slice(0, 5),
        b.frames[14][2][0].slice(0, 5),
      );
    } else if (item.file.startsWith("pursuit-")) {
      assert.equal(a.frames.length, 96);
      assert.equal(pair.focusBody, 0);
      assert.equal(pair.startTick, 19);
      assert.deepEqual(a.frames.slice(0, 7), b.frames.slice(0, 7));
      for (const panel of pair.panels) {
        assert.equal(panel.frames[6][1][0], 3.5);
        assert.equal(panel.frames[7][1][0], 2.5);
        assert.equal(panel.frames[7][1][3], 12);
        assert.equal(panel.frames[19][1][3], 0);
        assert.equal(panel.frames[7][2][1][6], 4.5);
      }
      const offset = 5 + pair.properties.indexOf("Feedback");
      assert.equal(a.frames[7][2][0][offset], -1);
      assert.equal(b.frames[7][2][0][offset], 1);
    } else if (item.file.startsWith("community-")) {
      assert.equal(a.frames.length, 401);
      for (const panel of pair.panels) {
        const families = R.families(panel.frames, pair.parentProperty);
        assert.ok(families.size > 9);
        assert.equal(families.get(0).parent, -1);
        const newborn = families.get(9);
        assert.ok(families.get(newborn.parent).children.includes(9));
        for (const member of families.values()) {
          const initial = panel.frames[member.first][2].find(
            (b) => b[0] === member.id,
          );
          assert.equal(initial[5 + pair.properties.indexOf("Used")], 0);
          if (member.parent >= 0)
            assert.ok(families.get(member.parent).first < member.first);
        }
      }
    } else assert.equal(a.frames.length, 193);
    if (item.file.startsWith("transparent")) {
      assert.deepEqual(a.frames, b.frames);
    }
  }
});
test("a malformed or desynchronized pair cannot replace the current record", () => {
  const data = read("free-3001.json");
  data.panels[1].frames[5][0] = 50;
  assert.throws(() => R.validate(data));
  data.panels[1].frames[5][0] = 5;
  data.panels[0].frames[0][2][0][3] = -1;
  assert.throws(() => R.validate(data));
  assert.throws(() => R.validate(null));
});
test("picking and trails use the periodic shortest distance", () => {
  const frame = [
    0,
    [],
    [
      [1, 0.5, 0.1],
      [7, 3.98, 0.1],
    ],
  ];
  assert.equal(R.closest(frame, [0.02, 0.1], [4, 4], true), 7);
  assert.equal(R.closest(frame, [0.02, 0.1], [4, 4], false), 1);
  assert.deepEqual(R.viewport(420, 400, [4, 4]), {
    scale: 100,
    w: 400,
    h: 400,
    left: 10,
    top: 0,
  });
});

test("recording metadata cannot address a missing frame or property", () => {
  const r = read("encounter-contact-503.json");
  assert.throws(() => R.validate({ ...r, landmarks: [[999, "bad"]] }));
  assert.throws(() => R.validate({ ...r, restProperty: r.properties.length }));
  assert.throws(() => R.validate({ ...r, guide: [{}] }));
  assert.throws(() => R.validate({ ...r, startTick: -2 }));
  assert.throws(() => R.validate({ ...r, focusBody: 76 }));
  R.validate({ ...r, startTick: 0, focusBody: 0 });
});

test("family identities cannot switch parents or form cycles", () => {
  const a = [
    0,
    [],
    [
      [0, 0, 0, 0, 0, 1],
      [1, 0, 0, 0, 0, 0],
    ],
    [],
  ];
  const b = [1, [], [[1, 0, 0, 0, 0, -1]], []];
  assert.throws(() => R.families([a], 0));
  a[2][0][5] = -1;
  assert.throws(() => R.families([a, b], 0));
  const index = R.families([a], 0);
  assert.deepEqual(index.get(0).children, [1]);
});
