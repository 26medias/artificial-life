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
  assert.equal(catalog.length, 16);
  for (const item of catalog) {
    const pair = R.validate(read(item.file));
    assert.equal(pair.name, item.title);
    const [a, b] = pair.panels;
    assert.deepEqual(
      a.frames[0][2].map((x) => x.slice(0, 5)),
      b.frames[0][2].map((x) => x.slice(0, 5)),
    );
    assert.equal(a.frames.length, 193);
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
