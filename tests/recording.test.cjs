const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const test = require("node:test");
const R = require("../docs/recording.js");
const Guide = require("../docs/recording-guide.js");
function read(name) {
  return JSON.parse(
    readFileSync(resolve(__dirname, "../docs/records", name), "utf8"),
  );
}

test("every bundled comparison has a question, a playable start and captions for both lives", () => {
  const index = readFileSync(resolve(__dirname, "../docs/index.html"), "utf8");
  for (const { file } of read("catalog.json")) {
    const story = Guide.get(file);
    assert.ok(story, file);
    assert.ok(story.title.endsWith("?") && story.watch.length > 50, file);
    assert.ok(index.includes('id="study-' + story.study + '"'), file);
    for (const { frames } of read(file).panels) {
      assert.ok(
        frames.some((row) => row[0] === story.start),
        file,
      );
      for (const frame of frames) {
        const lines = Guide.read(story, frame);
        assert.equal(lines.length, 2);
        for (const line of lines) {
          assert.ok(line.length > 0);
          assert.doesNotMatch(line, /NaN|undefined|Infinity/, file);
        }
      }
    }
  }
  assert.equal(Guide.get("local"), null);
});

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
    } else if (item.file.startsWith("surface-")) {
      const peers = item.file === "surface-peers.json";
      assert.equal(a.frames.length, peers ? 193 : 161);
      assert.equal(a.frames[0][2].length, peers ? 14 : 1);
      assert.deepEqual(a.layers[0], b.layers[0]);
      assert.deepEqual(a.frames[0][3], b.frames[0][3]);
      assert.equal(pair.rings.length, 6);
    } else if (item.file === "overlays.json") {
      assert.equal(pair.focusBody, 6);
      assert.equal(pair.startTick, 100);
      assert.equal(a.frames.length, 145);
      assert.deepEqual(
        a.frames[100][2].filter((x) => x.at(-1)).map((x) => x[0]),
        [5, 6, 7],
      );
      assert.equal(b.frames[100][1][2], 0);
      // Only group membership can differ for body 6.
      const focus = (row) => row[2].find((x) => x[0] === 6).slice(0, -2);
      assert.deepEqual(a.frames.map(focus), b.frames.map(focus));
    } else if (item.file.startsWith("arbitration-")) {
      assert.equal(a.frames.length, 96);
      assert.equal(pair.rings.length, 15);
      for (const panel of pair.panels) {
        for (const [tick, rings] of panel.rings.entries()) {
          if (tick >= 48)
            assert.ok(
              rings
                .slice(9)
                .flat(2)
                .every((x) => x === 0),
            );
        }
        for (const [, [w, p], [body]] of panel.frames) {
          const [full, plain] = body.slice(8, 10);
          assert.ok(Math.abs(p - (w * full + (1 - w) * plain)) < 0.00002);
        }
      }
    } else if (item.file.startsWith("nocturnal-")) {
      assert.equal(pair.startTick, 48);
      assert.equal(a.frames.length, 61);
      assert.deepEqual(a.frames.slice(0, 48), b.frames.slice(0, 48));
      assert.deepEqual(a.rings.slice(0, 50), b.rings.slice(0, 50));
      assert.deepEqual(a.layers.slice(0, 50), b.layers.slice(0, 50));
      assert.equal(pair.rings.length, 15);
      for (const panel of pair.panels) {
        assert.equal(panel.frames[44][2][0][8], -1);
        for (const [tick, rings] of panel.rings.entries()) {
          const closed = tick < 48 ? rings.slice(0, 9) : rings.slice(9);
          assert.equal(panel.frames[tick][2][0][7], Number(tick >= 48));
          assert.ok(closed.flat(2).every((x) => x === 0));
        }
        assert.ok(
          panel.rings[48]
            .slice(0, 9)
            .flat(2)
            .some((x) => x > 0),
        );
      }
      assert.ok(a.frames[48][1][0] < -0.8);
      assert.ok(Math.abs(b.frames[48][1][0]) < 0.01);
      assert.equal(a.frames[48][2][0][6], b.frames[48][2][0][6]);
      assert.notEqual(a.frames[49][2][0][6], b.frames[49][2][0][6]);
      assert.equal(a.frames[54][2][0][8], 0);
      assert.equal(
        b.frames[54][2][0][8],
        item.file === "nocturnal-dusk.json" ? -1 : 1,
      );
    } else if (item.file.startsWith("passing-")) {
      assert.equal(a.frames.length, 31);
      assert.equal(pair.startTick, 17);
      assert.deepEqual(a.frames.slice(0, 14), b.frames.slice(0, 14));
      assert.deepEqual(a.rings.slice(0, 14), b.rings.slice(0, 14));
      assert.notDeepEqual(a.rings[14].slice(3, 9), b.rings[14].slice(3, 9));
      assert.deepEqual(a.rings[17].slice(3, 9), b.rings[17].slice(3, 9));
      assert.deepEqual(
        a.frames[17][3][0].slice(0, 3),
        b.frames[17][3][0].slice(0, 3),
      );
      assert.notEqual(a.frames[17][3][0][3], b.frames[17][3][0][3]);
      const injuries = pair.panels.map((panel) =>
        panel.frames.filter((f) => f[2][0].at(-1) === -1).map((f) => f[0]),
      );
      assert.deepEqual(
        injuries,
        item.file === "passing-161037.json" ? [[6, 23], [6]] : [[6], [6, 23]],
      );
    } else if (item.file === "risk.json") {
      assert.equal(pair.startTick, 11);
      assert.deepEqual(a.frames.slice(0, 8), b.frames.slice(0, 8));
      for (let t = 8; t <= 11; t++) {
        assert.deepEqual(a.frames[t][3], b.frames[t][3]);
        assert.deepEqual(a.rings[t].slice(3), b.rings[t].slice(3));
        assert.deepEqual(a.rings[t][0], b.rings[t][0]);
        const x = a.frames[t][2][0],
          y = b.frames[t][2][0];
        assert.deepEqual(x.slice(0, 6), y.slice(0, 6));
        assert.equal(x[6] === y[6], t < 11);
      }
      assert.ok(a.rings[11][0][0][37] > 0.89);
      assert.deepEqual(a.frames[14][1], [2, 28, 14, 18]);
      assert.deepEqual(b.frames[14][1], [18, 12, 0, 0]);
      assert.deepEqual(a.frames[15][2][0].slice(-2), [14, 12]);
      assert.deepEqual(b.frames[15][2][0].slice(-2), [16, 14]);
    } else if (item.file === "recall.json") {
      assert.equal(pair.startTick, 17);
      assert.deepEqual(a.frames.slice(0, 14), b.frames.slice(0, 14));
      assert.deepEqual(a.rings.slice(0, 14), b.rings.slice(0, 14));
      for (let t = 14; t <= 17; ++t) {
        assert.deepEqual(a.frames[t][3], b.frames[t][3]);
        assert.deepEqual(a.rings[t].slice(3), b.rings[t].slice(3));
      }
      assert.ok(a.frames[17][1][1] < 0 && b.frames[17][1][1] > 0);
      assert.deepEqual(
        pair.panels.map((p) =>
          p.frames.filter((f) => f[2][0].at(-1) === -1).map((f) => f[0]),
        ),
        [[6], [6, 21]],
      );
    } else if (item.file.startsWith("escape-")) {
      const preview = item.file === "escape-preview.json";
      assert.equal(a.frames.length, 31);
      assert.equal(pair.startTick, 17);
      assert.equal(pair.rings[0].tips, 64);
      const shared = preview ? 14 : 6;
      assert.deepEqual(a.frames.slice(0, shared), b.frames.slice(0, shared));
      assert.deepEqual(a.rings.slice(0, shared), b.rings.slice(0, shared));
      assert.equal(a.frames[6][2][0].at(-1), preview ? -1 : 1);
      assert.equal(b.frames[6][2][0].at(-1), -1);
      assert.deepEqual(a.frames[17][3], b.frames[17][3]);
      assert.deepEqual(a.rings[17].slice(3), b.rings[17].slice(3));
      for (const panel of pair.panels) {
        assert.ok(panel.frames.slice(0, 17).every((f) => f[2][0][6] === 0));
      }
      if (preview) {
        assert.equal(a.frames[14][3].length, 1);
        assert.equal(b.frames[14][3].length, 0);
        assert.equal(a.frames[17][1][1], b.frames[17][1][1]);
        assert.ok(a.frames[17][1][0] > b.frames[17][1][0]);
        assert.ok(a.frames[17][1][2] > b.frames[17][1][2]);
      } else {
        assert.equal(a.frames[17][1][0], b.frames[17][1][0]);
        assert.ok(a.frames[17][1][1] > 0 && b.frames[17][1][1] < 0);
      }
      const effects = (panel) =>
        panel.frames
          .slice(17)
          .map((f) => f[2][0].at(-1))
          .filter(Boolean);
      assert.deepEqual(effects(a), preview ? [] : [1]);
      assert.deepEqual(effects(b), preview ? [-1] : []);
    } else if (item.file.startsWith("anticipation-")) {
      assert.equal(a.frames.length, 58);
      assert.equal(pair.optics.relative, false);
      const swap = item.file === "anticipation-swap.json";
      const shared = swap ? 44 : 18;
      assert.deepEqual(a.frames.slice(0, shared), b.frames.slice(0, shared));
      assert.deepEqual(a.rings.slice(0, shared), b.rings.slice(0, shared));
      assert.deepEqual(a.frames[44][3], b.frames[44][3]);
      assert.deepEqual(a.rings[44].slice(1, 4), b.rings[44].slice(1, 4));
      assert.equal(a.frames[44][1][2], 6);
      assert.equal(b.frames[44][1][2], 6);
      assert.ok(a.frames[44][1][1] > 0.9);
      assert.ok(b.frames[44][1][1] < -0.5);
      for (const panel of pair.panels) {
        const body = [...panel.frames[44][2][0]];
        const measured = R.rays(pair.optics, body, panel.rings[44], 0);
        body[4] = Math.PI / 2;
        assert.deepEqual(
          R.rays(pair.optics, body, panel.rings[44], 0),
          measured,
        );
        assert.ok(
          measured[24].hit &&
            Math.abs(measured[24].dx) < 1e-8 &&
            measured[24].dy < 0,
        );
      }
    } else if (item.file.startsWith("resemblance-")) {
      assert.equal(a.frames.length, 42);
      assert.equal(pair.startTick, 32);
      assert.deepEqual(a.frames.slice(0, 28), b.frames.slice(0, 28));
      assert.deepEqual(a.rings.slice(0, 28), b.rings.slice(0, 28));
      assert.equal(pair.rings.length, 9);
      assert.equal(pair.rings[0].tips, 32);
      assert.deepEqual(a.frames[28][3], b.frames[28][3]);
      if (item.file === "resemblance-frequent.json") {
        assert.ok(a.frames[28][1][3] > 0);
        assert.ok(b.frames[28][1][3] < 0);
        assert.equal(a.frames.at(-1)[1][1], 1);
        assert.equal(b.frames.at(-1)[1][1], 0);
      } else {
        assert.deepEqual(a.frames, b.frames);
        assert.deepEqual(a.rings, b.rings);
      }
    } else if (item.file === "succession-mixed.json") {
      assert.equal(a.frames.length, 577);
      assert.deepEqual(pair.populations, ["Sighted", "Ground only"]);
      for (const panel of pair.panels) {
        const family = R.families(panel.frames, pair.parentProperty);
        for (const [i, [tick, row, bodies]] of panel.frames.entries()) {
          assert.equal(tick, i * 4);
          assert.equal(bodies.length, row[0] + row[1]);
          assert.equal(bodies.filter((x) => x[0] % 2).length, row[1]);
          assert.equal(new Set(bodies.map((x) => x[8])).size, row[2]);
          for (const body of bodies) {
            const id = body[0],
              parent = family.get(id).parent;
            if (body[7] > 0) {
              assert.ok(family.has(parent));
              assert.equal(parent % 2, id % 2);
            } else {
              assert.equal(parent, -1);
              assert.equal(Math.floor(id / 2), body[8]);
            }
          }
        }
      }
    } else if (item.file === "grazing-transfer.json") {
      assert.equal(a.frames.length, 193);
      assert.ok(pair.field.relative && !pair.field.center);
      assert.equal(pair.field.tips, 24);
      assert.ok(
        pair.rings.every((r) => r.relative && !r.center && r.tips === 24),
      );
      assert.ok(a.rings[0][0].flat().every((x) => x === 0));
      for (const panel of pair.panels) {
        for (const [tick, row] of panel.frames.entries()) {
          const [access, vote] = panel.rings[tick];
          for (const [slot, body] of row[2].entries()) {
            if (panel === b) assert.ok(access[slot].every((v) => v === 1));
            assert.equal(panel.layers[tick][1][slot].length, 24);
            const turn = Math.tanh(vote[slot].reduce((x, y) => x + y, 0));
            assert.ok(Math.abs(turn - body[7]) < 0.00013);
          }
        }
      }
    } else if (item.file.startsWith("optics-")) {
      assert.deepEqual(pair.populations, ["Traveler", "Pursuer"]);
      assert.equal(a.frames.length, 129);
      assert.equal(pair.focusBody, 1);
      assert.equal(R.identity(pair.populations, 1), "Pursuer #0");
      assert.equal(R.identity(pair.populations, 26), "Traveler #13");
      assert.deepEqual(
        a.rings[0].map((r) => r.at(-1)),
        b.rings[0].map((r) => r.at(-1)),
      );
      for (const panel of pair.panels) {
        for (const [tick, row] of panel.frames.entries()) {
          const [vote, , present] = panel.rings[tick];
          assert.equal(row[2].length, row[1][0] + 1);
          assert.equal(row[2].at(-1)[0], 1);
          for (const [slot, body] of row[2].entries()) {
            assert.equal(
              body[6],
              present[slot].reduce((x, y) => x + y, 0),
            );
            const motor = Math.tanh(vote[slot].reduce((x, y) => x + y, 0));
            assert.ok(Math.abs(motor - body[5]) < 0.00013);
          }
        }
      }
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
    } else if (item.file.startsWith("motor-")) {
      assert.equal(a.frames.length, 640);
      if (item.file === "motor-regulated.json") {
        assert.equal(pair.startTick, 332);
        assert.equal(pair.metrics[0], "Kept (%)");
        assert.deepEqual(a.frames[320][1], b.frames[320][1]);
        assert.ok(a.frames[332][1][0] > 99);
        assert.ok(b.frames[332][1][0] < 85);
        assert.deepEqual(pair.properties.slice(-2), ["Pool 1", "Pool 2"]);
      } else {
        assert.equal(pair.startTick, 352);
      }
      assert.equal(pair.focusBody, 0);
      assert.deepEqual(pair.field.cells, [24, 24]);
      assert.equal(pair.field.tips, 8);
      assert.equal(pair.field.span, 0.16);
      if (item.file !== "motor-retention.json") {
        assert.deepEqual(a.frames.slice(0, 320), b.frames.slice(0, 320));
        assert.deepEqual(a.layers.slice(0, 321), b.layers.slice(0, 321));
        const mount = 5 + pair.properties.indexOf("Mount (°)");
        assert.equal(
          Math.abs(a.frames[320][2][0][mount] - b.frames[320][2][0][mount]),
          180,
        );
      }
    } else if (item.file.startsWith("exchange-")) {
      assert.equal(a.frames.length, 1025);
      assert.deepEqual(a.frames[0], b.frames[0]);
      assert.equal(pair.rings.length, 6);
      assert.equal(pair.focusBody, 0);
      assert.equal(pair.startTick, 1);
      assert.deepEqual(a.rings.slice(0, 2), b.rings.slice(0, 2));
      assert.deepEqual(a.layers.slice(0, 2), b.layers.slice(0, 2));
      const aa = a.frames[1][1],
        bb = b.frames[1][1];
      assert.notEqual(aa[0], bb[0]);
      const loss = item.file === "exchange-loss.json";
      assert.ok(Math.abs(aa[2] - bb[2] - (loss ? -55 : 49.5)) < 0.13);
      assert.equal(aa[3] === bb[3], item.file === "exchange-sensing.json");
      for (const panel of pair.panels) {
        for (const [scent, hits, near, dx, dy, touch] of panel.rings) {
          assert.equal(scent[0].length, 9);
          for (const [j, row] of hits.entries())
            for (const [k, hit] of row.entries()) {
              assert.ok(hit === 0 || hit === 1);
              assert.ok(touch[j][k] <= hit);
              if (!hit)
                assert.ok(near[j][k] === 0 && dx[j][k] === 0 && dy[j][k] === 0);
            }
        }
      }
    } else if (item.file === "roaming.json") {
      assert.equal(a.frames.length, 15);
      assert.deepEqual(a.frames.slice(0, 4), b.frames.slice(0, 4));
      assert.deepEqual(a.layers.slice(0, 5), b.layers.slice(0, 5));
      assert.deepEqual(a.frames[4][1], [7, 8, 1.25, 0]);
      assert.deepEqual(b.frames[4][1], [7, 8, 5, 0]);
      for (let t = 0; t < 14; ++t) {
        assert.deepEqual(a.rings[t].slice(2), b.rings[t].slice(2));
        assert.deepEqual(b.rings[t][1][0], [0, 0, 0, 0]);
        for (const panel of [a, b]) {
          const row = panel.frames[t][2][0];
          const sum = panel.rings[t][0][0].reduce((x, y) => x + y, row[6]);
          assert.ok(Math.abs(sum - 1) < 0.00003);
        }
        if (t < 4) continue;
        assert.equal(a.frames[t][2][0][5], 4);
        assert.equal(a.frames[t][1][0], 7 - 0.75 * (t - 4));
        assert.equal(a.frames[t][1][2], 1.25);
      }
      assert.deepEqual(a.frames[13][2][0].slice(-2), [0, 12]);
      assert.equal(a.frames[14][2].length, 0);
      assert.equal(b.frames[14][2].length, 1);
    } else if (item.file === "mixed-travel.json") {
      assert.equal(a.frames.length, 257);
      assert.equal(a.frames[0][2].length, 15);
      assert.deepEqual(a.layers[0], b.layers[0]);
      assert.deepEqual(pair.populations, ["Ordinary", "Adapted", "Hunter"]);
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

test("all recorded receptor samples agree with the separately quantized field", () => {
  for (const name of read("catalog.json").filter((x) =>
    ["motor-", "exchange-", "grazing-"].some((prefix) =>
      x.file.startsWith(prefix),
    ),
  )) {
    const pair = read(name.file);
    const {
      cells: [nx, ny],
      range: [low, high],
      span,
      tips,
    } = pair.field;
    for (const panel of pair.panels) {
      for (const [tick, [layer, samples]] of panel.layers.entries()) {
        const bytes = R.pixels(pair.field, layer);
        const value = (x, y) =>
          low +
          ((high - low) *
            bytes.charCodeAt(((y + ny) % ny) * nx + ((x + nx) % nx))) /
            255;
        for (const [n, [id, px, py, , heading]] of panel.frames[
          tick
        ][2].entries()) {
          for (const [k, sample] of samples[n].entries()) {
            const site = k - Number(pair.field.center ?? true);
            const a =
              (site * 2 * Math.PI) / tips + (pair.field.relative ? heading : 0);
            const r = site < 0 ? 0 : span;
            const x = ((px + r * Math.cos(a)) * nx) / pair.extent[0] - 0.5;
            const y = ((py + r * Math.sin(a)) * ny) / pair.extent[1] - 0.5;
            const i = Math.floor(x),
              j = Math.floor(y),
              dx = x - i,
              dy = y - j;
            const estimate =
              (1 - dy) * ((1 - dx) * value(i, j) + dx * value(i + 1, j)) +
              dy * ((1 - dx) * value(i, j + 1) + dx * value(i + 1, j + 1));
            assert.ok(
              Math.abs(estimate - sample) <
                (pair.field.relative ? (high - low) / 510 + 0.00008 : 0.00026),
              "Field differs for body " + id + " at tick " + tick,
            );
          }
        }
      }
    }
  }
});
test("local imports reject malformed maps and receptor samples", () => {
  const pair = read("motor-reversal.json");
  pair.panels.forEach((p) => {
    p.frames.length = 1;
    p.layers.length = 1;
  });
  pair.startTick = 0;
  delete pair.landmarks;
  R.validate(pair);
  for (const damage of [
    (p) => p.panels[0].layers.pop(),
    (p) => (p.panels[0].layers[0][0] = "bad"),
    (p) => (p.panels[0].layers[0][0] = "?".repeat(768)),
    (p) => p.panels[1].layers[0][1].pop(),
    (p) => (p.panels[1].layers[0][1][0][1] = NaN),
    (p) => (p.field.cells = [0, 1]),
    (p) => (p.field.cells = [24, 512]),
    (p) => (p.field.range = [0.1, 0.1]),
    (p) => (p.field.tips = 65),
    (p) => delete p.field.span,
    (p) => delete p.field,
  ]) {
    const bad = structuredClone(pair);
    damage(bad);
    assert.throws(() => R.validate(bad));
  }
});

test("directional readings can stand alone and must match visible bodies", () => {
  const pair = read("exchange-success.json");
  delete pair.field;
  delete pair.landmarks;
  pair.panels.forEach((panel) => {
    delete panel.layers;
    panel.frames.length = panel.rings.length = 2;
  });
  R.validate(pair);
  for (const change of [
    (p) => (p.rings[0].center = false),
    (p) => (p.rings[0].name = p.rings[1].name),
    (p) => (p.rings[1].tips = 0),
    (p) => (p.rings[0].range = [1, 0]),
    (p) => (p.panels[0].rings[1][1][0][0] = Infinity),
    (p) => p.panels[0].rings[0].pop(),
    (p) => p.panels[1].rings[1][1].pop(),
    (p) => p.panels[0].rings[0][0][0].pop(),
    (p) => delete p.panels[1].rings,
    (p) => delete p.rings,
  ]) {
    const copy = structuredClone(pair);
    change(copy);
    assert.throws(() => R.validate(copy));
  }
});

test("probe selection follows bearing and an optional center", () => {
  const spec = { tips: 32, center: false };
  assert.equal(R.probeAt(0, 0, 100, spec), null);
  assert.equal(R.probeAt(0, 0, 100, { tips: 32 }), -1);
  assert.equal(R.probeAt(0, 22, 100, { tips: 32, center: true }), -1);
  assert.equal(R.probeAt(0, 200, 100, spec), null);
  for (let i = 0; i < 32; ++i) {
    const angle = (2 * Math.PI * i) / 32;
    assert.equal(
      R.probeAt(Math.cos(angle) * 98, Math.sin(angle) * 98, 100, spec),
      i,
    );
  }
});

test("rays rotate with the body and preserve blank readings", () => {
  const data = read("optics-short.json");
  const p = data.panels[0];
  const masked = data.panels[1];
  const body = [...p.frames[0][2][0]];
  body[4] = Math.PI / 2;
  const blocked = R.rays(data.optics, body, masked.rings[0], 0);
  assert.ok(blocked.every((r) => !r.hit));
  assert.ok(Math.abs(blocked[0].dx) < 1e-9);
  assert.equal(blocked[0].dy, 1.65);
  assert.ok(Math.abs(blocked[6].dx + 1.65) < 1e-9);
  const normal = R.rays(data.optics, body, p.rings[0], 0);
  assert.equal(normal.filter((r) => r.hit).length, 5);
  assert.ok(normal[2].hit);
  assert.ok(
    Math.abs(
      Math.hypot(normal[2].dx, normal[2].dy) - 1.65 * (1 - p.rings[0][1][0][2]),
    ) < 1e-9,
  );
  assert.throws(() => R.validate({ ...data, populations: ["A", "A"] }));
  for (const spec of [
    { reach: -1 },
    { proximity: 0.5 },
    { present: 8 },
    { present: 1 },
    { relative: "body" },
  ]) {
    assert.throws(() =>
      R.validate({ ...data, optics: { ...data.optics, ...spec } }),
    );
  }
  masked.rings[0][1][0][0] = 0.8;
  assert.throws(() => R.validate(data));
});

test("the gate branches share senses through the first changed movement", () => {
  for (const [name, tick, effect] of [
    ["injury", 54, -1],
    ["gain", 55, 1],
  ]) {
    const pair = R.validate(read("arbitration-" + name + ".json"));
    const [x, y] = pair.panels;
    assert.equal(pair.startTick, 49);
    assert.deepEqual(x.frames.slice(0, 48), y.frames.slice(0, 48));
    assert.deepEqual(x.rings.slice(0, 50), y.rings.slice(0, 50));
    assert.deepEqual(x.layers.slice(0, 50), y.layers.slice(0, 50));
    assert.deepEqual(
      x.frames[49][2][0].slice(7, 11),
      y.frames[49][2][0].slice(7, 11),
    );
    assert.equal(x.frames[49][2][0][6], 4);
    assert.equal(y.frames[49][2][0][6], 0);
    assert.equal(x.frames[tick][1][2], 0);
    assert.equal(y.frames[tick][1][2], effect);
  }
});

test("shifting the view preserves the delay between disk motion and extra food", () => {
  const disk = R.validate(read("surface-disk.json"));
  const [rough, smooth] = disk.panels;
  assert.equal(disk.initialField, true);
  assert.equal(disk.markerShape, "disk");
  assert.equal(
    rough.frames.findIndex((f) => f[1][2] > 0),
    11,
  );
  assert.equal(
    rough.frames.findIndex((f) => f[1][0] > f[1][1]),
    19,
  );
  assert.ok(smooth.frames.every((f) => f[1][0] === f[1][1]));
  assert.deepEqual(rough.frames.slice(0, 11), smooth.frames.slice(0, 11));
  assert.throws(() => R.validate({ ...disk, markerShape: "unknown" }));
  assert.throws(() => R.validate({ ...disk, initialField: "true" }));
});

test("steady close travel depends on seeing peers in the first paired example", () => {
  const data = R.validate(read("surface-peers.json"));
  const travel = ({ frames }) =>
    frames.slice(97).filter(([, m]) => m[0] > 0.9 && m[1] < 0.35 && m[2] > 0.8);
  const [visible, hidden] = data.panels.map(travel);
  assert.equal(visible.length, 90);
  assert.equal(hidden.length, 0);
  assert.equal(visible.filter(([, m]) => m[3] >= 0.75).length, 0);
  assert.ok(
    data.panels[1].rings.every((r) => r[2].flat().every((x) => x === 0)),
  );
});

test("a changed meal alters the choice only on the following draw", () => {
  const clip = R.validate(read("choice-report.json"));
  const [a, b] = clip.panels;
  assert.equal(clip.startTick, 672);
  assert.equal(a.frames[0][0], 640);
  assert.deepEqual(a.frames.slice(0, 32), b.frames.slice(0, 32));
  assert.deepEqual(a.layers.slice(0, 65), b.layers.slice(0, 65));
  for (let i = 0; i <= 64; i++) {
    const left = a.frames[i];
    const right = b.frames[i];
    assert.deepEqual(left[2][0].slice(0, 5), right[2][0].slice(0, 5));
    assert.deepEqual(left[3], right[3]);
    assert.equal(left[1][3], right[1][3]);
    // The turn contribution can change at the decision. Ray and ground
    // measurements stay identical until after movement.
    assert.deepEqual(a.rings[i].slice(1), b.rings[i].slice(1));
  }
  const offset = (k) => 5 + clip.properties.indexOf(k);
  for (const i of [32, 64]) {
    assert.equal(
      a.frames[i][2][0][offset("Shared draw (%)")],
      b.frames[i][2][0][offset("Shared draw (%)")],
    );
    for (const pane of [a, b]) {
      const [, [chance, rough], [body]] = pane.frames[i];
      assert.equal(rough, Number(chance > body[offset("Shared draw (%)")]));
    }
  }
  assert.equal(a.frames[32][1][2], a.frames[32][2][0][offset("Actual meal")]);
  assert.equal(
    a.frames[32][2][0][offset("Actual meal")],
    b.frames[32][2][0][offset("Actual meal")],
  );
  assert.ok(a.frames[32][1][2] > b.frames[32][1][2]);
  assert.equal(a.frames[32][1][1], b.frames[32][1][1]);
  assert.equal(a.frames[64][1][2], b.frames[64][1][2]);
  assert.equal(a.frames[64][1][1], 1);
  assert.equal(b.frames[64][1][1], 0);
  assert.notDeepEqual(
    a.frames[65][2][0].slice(1, 3),
    b.frames[65][2][0].slice(1, 3),
  );
  assert.ok(a.frames.at(-1)[1][3] > b.frames.at(-1)[1][3]);
});

test("a catch changes the continuation of a founding family", () => {
  const data = R.validate(read("mixed-travel.json"));
  const [a, b] = data.panels;
  assert.deepEqual(a.frames.slice(0, 39), b.frames.slice(0, 39));
  assert.deepEqual(a.rings.slice(0, 39), b.rings.slice(0, 39));
  const left = R.families(a.frames, data.parentProperty);
  const right = R.families(b.frames, data.parentProperty);
  const founder = data.focusBody;
  assert.equal(R.identity(data.populations, founder), "Ordinary #5");
  assert.equal(left.get(founder).last, 45);
  assert.deepEqual(left.get(founder).children, []);
  const child = right.get(founder).children[0];
  assert.equal(R.identity(data.populations, child), "Ordinary #14");
  assert.equal(right.get(child).first, 159);
  const grandchild = right.get(child).children[0];
  assert.equal(R.identity(data.populations, grandchild), "Ordinary #17");
  assert.equal(right.get(grandchild).first, 252);
  for (const panel of data.panels) {
    for (const [time, [ordinary, adapted], bodies] of panel.frames) {
      assert.equal(ordinary + adapted + 1, bodies.length);
      assert.equal(bodies.filter(([id]) => id % 3 === 2).length, 1);
      bodies.forEach(([id], slot) => {
        if (id % 3 === 1) {
          const returns = panel.rings[time][2][slot];
          assert.ok(returns.every((x) => x === 0 || x > 0.5));
        }
      });
    }
  }
});
