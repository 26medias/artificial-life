const test = require("node:test");
const assert = require("node:assert/strict");
const eye = require("../docs/eye.js");
const aperture = require("../docs/aperture.js");
const model = require("../docs/active-eyes.json");
const cases = require("./aperture-fixture.json");
const bands = (row) => row.map((pixel) => pixel.bands);

test("Position readings, values and forecasts match the active PyTorch eyes", () => {
  let worst = 0;
  for (const scene of cases) {
    const images = eye.camera(model.camera, scene.objects).map(bands);
    assert.equal(eye.touch(model.camera, scene.objects).port > 0, scene.touch);
    const extra = [];
    for (let j = 0; j <= 8; j++) {
      const rays = aperture.read(model, scene.objects, j);
      assert.deepEqual(
        rays.map((pixel) => pixel.which),
        scene.pixels[j],
      );
      extra.push(bands(rays));
    }
    for (const mode of ["ordinary", "enriched"]) {
      const plan = aperture.plan(model, images, mode);
      worst = Math.max(
        worst,
        Math.abs(plan.probability - scene.probability[mode][0]),
      );
      plan.values.forEach((v, i) => {
        worst = Math.max(worst, Math.abs(scene.values[mode][i] - v));
      });
      for (const cost of [0, 0.01, 0.03, 0.06, 0.12])
        assert.equal(
          aperture.decide(plan.values, cost),
          aperture.decide(scene.values[mode], cost),
        );
      for (const [j, pixels] of extra.entries()) {
        for (const reverse of [false, true]) {
          const ref = (reverse ? scene.inverted : scene.probability)[mode][j];
          const result = aperture.predict(
            model,
            images,
            pixels,
            j,
            mode,
            reverse,
          );
          worst = Math.max(worst, Math.abs(result - ref));
        }
      }
    }
  }
  assert.ok(worst < 1e-5, `largest error ${worst}`);
});

test("A chooser has no access to the two scale outcomes or the shifted pixels", () => {
  for (const angle of [0, 17, 42, 81, 180, 270, 357]) {
    const pair = ["small", "large"].map((path) =>
      eye.scene(model.camera, { angle, path }),
    );
    const images = pair.map((scene) =>
      eye.camera(model.camera, scene).map(bands),
    );
    assert.deepEqual(images[0], images[1]);
    for (const mode of ["ordinary", "enriched"]) {
      const [a, b] = images.map((frames) => aperture.plan(model, frames, mode));
      assert.deepEqual(a, b);
      assert.equal(aperture.decide(a.values, 100), 0);
    }
  }
  assert.equal(aperture.decide([0.4, 0.2], 0.4), 0);
  assert.equal(aperture.decide([0.4, 0.4], 0.39), 1);
  assert.throws(() => aperture.decide([0], -0.01));
  assert.throws(() => aperture.position(model.eye, 9));
});
