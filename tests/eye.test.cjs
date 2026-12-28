const test = require("node:test");
const assert = require("node:assert/strict");
const eye = require("../docs/eye.js");
const model = require("../docs/eyes.json");
const cases = require("./optical-fixture.json");
const { camera: cfg } = model;
const images = (frames) => frames.map((f) => f.map((r) => r.bands));

test("Ray occlusion, future skin address and all 321 predictions match the PyTorch examples", () => {
  let worst = 0;
  for (const example of cases) {
    const frames = eye.camera(cfg, example.objects);
    assert.deepEqual(
      frames.map((f) => f.map((r) => r.which)),
      example.rays,
    );
    assert.equal(eye.touch(cfg, example.objects).port, example.port);
    for (const mode of ["history", "snapshot"]) {
      const result = eye.forecast(model, images(frames), mode);
      const ref = example.prediction[mode];
      assert.equal(result.length, ref.length);
      assert.ok(Math.abs(result.reduce((a, b) => a + b) - 1) < 1e-12);
      result.forEach((p, i) => {
        worst = Math.max(worst, Math.abs(p - ref[i]));
      });
    }
  }
  assert.ok(worst < 0.00001, `largest difference ${worst}`);
});

function capture(path, angle, surround) {
  const objects = eye.scene(cfg, {
    path,
    angle,
    surround,
    speed: 0.11,
    radius: 0.11,
    delay: 3.5,
  });
  return {
    ...eye.touch(cfg, objects),
    frames: images(eye.camera(cfg, objects)),
  };
}
test("Changing motion holds the present image still, scale can preserve every image", () => {
  for (const angle of [0, 42, 90, 128, 180, 270, 359]) {
    for (const surround of ["clear", "clutter", "screen"]) {
      const hit = capture("approach", angle, surround);
      assert.ok(hit.port > 0);
      for (const name of ["retreat", "miss"]) {
        const variant = capture(name, angle, surround);
        assert.equal(variant.port, 0);
        assert.deepEqual(variant.frames.at(-1), hit.frames.at(-1));
      }
      const small = capture("small", angle, surround),
        large = capture("large", angle, surround);
      assert.deepEqual(small.frames, large.frames);
      assert.ok(small.port > 0);
      assert.equal(large.port, 0);
      assert.ok(Math.abs(small.time - 4.75) < 1e-12);
      assert.ok(Math.abs(large.time - 5.28125) < 1e-12);
    }
  }
});
