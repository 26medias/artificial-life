/* Active sensing. The value circuit can read only the centered images.
 * A separate measurement resolves the scene from the chosen position. */
"use strict";

const Viewpoint = (() => {
  const optics = typeof module === "undefined" ? Eye : require("./eye.js");
  function position(eye, action) {
    if (!Number.isInteger(action) || action < 0 || action > eye.choices)
      throw new RangeError("Unknown eye position");
    if (!action) return [0, 0];
    return optics.xy((optics.tau * (action - 1)) / eye.choices);
  }

  function localPosition(axis, r, n) {
    const [x, y] = optics.xy((optics.tau * r) / n);
    return [axis[0] * x + axis[1] * y, -axis[0] * y + axis[1] * x];
  }

  function dense(input, layers, linear = false) {
    let x = input;
    for (const [i, layer] of layers.entries()) {
      const out = new Float64Array(layer.bias);
      let n = 0;
      for (let k = 0; k < out.length; k++) {
        for (let j = 0; j < x.length; j++) out[k] += x[j] * layer.weight[n++];
        if (!linear || i < layers.length - 1) out[k] /= 1 + Math.exp(-out[k]);
      }
      x = out;
    }
    return x;
  }

  function read(model, objects, action) {
    const offset = position(model.eye, action).map((x) => x * model.eye.radius);
    return optics.camera({ ...model.camera, frames: 1 }, objects, offset)[0];
  }

  function observe(model, images, current, axis, mode) {
    const { rays: n, channels: c, frames: f } = model.camera,
      net = model[mode];
    const w = c + 3;
    let input = new Float64Array(n * w * (f + 1));
    for (let t = 0; t <= f; t++) {
      for (let r = 0; r < n; r++) {
        const bands = (t === f ? current : images[t])[r];
        const start = t * w * n + r;
        for (let j = 0; j < c; j++) input[start + j * n] = bands[j];
        input[start + c * n] = Math.hypot(...bands);
        if (t === f) {
          const [along, across] = localPosition(axis, r, n);
          input[start + (c + 1) * n] = along;
          input[start + (c + 2) * n] = across;
        }
      }
    }
    for (const layer of net.layers) input = optics.convolve(input, n, layer);
    const hidden = input.length / n;
    const features = [],
      weights = [];
    let total = 0;
    for (let r = 0; r < n; r++) {
      const z = Array.from({ length: hidden }, (_, i) => input[i * n + r]);
      const logits = dense(z, [net], true);
      features.push([...z, ...logits]);
      const q = logits.reduce((a, v) => a + Math.exp(v), 0);
      total += q;
      weights.push(q);
    }
    return {
      features,
      weights: weights.map((v) => v / total),
      probability: total / (total + n * model.camera.horizon),
    };
  }

  function plan(model, images, mode) {
    const net = model[mode],
      n = model.camera.rays;
    if (!["ordinary", "enriched"].includes(mode))
      throw new Error("Unknown training condition");
    const before = observe(model, images, images.at(-1), [0, 0], mode);
    const values = [];
    for (let action = 1; action <= model.eye.choices; action++) {
      const axis = position(model.eye, action),
        width = net.local.at(-1).bias.length;
      const combined = new Float64Array(2 * width + 1);
      for (let r = 0; r < n; r++) {
        const local = dense(
          [...before.features[r], ...localPosition(axis, r, n)],
          net.local,
        );
        for (let j = 0; j < width; j++) {
          combined[j] += before.weights[r] * local[j];
          combined[j + width] += local[j] / n;
        }
      }
      combined[2 * width] = before.probability;
      values.push(dense(combined, net.value, true)[0]);
    }
    return { probability: before.probability, values };
  }

  function decide(values, price) {
    if (!Number.isFinite(price) || price < 0)
      throw new RangeError("A cost must be nonnegative");
    let best = 0,
      threshold = price;
    for (let k = 0; k < values.length; k++)
      if (values[k] > threshold) {
        best = k + 1;
        threshold = values[k];
      }
    return best;
  }

  function predict(model, images, extra, action, mode, reverse = false) {
    const axis = position(model.eye, action).map((x) => (reverse ? -x : x));
    return observe(model, images, extra, axis, mode).probability;
  }

  return { position, read, plan, decide, predict };
})();
if (typeof module !== "undefined") module.exports = Viewpoint;
