/* Local computation for the four-image contact experiment. The neural model
 * only receives measurements from the camera. Physics is evaluated separately. */
"use strict";

const Eye = (() => {
  const tau = 2 * Math.PI;
  const xy = (a) => [Math.cos(a), Math.sin(a)];
  const at = (ob, t) => [ob.p[0] + t * ob.v[0], ob.p[1] + t * ob.v[1]];
  const wrap = (i, n) => ((i % n) + n) % n;

  function camera(cfg, objects, origin = [0, 0]) {
    const frames = [];
    for (let t = 1 - cfg.frames; t <= 0; t++) {
      const centers = objects.map((ob) =>
        at(ob, t).map((x, j) => x - origin[j]),
      );
      const pixels = [];
      for (let i = 0; i < cfg.rays; i++) {
        const [dx, dy] = xy((tau * i) / cfg.rays);
        let length = cfg.reach,
          which = -1;
        for (let k = 0; k < objects.length; k++) {
          const [x, y] = centers[k],
            ob = objects[k];
          const along = x * dx + y * dy;
          const disc = along * along - (x * x + y * y - ob.r * ob.r);
          if (along < 0 || disc < 0) continue;
          const entry = Math.max(0, along - Math.sqrt(disc));
          if (entry < length) {
            length = entry;
            which = k;
          }
        }
        pixels.push({
          length,
          which,
          bands: which < 0 ? Array(cfg.channels).fill(0) : objects[which].color,
        });
      }
      frames.push(pixels);
    }
    return frames;
  }

  function touch(cfg, objects) {
    let time = Infinity,
      port = 0,
      bearing = null;
    for (const ob of objects) {
      const [x, y] = ob.p,
        [u, v] = ob.v,
        gap = ob.r + cfg.radius;
      const b = x * u + y * v,
        a = u * u + v * v,
        c = x * x + y * y - gap * gap;
      const d = b * b - a * c;
      if (c > 0 && (!a || b >= 0 || d < 0)) continue;
      const t = c <= 0 ? 0 : c / (-b + Math.sqrt(d));
      if (t >= time) continue;
      time = t;
      bearing = wrap(
        Math.round((Math.atan2(y + v * t, x + u * t) * cfg.rays) / tau),
        cfg.rays,
      );
      port =
        t <= cfg.horizon
          ? 1 + (Math.max(1, Math.ceil(t)) - 1) * cfg.rays + bearing
          : 0;
    }
    return { port, time, bearing };
  }

  function convolve(x, n, layer) {
    const { kernel, dilation, weight, bias } = layer;
    const w = x.length / n;
    const out = new Float64Array(n * bias.length);
    for (let i = 0; i < bias.length; i++) {
      const data = out.subarray(i * n, (i + 1) * n);
      data.fill(bias[i]);
      let index = i * w * kernel;
      for (let j = 0; j < w; j++) {
        for (let k = 0; k < kernel; k++) {
          let r = wrap((k - (kernel >> 1)) * dilation, n);
          const a = weight[index++];
          for (let p = 0; p < n; p++) {
            data[p] += a * x[j * n + r];
            if (++r === n) r = 0;
          }
        }
      }
      for (let p = 0; p < n; p++) data[p] /= 1 + Math.exp(-data[p]);
    }
    return out;
  }

  // Flat outputs follow the PyTorch order. Silence, then one ring per tick.
  function forecast(model, images, mode) {
    if (!["history", "snapshot"].includes(mode))
      throw new Error("Unknown model");
    const { rays: n, channels: c, frames: f, horizon: h } = model.camera;
    const net = model[mode];
    let x = new Float64Array(n * (c + 1) * f);
    for (let t = 0; t < f; t++) {
      const panorama = images[mode === "history" ? t : f - 1];
      for (let r = 0; r < n; r++) {
        const bands = panorama[r];
        for (let j = 0; j < c; j++) x[(t * c + j) * n + r] = bands[j];
        x[(f * c + t) * n + r] = Math.hypot(...bands);
      }
    }
    for (const layer of net.layers) x = convolve(x, n, layer);
    const prob = new Float64Array(1 + n * h),
      width = x.length / n;
    let total = 1;
    prob[0] = 1;
    for (let t = 0; t < h; t++) {
      for (let r = 0; r < n; r++) {
        let y = net.bias[t];
        for (let j = 0; j < width; j++)
          y += x[j * n + r] * net.weight[t * width + j];
        const a = Math.exp(y) / (n * h);
        prob[1 + t * n + r] = a;
        total += a;
      }
    }
    for (let i = 0; i < prob.length; i++) prob[i] /= total;
    return prob;
  }

  function scene(cfg, { path, angle, speed, radius, delay, surround }) {
    const a = (angle * tau) / 360;
    const scale = path === "large" ? 2 : 1,
      twin = path === "small" || path === "large";
    const r = twin ? 0.075 * scale : radius;
    const v = twin ? 0.08 * scale : speed;
    const d = twin ? 0.54 * scale : r + cfg.radius + v * delay;
    const heading =
      path === "retreat"
        ? a
        : a +
          Math.PI +
          (path === "miss" ? Math.asin((r + cfg.radius + 0.045) / d) : 0);
    const make = (size, distance, arc, rate, direction, color) => ({
      r: size,
      p: xy(arc).map((k) => k * distance),
      v: xy(direction).map((k) => k * rate),
      color,
    });
    const objects = [
      make(r, d, a, v, heading, [0.56, -0.21, 0.13, 0.64, 0.072, -0.44]),
    ];
    if (!twin && surround !== "clear") {
      objects.push(
        make(
          0.125,
          0.77,
          a + 2.05,
          0.066,
          a + 3.25,
          [0.33, 0.63, -0.33, 0.28, -0.53, 0.09],
        ),
        make(
          0.085,
          0.53,
          a - 1.32,
          0.056,
          a - 2.21,
          [-0.17, 0.32, 0.41, 0.7, 0.41, 0.23],
        ),
        make(
          0.11,
          0.92,
          a - 2.92,
          0.084,
          a + 2.17,
          [0.68, -0.11, 0.02, -0.52, 0.47, 0.16],
        ),
        make(
          0.097,
          0.3,
          surround === "screen" ? a : a + 0.82,
          0.049,
          a + Math.PI / 2,
          [-0.32, -0.48, 0.14, -0.18, 0.37, 0.68],
        ),
      );
    }
    return objects;
  }
  return { camera, touch, forecast, scene, xy, at, tau, wrap, convolve };
})();
if (typeof module !== "undefined") module.exports = Eye;
