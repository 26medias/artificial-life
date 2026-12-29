// A controller for a host-owned world. No renderer, actor IDs or global clock.
// The trained policy selects a command from one sensory frame and private state.
"use strict";
const CreatureBrain = (() => {
  const rays = 64,
    channels = 6,
    pixels = rays * channels;
  const zeros = (n) => Array(n).fill(0);
  const sigmoid = (x) => 1 / (1 + Math.exp(-x));
  const initial = () => ({
    panoramas: zeros(3 * pixels),
    history: zeros(3 * 28),
    pool: zeros(4),
    book: [],
  });

  function vector(x, n, bound = 1e5, minimum = -bound) {
    if (
      (!Array.isArray(x) &&
        !(x instanceof Float32Array) &&
        !(x instanceof Float64Array)) ||
      x.length !== n
    )
      throw new TypeError("Unexpected number of sensory or state values");
    for (let i = 0; i < n; i++)
      if (!Number.isFinite(x[i]) || x[i] < minimum || x[i] > bound)
        throw new RangeError("Invalid sensory or state value");
    return x;
  }
  function validate(state) {
    vector(state.panoramas, 3 * pixels, 16);
    vector(state.history, 3 * 28);
    vector(state.pool, 4, 1, 0);
    if (!Array.isArray(state.book) || state.book.length > 8)
      throw new Error("Invalid contact memory");
    for (const entry of state.book) {
      vector(entry.key, channels, 1.00001);
      vector(entry.effect, 2, 256, 0);
    }
    return state;
  }
  function weights(data, n) {
    if (typeof data !== "string" || data.length !== 4 * Math.ceil((4 * n) / 3))
      throw new Error("Invalid neural weights");
    const raw = Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
    if (raw.length !== 4 * n) throw new Error("Truncated neural weights");
    const view = new DataView(raw.buffer);
    return vector(
      Float32Array.from({ length: n }, (_, i) => view.getFloat32(4 * i, true)),
      n,
    );
  }
  const unit = (key) => {
    const d = Math.max(Math.hypot(...key), 1e-6);
    return Array.from(key, (x) => x / d);
  };
  function dot(a, b, offset = 0) {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i] * b[offset + i];
    return s;
  }
  function softmax(x) {
    const m = Math.max(...x);
    if (m === -Infinity) return zeros(x.length);
    const z = x.map((v) => Math.exp(v - m));
    const sum = z.reduce((a, b) => a + b);
    return z.map((v) => v / sum);
  }
  function write(book, obs, threshold) {
    if (obs.feedback[0] + obs.feedback[1] === 0) return book;
    const key = unit(obs.lastTouch);
    let match = -1,
      best = -Infinity;
    for (let i = 0; i < book.length; i++) {
      const score = dot(key, book[i].key);
      if (score >= threshold && score > best) {
        best = score;
        match = i;
      }
    }
    return [
      { key, effect: Array.from(obs.feedback) },
      ...book.filter((_, i) => i !== match).slice(0, 7),
    ];
  }
  function recall(book, query, scale) {
    let meals = 0,
      damage = 0,
      mass = 0;
    for (const entry of book) {
      const w = Math.exp((Math.min(dot(query, entry.key), 1) - 1) * scale);
      meals += w * entry.effect[0];
      damage += w * entry.effect[1];
      mass += w;
    }
    return [meals / (0.1 + mass), damage / (0.1 + mass), mass / (0.1 + mass)];
  }

  function compile(data, module = null) {
    const wasm = module ? new WebAssembly.Instance(module).exports : null;
    if (
      data.format !== "artificial-life/vision/1" ||
      data.match !== 0.9 ||
      data.scale !== 32
    )
      throw new Error("Unknown controller format");
    const read = (key, n) => weights(data.weights[key], n);
    const basis = read("basis", 64 * 5 * 8);
    const axes = read("rays", 2 * rays),
      directions = read("commands", 18);
    const commands = Array.from({ length: 9 }, (_, i) => [
      directions[i * 2],
      directions[i * 2 + 1],
    ]);
    function linear(name, n, m, activate = null, bias = true) {
      const w = read(name + ".weight", n * m),
        b = bias ? read(name + ".bias", m) : zeros(m);
      return (x) => {
        const y = new Array(m);
        for (let j = 0; j < m; j++) {
          const s = b[j] + dot(x, w, j * n);
          y[j] = activate ? activate(s) : s;
        }
        return y;
      };
    }

    // Each convolution spans five taps on a circular image. Reuse scratch
    // storage between individuals. Never return a view into these buffers.
    function convolution(k, n, m, dilation) {
      const id = "eye.encoder." + k,
        width = 5 * n;
      const w = read(id + ".weight", m * width),
        bias = read(id + ".bias", m);
      if (wasm) {
        const buffer = wasm.memory.buffer;
        const input = new Float32Array(buffer, wasm.input(), rays * n);
        const output = new Float32Array(buffer, wasm.output(), rays * m);
        const kernel = new Float32Array(buffer, wasm.weights(), width * m);
        const offset = new Float32Array(buffer, wasm.bias(), m);
        const interleaved = Float32Array.from(
          w,
          (_, i) => w[(i % m) * width + Math.floor(i / m)],
        );
        return (x) => {
          input.set(x);
          kernel.set(interleaved);
          offset.set(bias);
          wasm.convolve(k);
          for (let j = 0; j < output.length; j++)
            output[j] *= sigmoid(output[j]);
          return output;
        };
      }
      const y = new Float32Array(rays * m),
        patch = new Float32Array(width);
      return (x) => {
        for (let r = 0; r < rays; r++) {
          let q = 0;
          for (let j = -2; j <= 2; j++) {
            const p = ((r + j * dilation + rays) % rays) * n;
            for (let i = 0; i < n; i++) patch[q++] = x[p + i];
          }
          let p = 0;
          for (let f = 0; f < m; f++) {
            let s = bias[f];
            // Use the same independent float32 products and sums as SIMD.
            for (let i = 0; i < width; i++, p++)
              s = Math.fround(s + Math.fround(patch[i] * w[p]));
            y[r * m + f] = s * sigmoid(s);
          }
        }
        return y;
      };
    }

    const conv = [
      convolution(0, 28, 32, 1),
      convolution(2, 32, 32, 1),
      convolution(4, 32, 32, 2),
      convolution(6, 32, 16, 3),
    ];
    const input = new Float32Array(28 * rays);
    function encode(past, image) {
      for (let r = 0; r < rays; r++)
        for (let t = 0; t < 4; t++) {
          const frame = t === 3 ? image : past;
          let norm = 0;
          for (let c = 0; c < 6; c++) {
            const x = frame[(t === 3 ? 0 : t * pixels) + 6 * r + c];
            input[28 * r + 6 * t + c] = x;
            norm += x * x;
          }
          input[28 * r + 24 + t] = Math.sqrt(norm);
        }
      let y = input;
      for (const layer of conv) y = layer(y);
      return y;
    }

    const predict = linear("eye.contact", 16, 5);
    const features = linear("features.0", 24, 24, Math.tanh);
    const query = linear("attend.query", 4, 24),
      key = linear("attend.keys", 24, 24, null, false),
      value = linear("attend.value", 24, 24);
    const gland = linear("regulator.network.0", 88, 24, Math.tanh),
      secrete = linear("regulator.network.2", 24, 4, sigmoid);
    const retain = read("regulator.kinetics.retention", 4),
      uptake = read("regulator.kinetics.uptake", 4),
      inhibit = read("regulator.kinetics.inhibition", 16);
    const motor = linear("steer.0", 28, 24, Math.tanh),
      score = linear("steer.2", 24, 6),
      rest = linear("rest", 4, 1);

    function step(
      state,
      obs,
      {
        draw,
        connections = null,
        blockRecall = false,
        omitRecord = null,
        diagnostics = false,
      } = {},
    ) {
      const image = vector(obs.spectrum, pixels, 16);
      vector(obs.lastTouch, 6, 16);
      vector(obs.feedback, 2, 256, 0);
      vector(obs.internal, 2, 1, 0);
      if (connections !== null) vector(connections, 18, 1.5);
      if (
        draw !== undefined &&
        !(Number.isFinite(draw) && draw >= 0 && draw < 1)
      )
        throw new RangeError("Use a motor draw in [0, 1)");
      const book = write(state.book, obs, data.match);
      // An experimental interruption affects reading only. If new evidence
      // replaces the entry, the new one has its own identity and is readable.
      const readable =
        omitRecord === null ? book : book.filter((e) => e !== omitRecord);
      const z = encode(state.panoramas, image);
      const local = new Array(rays),
        attention = zeros(rays).fill(-Infinity);
      const seen = [],
        context = query(state.pool);
      const records = diagnostics ? zeros(3 * rays) : null,
        bias = diagnostics ? zeros(3 * rays) : null;
      for (let r = 0; r < rays; r++) {
        const light = [
          image[6 * r],
          image[6 * r + 1],
          image[6 * r + 2],
          image[6 * r + 3],
          image[6 * r + 4],
          image[6 * r + 5],
        ];
        if (light.every((x) => x === 0)) continue;
        seen.push(r);
        const normalized = unit(light);
        const recalled = blockRecall
          ? [0, 0, 0]
          : recall(readable, normalized, data.scale);
        const latent = z.subarray(r * 16, r * 16 + 16);
        const x = Array.from(latent, (v) => Math.tanh(v / 2));
        for (const v of predict(latent)) x.push(Math.tanh(v / 6));
        for (let j = 0; j < 3; j++) {
          const offset =
            connections === null
              ? 0
              : Math.tanh(dot(normalized, connections, j * 6));
          if (diagnostics) {
            records[3 * r + j] = recalled[j];
            bias[3 * r + j] = offset;
          }
          x.push(recalled[j] + offset);
        }
        local[r] = features(x);
        attention[r] = dot(context, key(local[r])) / Math.sqrt(24);
      }
      const glandAttention = softmax(attention),
        summary = zeros(24);
      for (const r of seen) {
        const y = value(local[r]);
        for (let j = 0; j < 24; j++) summary[j] += glandAttention[r] * y[j];
      }
      const history = state.history
        .slice(28)
        .concat(summary, ...obs.feedback, ...obs.internal);
      const drive = secrete(gland(history.concat(state.pool)));
      const pool = state.pool.map((v, i) => {
        let coupled = 1;
        for (let j = 0; j < 4; j++)
          coupled += state.pool[j] * inhibit[4 * j + i];
        const residual = v * retain[i];
        return residual + ((1 - residual) * uptake[i] * drive[i]) / coupled;
      });
      const motion = new Array(rays),
        priority = zeros(rays).fill(-Infinity);
      for (const r of seen) {
        motion[r] = score(motor(local[r].concat(pool)));
        priority[r] = motion[r][0];
      }
      const focus = softmax(priority),
        logits = zeros(9);
      logits[0] = rest(pool)[0];
      for (const r of seen)
        for (let k = 0; k < 5; k++) {
          const w = motion[r][k + 1] * focus[r];
          for (let j = 0; j < 8; j++)
            logits[j + 1] += w * basis[(r * 5 + k) * 8 + j];
        }
      const probabilities = softmax(logits);
      let action = 0;
      if (draw === undefined) action = logits.indexOf(Math.max(...logits));
      else {
        let total = 0;
        while (action < 8 && draw >= (total += probabilities[action])) action++;
      }
      const panoramas = state.panoramas.slice(pixels);
      for (let j = 0; j < pixels; j++) panoramas.push(image[j]);
      const next = { panoramas, history, pool, book };
      const result = { action, probabilities, state: next, attention: focus };
      if (diagnostics)
        Object.assign(result, {
          drive,
          glandAttention,
          records,
          bias,
          logits,
          encoded: Array.from(z),
        });
      return result;
    }
    return { initial, validate, step, commands, axes, seed: data.seed };
  }
  return { compile, initial, validate };
})();
if (typeof module !== "undefined") module.exports = CreatureBrain;
