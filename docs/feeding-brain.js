// Shared neural controller for one or more contact sites. A host supplies
// noisy signatures at the tips, bodily readings and the previous contact.
// No positions, material labels, available food or motor mechanics enter here.
"use strict";
const FeedingBrain = (() => {
  const f = Math.fround;
  const zeros = (n) => Array(n).fill(0);
  const initial = () => ({
    history: zeros(75),
    pool: [0, 0],
    previous: zeros(10),
    familiar: 0,
    book: [],
  });
  function vector(a, n, min = -1e5, max = 1e5) {
    if (
      (!Array.isArray(a) &&
        !(a instanceof Float32Array) &&
        !(a instanceof Float64Array)) ||
      a.length !== n
    )
      throw new TypeError("Unexpected number of values");
    for (const x of a)
      if (!Number.isFinite(x) || x < min || x > max)
        throw new RangeError("Invalid reading");
    return a;
  }
  function validate(s) {
    vector(s.history, 75);
    vector(s.pool, 2, 0, 1);
    vector(s.previous, 10, -1, 1);
    vector([s.familiar], 1, 0, 1);
    if (!Array.isArray(s.book) || s.book.length > 4)
      throw new TypeError("Expected up to four private memories");
    for (const m of s.book) {
      vector(m.key, 10, -1.00001, 1.00001);
      vector(m.effect, 2, 0, 1);
    }
    return s;
  }
  function read(text, n) {
    const bytes = Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
    if (bytes.length !== 4 * n) throw new TypeError("Invalid weight count");
    const view = new DataView(bytes.buffer);
    return vector(
      Float32Array.from({ length: n }, (_, i) => view.getFloat32(4 * i, true)),
      n,
    );
  }
  function dot(a, b, offset = 0) {
    let sum = 0;
    for (let i = 0; i < a.length; i++) sum += a[i] * b[offset + i];
    return f(sum);
  }
  function layer({ weight, bias }, ins, outs, activation = Math.tanh) {
    const matrix = read(weight, ins * outs),
      b = read(bias, outs);
    return (x) =>
      Array.from(b, (bias, i) =>
        f(activation(f(dot(x, matrix, i * ins) + bias))),
      );
  }
  function unit(z) {
    const norm = Math.max(f(Math.hypot(...z)), 1e-6);
    return z.map((x) => f(x / norm));
  }
  function write(book, previous, feedback) {
    if (!feedback[0] && !feedback[1]) return book.slice();
    const key = unit(previous);
    const scores = book.map((entry) => dot(key, entry.key));
    const best = Math.max(...scores);
    const replace = best >= 0.88 ? scores.indexOf(best) : 3;
    return [
      { key, effect: Array.from(feedback) },
      ...book.filter((e, i) => i !== replace),
    ];
  }
  function lookup(z, book) {
    const key = unit(z);
    const sum = [0, 0, 0];
    for (const entry of book) {
      const w = f(Math.exp((Math.min(1, dot(key, entry.key)) - 1) * 32));
      sum[0] += w * entry.effect[0];
      sum[1] += w * entry.effect[1];
      sum[2] += w;
    }
    return sum.map((x) => f(x / (0.1 + sum[2])));
  }
  function compile(data) {
    if (data?.type !== "intake-immediate-v1" || data.layers?.length !== 5)
      throw new TypeError("Expected immediate contact policy");
    const [a, b, c, d, e] = data.layers;
    const encode = layer(a, 6, 10);
    const context = layer(b, 77, 20),
      regulate = layer(c, 20, 2, (x) => 1 / (1 + Math.exp(-x)));
    const local = layer(d, 15, 20),
      score = layer(e, 20, 1, (x) => x);
    function step(
      state,
      { sites, internal, feedback },
      draw,
      { recall: useMemory = true } = {},
    ) {
      validate(state);
      if (!Array.isArray(sites) || !sites.length)
        throw new TypeError("Supply one six-band signature per feeding tip");
      vector(internal, 2, 0, 1);
      vector(feedback, 2, 0, 1);
      if (!(Number.isFinite(draw) && draw >= 0 && draw < 1))
        throw new RangeError("Supply a draw in [0, 1)");
      const z = sites.map((x) => encode(vector(x, 6, -16, 16)));
      const mean = zeros(10).map((_, j) =>
        f(z.reduce((s, row) => s + row[j], 0) / z.length),
      );
      const frame = [
        ...mean,
        ...state.previous,
        ...feedback,
        state.familiar,
        ...internal,
      ];
      const history = [...state.history.slice(25), ...frame];
      const pool = regulate(context([...history, ...state.pool]));
      // Blocking recall changes the readout only. New contacts are still stored.
      const book = write(state.book, state.previous, feedback);
      const recall = z.map((row) =>
        useMemory ? lookup(row, book) : [0, 0, 0],
      );
      const logits = [
        0,
        ...z.map((row, i) => score(local([...row, ...recall[i], ...pool]))[0]),
      ];
      const peak = Math.max(...logits);
      const weights = logits.map((x) => Math.exp(x - peak)),
        sum = weights.reduce((a, b) => a + b, 0);
      const probabilities = weights.map((x) => f(x / sum));
      let action = 0,
        total = 0;
      while (action < z.length && draw >= f((total += probabilities[action])))
        action++;
      const previous = action ? z[action - 1] : zeros(10);
      const familiar = action ? recall[action - 1][2] : 0;
      return {
        action,
        probabilities,
        recall,
        levels: pool,
        state: { history, pool, book, previous, familiar },
      };
    }
    return { initial, validate, step, seed: data.seed };
  }
  return { initial, validate, compile };
})();
if (typeof module !== "undefined") module.exports = FeedingBrain;
