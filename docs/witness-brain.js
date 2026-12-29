// The eye converts surfaces into spectra. Only those six readings per bearing
// and private memory can enter the trained controller, including on the probe.
"use strict";
const Witness = (() => {
  const arms = [
    "visible",
    "constant",
    "reverse",
    "unrelated",
    "rotated",
    "offset",
    "erase",
    "exchange",
  ];
  const range = (n, f) => Array.from({ length: n }, (_, i) => f(i));
  const zero = (n) => new Array(n).fill(0);
  const empty = () => range(12, () => zero(4));
  const f = Math.fround;
  const noiseCache = new WeakMap();

  function noise(world) {
    if (!noiseCache.has(world)) {
      const binary = atob(world.noise);
      if (binary.length !== 8 * 64 * 6 * 4)
        throw new Error("Wrong number of optical samples");
      const bytes = Uint8Array.from(binary, (c) => c.charCodeAt(0));
      const view = new DataView(bytes.buffer);
      const errors = range(binary.length / 4, (i) =>
        view.getFloat32(4 * i, true),
      );
      if (!errors.every(Number.isFinite))
        throw new Error("Invalid sensor error");
      noiseCache.set(world, errors);
    }
    return noiseCache.get(world);
  }

  function scene(world, copy, t, arm = "visible", dim = 80) {
    if (
      !arms.includes(arm) ||
      dim < 0 ||
      dim > 100 ||
      !Number.isFinite(dim) ||
      ![0, 1].includes(copy) ||
      !Number.isInteger(t) ||
      t < 0 ||
      t > 7
    )
      throw new Error("Unknown treatment or frame");
    const k = world.index[0];
    const hurt = copy === 0 ? 1 - k : k;
    const rotate = arm === "rotated" && t >= 2;
    const offset = arm === "offset";
    const exposed = t === 2 || t === 3;
    const dark = arm === "reverse" ? 1 - hurt : hurt;
    const gain = (i) =>
      exposed && arm !== "constant" && i === dark ? f(1 - f(dim / 100)) : 1;
    const positions = offset ? world.offset : world.incoming;
    const pigments = arm === "unrelated" ? world.other : world.materials;
    const { hits } = world;
    let ids = zero(64);
    if (t < 2) ids = (offset ? hits.offset : hits.early)[t];
    if (exposed) ids = rotate ? hits.rotated : hits.later;
    if (t === 7) ids = hits.probe;
    // Surface numbers describe the drawing only. Id zero is open space.
    const surfaces = [null];
    if (t < 4) {
      if (t < 2)
        for (let i = 0; i < 2; i++) {
          const center = positions[i].map((x, j) =>
            f(x + t * world.velocity[i][j]),
          );
          surfaces[1 + i] = {
            center,
            radius: 0.105,
            bands: pigments[i],
            kind: "material",
            index: i,
          };
        }
      for (let i = 0; i < 2; i++) {
        const [x, y] = world.receivers[i];
        surfaces[3 + i] = {
          center: rotate ? [-y, x] : [x, y],
          radius: 0.14,
          bands: world.coatings[i].map((v) => f(v * gain(i))),
          kind: "recipient",
          index: i,
        };
      }
      for (let i = 0; i < 3; i++)
        surfaces[5 + i] = {
          center: world.stems[i],
          radius: 0.1,
          bands: world.background[i],
          kind: "surface",
          index: i,
        };
    }
    if (t === 7)
      surfaces[8] = {
        center: world.bearing[0].map((v) => f(f(0.32) * v)),
        radius: 0.105,
        bands: world.materials[k],
        kind: "probe",
        index: k,
      };
    const error = noise(world);
    const image = ids.map((id, i) => {
      const color = id === 0 ? null : surfaces[id].bands;
      return range(6, (b) =>
        f((color ? color[b] : 0) + error[(t * 64 + i) * 6 + b]),
      );
    });
    return { image, surfaces, ids, hurt };
  }

  function dot(x, y) {
    let sum = 0;
    for (let i = 0; i < x.length; i++) sum += x[i] * y[i];
    return sum;
  }
  function layer(weights, name, tanh = false) {
    const matrix = weights[name + ".weight"],
      bias = weights[name + ".bias"];
    return (x) => {
      const result = new Array(bias.length);
      for (let i = 0; i < bias.length; i++) {
        const z = dot(matrix[i], x) + bias[i];
        result[i] = tanh ? Math.tanh(z) : z;
      }
      return result;
    };
  }
  function softmax(x) {
    const max = Math.max(...x);
    const exp = x.map((v) => Math.exp(v - max));
    const total = exp.reduce((a, b) => a + b, 0);
    return exp.map((v) => v / total);
  }
  function query(keys, links) {
    return keys.map((key) => {
      const out = zero(4);
      for (let j = 0; j < 12; j++)
        for (let k = 0; k < 4; k++) out[k] += key[j] * links[j][k];
      return out;
    });
  }
  function controller(weights, retention) {
    const encode = layer(weights, "field.codec.0", true),
      address = layer(weights, "field.address");
    const writeIn = layer(weights, "field.writer.0", true),
      writeOut = layer(weights, "field.writer.2");
    const motorIn = layer(weights, "motor.0", true),
      motorOut = layer(weights, "motor.2");
    function key(x) {
      const u = address(x);
      const norm = Math.max(1e-6, Math.sqrt(dot(u, u)));
      return u.map((v) => v / norm);
    }
    return (image, memory) => {
      // The motor uses the matrix as it was when the image arrived.
      const code = image.map(encode);
      const keys = code.map(key);
      const before = memory ? memory.links : empty();
      const recall = query(keys, before);
      const local = code.map((x, i) => motorOut(motorIn(x.concat(recall[i]))));
      const attention = softmax(local.map((row) => row[0]));
      const logit = dot(
        attention,
        local.map((row) => row[1]),
      );
      const p = 1 / (1 + Math.exp(-logit));
      if (!Number.isFinite(p)) throw new Error("Invalid network output");
      let writes = zero(image.length);
      const links = before.map((row) => row.map((v) => retention * v));
      if (memory) {
        // A silent alternative with logit zero competes with all 64 writes.
        const proposed = memory.code.map((old, i) =>
          writeOut(writeIn(old.concat(code[i]))),
        );
        writes = softmax([...proposed.map((v) => v[4]), 0]).slice(0, -1);
        const predicted = query(memory.keys, links);
        for (let i = 0; i < image.length; i++)
          for (let k = 0; k < 4; k++) {
            const correction =
              (Math.tanh(proposed[i][k]) - predicted[i][k]) * writes[i];
            for (let j = 0; j < 12; j++)
              links[j][k] += memory.keys[i][j] * correction;
          }
      }
      return {
        p,
        before,
        attention,
        writes,
        recall,
        memory: { code, keys, links },
      };
    };
  }

  function replay(record, model, index, arm = "visible", dim = 80) {
    const world = record.worlds[index],
      network = record.models[model];
    if (!world || !network) throw new Error("Missing observer or scene");
    const step = controller(network.weights, record.retention);
    const histories = [[], []];
    let memory = [null, null];
    for (let t = 0; t < 8; t++) {
      if (t === 7 && arm === "erase")
        memory = memory.map((old) => ({ ...old, links: empty() }));
      if (t === 7 && arm === "exchange")
        memory = memory.map((old, i) => ({
          ...old,
          links: memory[1 - i].links,
        }));
      for (let i = 0; i < 2; i++) {
        const field = scene(world, i, t, arm, dim);
        const result = step(field.image, memory[i]);
        histories[i].push({ ...field, ...result });
        memory[i] = result.memory;
      }
    }
    const referenceKey =
      arm === "constant" || (arm === "visible" && dim === 0)
        ? "constant"
        : dim === 80
          ? arm
          : null;
    const outcomes = histories.map((history, i) => {
      const p = history[7].p,
        open = world.draw < p;
      const archived = referenceKey
        ? network.reference[referenceKey][i][index]
        : null;
      return { p, open, net: open ? (i ? -1 : 1) : 0, archived };
    });
    return { world, histories, outcomes, referenceKey };
  }
  return { arms, scene, controller, replay };
})();
if (typeof module !== "undefined") module.exports = Witness;
