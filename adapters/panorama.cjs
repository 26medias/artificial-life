// A panoramic receptor array. Only surface geometry and physical appearance
// enter here. Color, motion, brightness and local chemicals have no object IDs.
const Senses = (() => {
  const N = 48,
    turn = Math.PI * 2,
    step = turn / N;
  const directions = Array.from({ length: N }, (_, i) => [
    Math.cos(i * step),
    Math.sin(i * step),
  ]);
  const channels = [
    "proximity",
    "red",
    "green",
    "blue",
    "closing",
    "crossing",
    "hardness",
    "glow",
    "light",
    "scent",
    "touch",
    "selfMotion",
  ];
  const stride = channels.length;
  const wall = [0.24, 0.35, 0.32],
    dark = [0, 0, 0];
  const bound = (x) => Math.max(-1, Math.min(x, 1));
  function scan(
    { x, y, vx, vy, heading, range, light, bodyRadius = 0.07 },
    scene,
  ) {
    const { surfaces, width, height, sample } = scene;
    const cos = Math.cos(heading),
      sin = Math.sin(heading);
    const depth = new Float64Array(N),
      hits = new Array(N).fill(null);
    const dx = new Float64Array(N),
      dy = new Float64Array(N);
    const frame = new Float32Array(N * stride);
    for (let i = 0; i < N; i++) {
      const [u, v] = directions[i];
      const ex = (dx[i] = u * cos - v * sin),
        ey = (dy[i] = u * sin + v * cos);
      const tx = ex > 1e-7 ? (width - x) / ex : ex < -1e-7 ? -x / ex : Infinity;
      const ty =
        ey > 1e-7 ? (height - y) / ey : ey < -1e-7 ? -y / ey : Infinity;
      depth[i] = Math.min(tx, ty, range);
    }
    for (const p of surfaces) {
      const rx = p.x - x,
        ry = p.y - y,
        rr = rx * rx + ry * ry;
      if (!(p.radius > 0) || rr > (range + p.radius) ** 2) continue;
      const r = Math.sqrt(rr);
      const center = (Math.atan2(ry, rx) - heading) / step;
      const halfAngle =
        r === 0 ? N / 2 : Math.asin(Math.min(1, p.radius / r)) / step;
      // Surface rasterization. Nearest physical intersection wins independently
      // for every ray. Only coincident centers allow a hit from behind.
      for (
        let j = Math.ceil(center - halfAngle);
        j <= center + halfAngle;
        j++
      ) {
        const i = ((j % N) + N) % N;
        const along = rx * dx[i] + ry * dy[i],
          side = rx * dy[i] - ry * dx[i];
        const t = Math.max(
          0,
          along - Math.sqrt(Math.max(0, p.radius * p.radius - side * side)),
        );
        if (t < depth[i]) {
          depth[i] = t;
          hits[i] = p;
        }
      }
    }
    for (let i = 0; i < N; i++) {
      const p = hits[i],
        ex = dx[i],
        ey = dy[i],
        edge = !p && depth[i] < range;
      const rgb = p ? p.rgb : edge ? wall : dark;
      const rx = (p?.vx || 0) - vx,
        ry = (p?.vy || 0) - vy;
      const j = i * stride;
      frame[j] = 1 - depth[i] / range;
      frame[j + 1] = rgb[0] * light;
      frame[j + 2] = rgb[1] * light;
      frame[j + 3] = rgb[2] * light;
      frame[j + 4] = edge || p ? bound(-(rx * ex + ry * ey) * 7) : 0;
      frame[j + 5] = edge || p ? bound((ry * ex - rx * ey) * 7) : 0;
      frame[j + 6] = p?.hardness ?? Number(edge);
      frame[j + 7] = p?.glow ?? 0;
      frame[j + 8] = light;
      frame[j + 9] = Math.tanh(16 * sample(x + 0.17 * ex, y + 0.17 * ey));
      frame[j + 10] = (p || edge) && depth[i] <= bodyRadius ? 1 : 0;
      frame[j + 11] = bound((vx * ex + vy * ey) * 11);
    }
    return { x, y, heading, range, frame, depth, dx, dy };
  }
  // Directional bottleneck. Every ray uses the same encoder. Rotate the body
  // and the projected features rotate with it. Keep the signed components so
  // selection can learn attraction, repulsion, imitation or neither.
  function project(field, weights) {
    const features = new Float64Array(32),
      b = weights["0.bias"],
      w = weights["0.weight"];
    const { frame, dx, dy } = field;
    for (let i = 0; i < N; i++) {
      const j = i * stride;
      for (let k = 0; k < 8; k++) {
        const row = w[k];
        let v = b[k];
        for (let l = 0; l < stride; l++) v += row[l] * frame[j + l];
        v = Math.tanh(v);
        features[2 * k] += (v * dx[i]) / N;
        features[2 * k + 1] += (v * dy[i]) / N;
        // Higher resolution for near-field motion. Reuse encoder for both ranges.
        const close = v * frame[j];
        features[16 + 2 * k] += (close * dx[i]) / N;
        features[17 + 2 * k] += (close * dy[i]) / N;
      }
    }
    return features;
  }
  function command(features, genes) {
    let x = 0,
      y = 0;
    for (let k = 0; k < genes.length; k++) {
      x += genes[k] * features[k * 2];
      y += genes[k] * features[k * 2 + 1];
    }
    return [x, y];
  }
  return { scan, channels, N, stride, project, command };
})();
if (typeof module !== "undefined") module.exports = Senses;
