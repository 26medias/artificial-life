// Reproducible geometric training scenes independent of any survival policy.
const fs = require("node:fs");
const sensors = require("../adapters/panorama.cjs");
let seed = 735;
function u() {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  return seed / 2 ** 32;
}
function make(n) {
  const buf = new Float32Array(n * sensors.N * sensors.stride);
  for (let i = 0; i < n; i++) {
    const x = u() * 4,
      y = u() * 4;
    const surfaces = Array.from({ length: 18 }, () => {
      const hard = u() < 0.25,
        still = hard || u() < 0.3;
      return {
        x: u() * 4,
        y: u() * 4,
        vx: still ? 0 : 0.15 * (u() - 0.5),
        vy: still ? 0 : 0.15 * (u() - 0.5),
        rgb: [u(), u(), u()],
        radius: hard ? 0.12 + u() * 0.26 : 0.06 + u() * 0.09,
        hardness: hard ? 1 : 0,
        glow: !hard && still ? u() : 0,
      };
    });
    const amp = u() ** 4,
      angle = u() * 6.283;
    const sample = (a, b) =>
      amp *
      Math.max(
        0,
        0.07 + 0.22 * ((a - x) * Math.cos(angle) + (b - y) * Math.sin(angle)),
      );
    const p = sensors.scan(
      {
        x,
        y,
        vx: 0.14 * (u() - 0.5),
        vy: 0.14 * (u() - 0.5),
        heading: u() * 6.28,
        range: 0.65 + 1.3 * u(),
        light: 0.35 + 0.65 * u(),
      },
      { width: 4, height: 4, surfaces, sample },
    );
    buf.set(p.frame, i * sensors.N * sensors.stride);
  }
  return buf;
}
fs.mkdirSync("runs", { recursive: true });
fs.writeFileSync("runs/rays.bin", make(6000));
