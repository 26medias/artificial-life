// Host-side optics and swept contacts. A scene can include any circular
// surface. An object with six zero bands blocks light while remaining dark.
"use strict";
const SurfaceEye = (() => {
  const wrap = (x, side) => x - side * Math.floor(x / side);
  const delta = (x, side) => (side ? x - side * Math.round(x / side) : x);
  function validPosition(p) {
    if (!Number.isFinite(p.x) || !Number.isFinite(p.y))
      throw new Error("Expected a finite position");
  }
  function sense(
    subject,
    objects,
    axes,
    { side = 0, reach = 2.2, depths = null, sources = null } = {},
  ) {
    if (
      !Number.isFinite(reach) ||
      reach <= 0 ||
      !Number.isFinite(side) ||
      side < 0 ||
      axes.length !== 128
    )
      throw new Error("Use a positive reach and 64 pairs of ray directions");
    validPosition(subject);
    // Optional observer trace of the surfaces that contributed light.
    // Never append this information to the animal's sensory image.
    if (sources) {
      if (!Array.isArray(sources) || sources.length !== 64)
        throw Error("Use 64 observer slots");
      sources.fill(null);
    }
    const image = new Float32Array(384);
    const range = new Float64Array(64).fill(reach);
    for (const p of objects) {
      if (p === subject || p.active === false) continue;
      validPosition(p);
      if (
        !Number.isFinite(p.r) ||
        p.r <= 0 ||
        (side && reach + p.r >= side / 2) ||
        p.material.length !== 6
      )
        throw new Error(
          "Invalid optical surface or insufficient periodic extent",
        );
      const dx = delta(p.x - subject.x, side),
        dy = delta(p.y - subject.y, side);
      const d2 = dx * dx + dy * dy;
      if (d2 >= (reach + p.r) ** 2) continue;
      const c = d2 - p.r * p.r;
      for (let i = 0; i < 64; i++) {
        const along = axes[2 * i] * dx + axes[2 * i + 1] * dy;
        if (along < 0) continue;
        const det = along * along - c;
        if (det < 0) continue;
        const depth = Math.max(0, along - Math.sqrt(det));
        if (depth < range[i]) {
          range[i] = depth;
          if (sources) sources[i] = p;
          image.set(p.material, 6 * i);
        }
      }
    }
    if (depths) {
      if (depths.length !== 64) throw new Error("Use 64 observer distances");
      for (let i = 0; i < 64; i++) depths[i] = range[i];
    }
    return image;
  }

  // Both velocities are displacements during the same tick. Endpoints alone
  // can miss a fast visitor that crosses a small body.
  function entry(a, b, side = 0) {
    const x = delta(b.x - a.x, side),
      y = delta(b.y - a.y, side);
    const vx = b.vx - a.vx,
      vy = b.vy - a.vy;
    const radius = a.r + b.r,
      c = x * x + y * y - radius * radius;
    const speed2 = vx * vx + vy * vy;
    if (
      !Number.isFinite(c + speed2) ||
      radius <= 0 ||
      (side && Math.sqrt(speed2) + radius >= side / 2)
    )
      throw new Error("Invalid swept contact or ambiguous periodic image");
    if (c <= 0) return 0;
    const approach = -(x * vx + y * vy);
    if (approach <= 0) return Infinity;
    const det = approach * approach - speed2 * c;
    if (det < 0) return Infinity;
    const t = c / (approach + Math.sqrt(det));
    return t <= 1 ? t : Infinity;
  }
  return { sense, entry, wrap, delta };
})();
if (typeof module !== "undefined") module.exports = SurfaceEye;
