// A body and a float with circular boundaries. The positions, radii and
// illuminated bearings come from Eye. All embellishments are viewer-only.
"use strict";
const MotionView = (() => {
  const { dot, tau, halo, trail, tag } = Encounter;
  const percent = (p) => (100 * p).toFixed(1) + "%";
  const bands = (row) => row.map((q) => q.bands);
  function gradient(c, ...colors) {
    const g = c.createRadialGradient(-12, -14, 1, 0, 0, 32);
    colors.forEach((a, n) => g.addColorStop(n / (colors.length - 1), a));
    return g;
  }
  function ellipse(c, x, y, w, h, angle, fill) {
    c.fillStyle = fill;
    c.beginPath();
    c.ellipse(x, y, w, h, angle, 0, tau);
    c.fill();
  }
  function observer(c, x, y, r, t, hit = false) {
    c.save();
    c.translate(x, y);
    c.scale(r / 32, r / 32);
    halo(c, 0, 0, 65, "129,253,223", 0.22);
    dot(c, 0, 5, 33, "#071e2472");
    dot(
      c,
      0,
      0,
      31,
      gradient(c, "#efffe2", "#a8f3b2", "#39caa4", "#217985"),
      "#e4ffc9",
      2,
    );
    for (let i = -2; i <= 2; i++) {
      let a = i * 0.48;
      dot(c, -Math.cos(a) * 22, Math.sin(a) * 22, 2.1 + (i % 2), "#fbffe998");
    }
    const blink = t % 3.4 > 3.26 || hit;
    for (const side of [-1, 1]) {
      const b = side * 12.4;
      ellipse(c, 6, b * 1.44, 4, 6, side * 0.35, "#ffa683aa");
      if (blink) {
        c.beginPath();
        c.moveTo(8, b - 6);
        c.quadraticCurveTo(1, b, 8, b + 6);
        c.strokeStyle = "#193145";
        c.lineWidth = 3;
        c.stroke();
      } else {
        dot(c, 8, b, 9.1, "#f7fff5");
        dot(c, 10, b, 7.8, "#17293b");
        dot(c, 12, b - 2, 2.9, "white");
        dot(c, 8, b + 3, 0.95, "#bfddff");
      }
    }
    if (hit) dot(c, 19, 0, 3, "#182438");
    else
      trail(
        c,
        [
          [19, -4],
          [21, -2],
          [21, 2],
          [19, 4],
        ],
        "#13333d",
        2.1,
        [],
      );
    c.restore();
  }
  function float(c, x, y, r, t) {
    c.save();
    c.translate(x, y);
    c.scale(r / 32, r / 32);
    halo(c, 0, 0, 63, "247,211,75", 0.28);
    dot(c, 0, 6, 32, "#0a1b2361");
    c.rotate(t * 0.38 + 0.3);
    dot(
      c,
      0,
      0,
      31,
      gradient(c, "#fff0a3", "#ffc14c", "#ff9034", "#cb502d"),
      "#ffe5a7",
      2,
    );
    for (let i = 0; i < 4; i++) {
      c.beginPath();
      c.arc(0, 0, 30, -0.25, 0.25);
      c.arc(0, 0, 10, 0.35, -0.35, true);
      c.closePath();
      c.fillStyle = "#fff9d3";
      c.fill();
      c.rotate(Math.PI / 2);
    }
    dot(c, 0, 0, 11, "#cc5e23", "#fff7c5", 1.5);
    dot(c, -1, -1, 8, gradient(c, "#ffef94", "#ffa23d"));
    ellipse(c, -3, -4, 2.5, 1.7, -0.45, "#fff7c5");
    c.restore();
  }
  function text(
    c,
    x,
    y,
    label,
    color = "#fffde4",
    size = 18,
    weight = 670,
    align = "center",
  ) {
    c.fillStyle = color;
    c.textAlign = align;
    c.textBaseline = "middle";
    c.font = weight + " " + size + "px 'DM Sans',sans-serif";
    c.fillText(label, x, y);
  }
  function box(c, x, y, w, h, r, fill, line) {
    c.beginPath();
    c.roundRect(x, y, w, h, r);
    c.fillStyle = fill;
    c.fill();
    if (line) {
      c.strokeStyle = line;
      c.lineWidth = 1.5;
      c.stroke();
    }
  }
  // A crop of the real ray array, centered on the path's starting direction.
  // The inspector below shows the complete ring and the six bands per ray.
  function glints(c, x, y, w, h, frame, start, n, lit = "#ffc35e") {
    const d = w / n;
    for (let i = 0; i < n; i++) {
      const r = frame?.[Eye.wrap(start + i, frame.length)];
      const on = r?.which === 0;
      box(
        c,
        x - w / 2 + i * d + 1,
        y - h / 2,
        d - 2,
        h,
        Math.min(h * 0.17, 4),
        on ? lit : frame ? "#6b9e96a8" : "#84c5b730",
      );
    }
  }
  function flash(c, x, y, r) {
    for (const i of [-1, 1]) {
      trail(
        c,
        [
          [x - 8, y + i * (r + 12)],
          [x, y + i * (r + 4)],
          [x + 8, y + i * (r + 12)],
        ],
        "#ffec80",
        3,
        [],
      );
    }
  }
  function rays(c, x, y, frame, orientation, scale, offset = [0, 0]) {
    for (let i = 0; i < frame.length; i++) {
      const q = frame[i];
      if (q.which < 0) continue;
      const a = orientation - (i * tau) / frame.length;
      const at = [
        x + offset[0] + Math.cos(a) * q.length * scale,
        y + offset[1] + Math.sin(a) * q.length * scale,
      ];
      trail(c, [[x + offset[0], y + offset[1]], at], "#ffde8999", 2, []);
      dot(c, ...at, 2.5, "#fbffae");
    }
  }
  return {
    percent,
    bands,
    observer,
    float,
    text,
    box,
    glints,
    flash,
    rays,
    tag,
  };
})();
