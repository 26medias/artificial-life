// Portrait of a feeding body. The observer can see remaining food at each
// tip. The feeding policy receives local material measurements and reserves.
"use strict";
const FeederArt = (() => {
  const tau = Math.PI * 2;
  function circle(c, x, y, r, fill, edge, width = 1) {
    c.beginPath();
    c.arc(x, y, r, 0, tau);
    if (fill) {
      c.fillStyle = fill;
      c.fill();
    }
    if (edge) {
      c.lineWidth = width;
      c.strokeStyle = edge;
      c.stroke();
    }
  }
  function glow(c, x, y, r, ink) {
    const g = c.createRadialGradient(x, y, 0, x, y, r);
    g.addColorStop(0, ink);
    g.addColorStop(1, "#06283900");
    circle(c, x, y, r, g);
  }
  function branch(c, active, phase, base, radius, size) {
    const opening = active ? 0.78 : 0;
    c.save();
    c.scale(radius / 92, size);
    const g = c.createLinearGradient(7, 3, 88, -4);
    g.addColorStop(0, "#28588b");
    g.addColorStop(0.6, base);
    g.addColorStop(1, active ? "#fff3b0" : "#ace6e5");
    c.beginPath();
    c.moveTo(8, -12);
    c.bezierCurveTo(52, -35, 62, -6, 91, -17);
    c.lineTo(91, 17);
    c.bezierCurveTo(59, 6, 52, 34, 8, 12);
    c.fillStyle = g;
    c.strokeStyle = "#b6f8ee";
    c.lineWidth = 1.1;
    c.fill();
    c.stroke();
    for (const s of [-1, 1]) {
      c.save();
      c.scale(1, s);
      c.beginPath();
      c.moveTo(15, 12);
      c.bezierCurveTo(35, 18, 49, 10, 81, 7);
      c.lineWidth = 1.6;
      c.strokeStyle = "#24396066";
      c.stroke();
      for (let j = 0; j < 6; j++) {
        const x = 28 + j * 8;
        const y = 16 - 5 * Math.sin(0.51 * j - 0.9);
        c.save();
        c.translate(x, y);
        c.rotate(0.33 * Math.sin(phase + j * 0.7));
        c.beginPath();
        c.moveTo(-4, -2);
        c.quadraticCurveTo(-5, 6, 7, 10);
        c.quadraticCurveTo(10, 5, 4, -4);
        c.fillStyle = "#aafbf18f";
        c.fill();
        c.strokeStyle = "#d4ffed9a";
        c.lineWidth = 1;
        c.stroke();
        c.restore();
      }
      c.restore();
    }
    c.beginPath();
    c.moveTo(6, 0);
    c.lineTo(90, 0);
    c.strokeStyle = active ? "#fffad3" : "#2c426585";
    c.lineWidth = 3.5;
    c.stroke();
    c.restore();
    c.save();
    c.translate(radius, 0);
    c.scale(size, size);
    c.rotate(phase * 0.09);
    for (let i = 0; i < 12; i++) {
      c.rotate(tau / 12);
      c.save();
      c.translate(14 + 7 * opening, 0);
      c.beginPath();
      c.moveTo(-5, 0);
      c.bezierCurveTo(3, -11, 15, -6, 17, 0);
      c.bezierCurveTo(14, 8, 4, 11, -5, 0);
      c.fillStyle = active ? "#fdf4af" : base;
      c.fill();
      c.strokeStyle = active ? "#fffdec" : "#a5e8e2";
      c.lineWidth = 1.45;
      c.stroke();
      c.restore();
    }
    circle(
      c,
      0,
      0,
      22 + 5 * opening,
      "#102f49",
      active ? "#ffe178" : "#cefcfa",
      active ? 4 : 1.7,
    );
    c.restore();
  }
  function body(
    c,
    {
      opening,
      angle,
      energy,
      food,
      time = 0,
      base = "#48b8a9",
      labels = true,
      dead = false,
      arms,
      compact = false,
      core = 1,
    },
  ) {
    c.save();
    c.lineJoin = "round";
    c.lineCap = "round";
    if (dead) c.globalAlpha = 0.26;
    for (let j = 0; j < (arms?.length ?? 4); j++) {
      const arm = arms?.[j];
      const a = arm?.angle ?? angle + (j * tau) / 4;
      const radius = arm?.radius ?? 92,
        size = arm?.size ?? 1;
      const x = radius * Math.cos(a),
        y = radius * Math.sin(a);
      const active = opening === j + 1;
      if (active) glow(c, x, y, 86 * size, "#fff5a9df");
      c.save();
      c.rotate(a);
      branch(c, active, time * 3 + j * 1.9, arm?.color ?? base, radius, size);
      c.restore();
      if (!labels) continue;
      c.font = "bold " + 26 * size + "px 'DM Sans',sans-serif";
      c.textAlign = "center";
      c.textBaseline = "middle";
      c.fillStyle = active ? "#ffe989" : "#eaffef";
      c.fillText(arm?.label ?? String(j + 1), x, y + 1.25);
      if (!food) continue;
      // Every yellow segment represents one unit. The last may be partial.
      for (let k = 0; k < 5; k++) {
        const dots = compact ? Math.min(1.08, size * 1.04) : 1;
        const distance = radius + 48 * dots;
        const phi = a + (k - 2) * (compact ? (17.5 * dots) / distance : 0.29);
        const u = distance * Math.cos(phi),
          v = distance * Math.sin(phi);
        const portion = Math.min(1, Math.max(0, food[j] - k));
        circle(c, u, v, 8 * dots, "#0b303d", "#92c4b4", 1.4);
        if (portion)
          circle(c, u, v, 7.3 * dots * Math.sqrt(portion), "#ffdc67");
      }
    }
    c.scale(core, core);
    const g = c.createRadialGradient(-9, -8, 2, -1, 1, 35);
    g.addColorStop(0, "#f0fff3");
    g.addColorStop(0.39, base);
    g.addColorStop(1, "#113967");
    circle(c, 0, 0, 31, g, "#bbffec", 1.8);
    for (let j = 0; j < 18; j++) {
      const a = (j * tau) / 18 + 0.09 * time;
      circle(c, 22 * Math.cos(a), 22 * Math.sin(a), 1.7, "#defcf3a1");
    }
    circle(c, 0, 0, 16, "#0c354c", base, 1);
    c.lineWidth = 3.8;
    c.beginPath();
    c.arc(
      0,
      0,
      12,
      -tau / 4,
      -tau / 4 + tau * Math.max(0, Math.min(1, energy / 12)),
    );
    c.strokeStyle = energy <= 2 ? "#ff8b7c" : "#ccffab";
    c.stroke();
    circle(c, 0, 0, 4.4, "#c5ecf7");
    c.restore();
  }
  function portrait(c, w, h, reading) {
    c.save();
    const bg = c.createLinearGradient(0, 0, w * 0.45, h);
    bg.addColorStop(0, "#082a34");
    bg.addColorStop(0.67, "#10354b");
    bg.addColorStop(1, "#102630");
    c.fillStyle = bg;
    c.fillRect(0, 0, w, h);
    for (let i = 0; i < 108; i++) {
      const x = (w * (((i * 73) % 109) + 0.31)) / 109,
        y = (h * (((i * 67) % 107) + 0.07)) / 107;
      circle(c, x, y, 0.5 + (i % 6) * 0.21, "#b7ffde35");
    }
    c.translate(w / 2, h / 2);
    const scale = Math.min(w, h) / 315;
    c.scale(scale, scale);
    glow(c, 0, 0, 175, "#4ca0c183");
    body(c, reading);
    if (reading.dead) {
      c.font = "bold 29px 'DM Sans',sans-serif";
      c.fillStyle = "#0b2733ee";
      c.beginPath();
      c.roundRect(-122, -27, 244, 54, 27);
      c.fill();
      c.fillStyle = "#fff7d5";
      c.textAlign = "center";
      c.textBaseline = "middle";
      c.fillText("Out of energy", 0, 1);
    }
    c.restore();
  }
  return { portrait, body };
})();
