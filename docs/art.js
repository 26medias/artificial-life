function canvas(el) {
  const scale = Math.min(devicePixelRatio, 2),
    w = el.clientWidth,
    h = el.clientHeight;
  if (
    el.width !== Math.round(w * scale) ||
    el.height !== Math.round(h * scale)
  ) {
    el.width = Math.round(w * scale);
    el.height = Math.round(h * scale);
  }
  const ctx = el.getContext("2d");
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  return [ctx, w, h];
}
function oval(ctx, x, y, rx, ry, fill, rot = 0) {
  ctx.fillStyle = fill;
  ctx.beginPath();
  ctx.ellipse(x, y, rx, ry, rot, 0, tau);
  ctx.fill();
}
function habitat(w, h) {
  const bg = document.createElement("canvas");
  bg.width = w * 2;
  bg.height = h * 2;
  const c = bg.getContext("2d");
  c.scale(2, 2);
  let seed = 4;
  const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const g = c.createRadialGradient(
    0.48 * w,
    0.54 * h,
    0,
    0.5 * w,
    0.5 * h,
    0.62 * w,
  );
  g.addColorStop(0, "#225753");
  g.addColorStop(1, "#0a282b");
  c.fillStyle = g;
  c.fillRect(0, 0, w, h);
  for (let i = 0; i < 800; i++) {
    const x = rand() * w,
      y = rand() * h;
    oval(c, x, y, rand() * 1.6, rand() * 1.6, "#c8fff32b");
  }
  for (let i = 0; i < 15; i++) {
    c.beginPath();
    c.strokeStyle = "#b5e8ca0b";
    c.lineWidth = 1.4;
    for (let a = 0; a <= tau + 0.02; a += 0.02) {
      const r =
        50 +
        i * 36 +
        22 * Math.cos(3 * a + i * 0.23) +
        10 * Math.sin(7 * a + i * 0.18);
      c.lineTo(0.28 * w + Math.cos(a) * r, 0.15 * h + Math.sin(a) * r * 0.72);
    }
    c.stroke();
  }
  for (let i = 0; i < 130; i++) {
    const side = i % 4,
      p = rand(),
      q = rand() ** 2 * 65;
    const x = side === 0 ? q : side === 1 ? w - q : w * p,
      y = side === 2 ? q : side === 3 ? h - q : h * p;
    const r = rand() * 14 + 4;
    oval(c, x, y + 4, r, r * 0.81, "#0b202577");
    oval(c, x, y, r, r * 0.81, ["#1c4141", "#254b48", "#143538"][i % 3]);
    if (i % 3) continue;
    for (let j = 0; j < 9; j++) {
      const a = rand() * tau,
        l = 10 + rand() * 24;
      c.save();
      c.translate(x, y);
      c.rotate(a);
      oval(
        c,
        l * 0.65,
        0,
        l * 0.65,
        l * 0.21,
        ["#226055", "#317461", "#1a544e", "#377758"][j % 4],
      );
      oval(c, l * 0.54, 0, l * 0.54, 0.7, "#91c58a57");
      c.restore();
    }
  }
  return bg;
}
function animal(c, x, y, a, prey, color, t, scale) {
  c.save();
  c.translate(x, y);
  c.rotate(a);
  c.scale(scale, scale);
  c.shadowColor = "#061c27aa";
  c.shadowBlur = 9;
  c.shadowOffsetY = 5;
  const wiggle = Math.sin(t * 3);
  for (let i = 6; i > 0; i--) {
    const r = 10 - i * 1.23;
    oval(c, -11 - i * 4, wiggle * i * i * 0.21, r + 1, r, color);
  }
  c.shadowBlur = 0;
  c.shadowOffsetY = 0;
  for (const side of [-1, 1]) {
    oval(c, -5, side * 12, 10, 4.7, color, side * (-0.67 + 0.15 * wiggle));
    oval(c, -5, side * 12, 9, 3, "#102c3155", side * (-0.67 + 0.15 * wiggle));
    c.beginPath();
    c.moveTo(6, side * 5);
    c.quadraticCurveTo(13, side * 16, 21, side * (12 + wiggle));
    c.strokeStyle = color;
    c.lineWidth = 1.3;
    c.stroke();
    oval(c, 21, side * (12 + wiggle), 1.9, 1.9, color);
  }
  oval(c, 0, 0, 18, 12.5, color);
  oval(c, -4, -2, 10, 7, "#ffffff40");
  for (let i = 0; i < 3; i++) oval(c, -5 - i * 4, 0, 1.25, 5 - i, "#12403655");
  for (const side of [-1, 1]) {
    oval(c, 10, side * 6, 5, 5, "#fffce3");
    oval(c, 11, side * 6, 3.3, 3.5, "#102429");
    oval(c, 12, side * 6 - 1, 1.2, 1.2, "white");
  }
  if (prey) oval(c, 1, 0, 2, 2, "#efffd0");
  c.restore();
}
