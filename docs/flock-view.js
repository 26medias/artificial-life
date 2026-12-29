// A camera on a periodic plane. Wrap trails along the same short displacement
// as a swimmer, so crossing the edge never draws a line across the whole pond.
"use strict";
const FlockView = (() => {
  const F = FlockWorld;
  const { trail, dot, swimmer, halo } = Encounter;
  const tau = Math.PI * 2;
  const wrapEdge = (x, side) => F.wrap(x + side / 2, side) - side / 2;
  function capture(s) {
    const floor = [];
    for (let i = 0; i < s.access.length; i++)
      if (s.access[i] > 0.055) floor.push([i, s.access[i] * s.stock[i]]);
    return {
      animals: s.animals.map((a) => ({ ...a })),
      hunter: s.hunter ? { ...s.hunter } : null,
      tick: s.tick,
      latest: s.latest,
      floor,
      side: s.asset.arena.side,
      cells: s.asset.ground.cells,
    };
  }
  function tween(a, b, f, side) {
    if (!a || !b || !a.alive || f === 1) return b;
    return {
      ...b,
      x: a.x + f * F.delta(b.x - a.x, side),
      y: a.y + f * F.delta(b.y - a.y, side),
      angle: a.angle + f * wrapEdge(b.angle - a.angle, tau),
    };
  }
  function paint(
    canvas,
    book,
    time,
    { eye = null, pointer = null, compact = false } = {},
  ) {
    const w = canvas.clientWidth;
    if (w <= 0 || !book.length) return;
    const dpr = Math.max(1.5, Math.min(3, devicePixelRatio));
    const pixels = Math.round(w * dpr);
    if (canvas.width !== pixels || canvas.height !== pixels) {
      canvas.width = canvas.height = pixels;
    }
    const c = canvas.getContext("2d"),
      scale = pixels / w;
    c.setTransform(scale, 0, 0, scale, 0, 0);
    c.clearRect(0, 0, w, w);
    c.lineJoin = "round";
    c.lineCap = "round";
    const index = Math.min(book.length - 1, Math.ceil(time)),
      s = book[index],
      prev = book[index - 1];
    const f = Math.min(1, 1 - (index - time));
    const { side } = s,
      zoom = eye ? 1.32 : 1,
      unit = (w * zoom) / side;
    const bodies = s.animals.map((b, i) => tween(prev?.animals[i], b, f, side));
    const hunter = tween(prev?.hunter, s.hunter, f, side);
    const focus = eye ? bodies[0] : { x: side / 2, y: side / 2 };
    const tick = (prev?.tick ?? s.tick) + f * (s.tick - (prev?.tick ?? s.tick)),
      t = tick / 11;
    const screen = (x, y) => [
      w / 2 + unit * wrapEdge(x - focus.x, side),
      w / 2 + unit * wrapEdge(y - focus.y, side),
    ];
    const near = (b) => screen(b.x, b.y);
    function atEdges(x, y, margin, draw) {
      draw(x, y);
      const dx = x < margin ? w * zoom : x > w - margin ? -w * zoom : 0;
      const dy = y < margin ? w * zoom : y > w - margin ? -w * zoom : 0;
      if (dx) draw(x + dx, y);
      if (dy) draw(x, y + dy);
      if (dx && dy) draw(x + dx, y + dy);
    }
    for (const [id, access] of s.floor) {
      const n = s.cells,
        dx = Math.floor(id / n),
        dy = id % n;
      const [x, y] = screen(((dx + 0.5) * side) / n, ((dy + 0.5) * side) / n);
      const r = (unit * side) / n;
      if (x < -r || x > w + r || y < -r || y > w + r) continue;
      c.globalAlpha = Math.min(0.53, access * 0.98);
      dot(c, x, y, r * 0.38, "#ecfcad6e");
      for (let i = 0; i < 3; i++) {
        const a = (i * tau) / 3 + id * 0.54;
        dot(
          c,
          x + r * 0.19 * Math.cos(a),
          y + r * 0.19 * Math.sin(a),
          r * 0.053,
          "#ffef96",
        );
      }
    }
    c.globalAlpha = 1;
    function wake(b, i) {
      const [x, y] = near(b),
        length = compact ? 8 : 14;
      let px = x,
        py = y,
        last = b;
      const color = i < 0 ? "#ffab90" : i % 3 === 1 ? "#c8ebff" : "#ffefbb";
      const stop = Math.max(0, index - length);
      for (let k = index - 1; k >= stop; k--) {
        const from = i < 0 ? book[k].hunter : book[k].animals[i];
        if (!from || !from.alive) break;
        const u = px + F.delta(from.x - last.x, side) * unit,
          v = py + F.delta(from.y - last.y, side) * unit;
        const alpha = 1 - (index - 1 - k) / length;
        c.globalAlpha = alpha * (eye ? 0.23 : 0.58);
        atEdges(px, py, unit * 0.16, (a, d) =>
          trail(
            c,
            [
              [a, d],
              [a + u - px, d + v - py],
            ],
            color,
            Math.max(0.6, alpha * w * 0.006),
            [],
          ),
        );
        last = from;
        px = u;
        py = v;
      }
      c.globalAlpha = 1;
    }
    for (let i = 0; i < bodies.length; i++)
      if (bodies[i].alive) wake(bodies[i], i);
    if (hunter) wake(hunter, -1);
    if (eye) {
      const cx = w / 2,
        cy = w / 2;
      dot(c, cx, cy, w * 0.5, "#002f2d7d");
      for (const ray of eye.eye) {
        const a = bodies[0].angle + Math.atan2(ray.v, ray.u);
        const dist = unit * eye.reach * (1 - ray.near);
        const u = cx + dist * Math.cos(a),
          v = cy + dist * Math.sin(a);
        const col = ray.light > 0.5 ? "#ff9478" : "#fff6ac";
        trail(
          c,
          [
            [cx, cy],
            [u, v],
          ],
          ray.present ? col : "#b7fff936",
          ray.present ? 2.2 : 1.35,
          ray.present ? [] : [4, 6],
        );
        if (ray.present) dot(c, u, v, 2.6, col);
      }
    }
    const bodyRadius = unit * 0.084;
    function draw(b, i) {
      if (!b.alive) return;
      const [x, y] = near(b);
      const stroke = tick * 0.68 + i * 3.8;
      atEdges(x, y, bodyRadius * 2.7, (u, v) => {
        const hit = tick - b.hit >= 0 && tick - b.hit < 5;
        if (hit) {
          const ratio = (tick - b.hit) / 5;
          halo(c, u, v, bodyRadius * 2.2, "247,72,34", 0.8);
          dot(
            c,
            u,
            v,
            bodyRadius * (1.2 + ratio),
            null,
            "#ff9674",
            3 * (1 - ratio),
          );
        }
        if (i === 0 && eye)
          dot(c, u, v, bodyRadius * 1.32, null, "#fff8de", 1.9);
        swimmer(c, 1 + ((i * 11) % 3), u, v, b.angle, bodyRadius, t, {
          stroke,
          effort: 0.82,
          hurt: hit,
        });
      });
    }
    for (let i = bodies.length - 1; i >= 0; i--) draw(bodies[i], i);
    if (hunter) {
      const [x, y] = near(hunter);
      atEdges(x, y, bodyRadius * 3, (u, v) => {
        halo(c, u, v, bodyRadius * 2.4, "239,60,40", 0.6);
        c.save();
        c.translate(u, v);
        const k = (bodyRadius * 1.63) / 25;
        c.scale(k, k);
        PondArt.biter(c, hunter.angle, t, 1);
        c.restore();
      });
    }
    if (pointer) {
      const x = pointer[0] * w,
        y = pointer[1] * w;
      dot(c, x, y, w * 0.042, "#ff8d6444", "#ffdbb8", 2.5);
      dot(c, x, y, 2.5, "#ffe9c8");
    }
  }
  return { capture, paint };
})();
