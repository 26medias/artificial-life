// One renderer for the decision in the live pond and the illustrated guide.
"use strict";
const SightArt = (() => {
  const S = PondSight,
    W = PondWorld,
    A = PondArt;
  const pi = Math.PI,
    clamp = (n, a, b) => Math.min(b, Math.max(n, a));
  const color = {
    fruit: "#c7fb77",
    hunter: "#ff8d74",
    body: "#78e5fc",
    light: "#ffdc68",
  };
  function layout(canvas) {
    const width = canvas.clientWidth,
      height = canvas.clientHeight;
    const k = width / W.width;
    return { width, height, k, x: (p) => p.x * k, y: (p) => p.y * k };
  }
  function paint(
    canvas,
    world,
    result,
    { scene, offset = 0, missing = false, names, label } = {},
  ) {
    const position = (i) => S.position(scene.start.bodies[0], scene.bearing, i);
    const { width, height, k, x, y } = layout(canvas);
    if (!width || !height) return;
    const ratio = clamp(devicePixelRatio || 1, 1.6, 3);
    const w = Math.round(width * ratio),
      h = Math.round(height * ratio);
    if (w !== canvas.width || h !== canvas.height) {
      canvas.width = w;
      canvas.height = h;
    }
    const c = canvas.getContext("2d");
    c.setTransform(w / width, 0, 0, h / height, 0, 0);
    c.clearRect(0, 0, width, height);
    c.fillStyle = "#072f303e";
    c.fillRect(0, 0, width, height);
    c.lineCap = "round";
    c.lineJoin = "round";
    const demo = !!scene,
      r = result,
      b = r.body,
      shown = missing ? r.without : r.view;
    const center = [x(b), y(b)],
      factor = clamp(width / 615, 0.64, 1.1),
      scale = demo
        ? clamp(width / 780, 0.49, 0.95)
        : clamp(width / 730, 0.57, 1.14);
    const ring = demo ? 44 * factor : 41 * factor;
    const radial = (a, d) => [
      center[0] + Math.cos(a) * d,
      center[1] + Math.sin(a) * d,
    ];
    function segment(from, to, stroke, size = 2) {
      c.beginPath();
      c.moveTo(...from);
      c.lineTo(...to);
      c.strokeStyle = stroke;
      c.lineWidth = size;
      c.stroke();
    }
    function labelAt(p, text, shift, background = "#fffbea") {
      const size = clamp(width * 0.0224, 10, 15);
      c.font = "bold " + size + "px 'DM Sans',sans-serif";
      c.textAlign = "center";
      c.textBaseline = "middle";
      const box = c.measureText(text).width + 16,
        bh = size + 9;
      const px = clamp(x(p), box / 2 + 4, width - box / 2 - 4);
      const py = clamp(y(p) + shift, bh / 2 + 4, height - bh / 2 - 4);
      c.beginPath();
      c.roundRect(px - box / 2, py - bh / 2, box, bh, bh / 2);
      c.fillStyle = background;
      c.fill();
      c.fillStyle = "#113833";
      c.fillText(text, px, py + 0.6);
    }
    const m = new Map(r.surfaces.map((s) => [s.p, s]));
    if (demo) {
      c.save();
      c.setLineDash([2, 6]);
      c.strokeStyle = "#abf4ffb5";
      c.lineWidth = 2;
      c.beginPath();
      c.arc(...center, 1.4 * k, scene.bearing, scene.bearing + (12 * pi) / 32);
      c.stroke();
      c.setLineDash([]);
      for (const j of [0, 4, 12]) {
        const p = position(j);
        c.beginPath();
        c.arc(x(p), y(p), 4.5 * factor, 0, 2 * pi);
        c.lineWidth = 1.6;
        c.strokeStyle = "#d0f6ff";
        c.stroke();
        c.fillStyle = "#107b83";
        c.fill();
      }
      c.restore();
    }
    // Each segment is an eye direction. End beams at the radial distance
    // of the sampling surface. There can be three sub-rays per direction.
    for (const ray of shown.rays) {
      const item = m.get(ray.source),
        a = ray.angle;
      const tone = item && ray.lit ? color[item.kind] : null;
      if (tone) {
        const distance = k * W.distance(b, item.p);
        if (distance > ring + 5)
          segment(
            radial(a, ring + 3),
            radial(a, distance),
            tone + "bd",
            2 * factor,
          );
      }
      const size = tone ? 10 * factor : 4 * factor;
      segment(
        radial(a, ring - size),
        radial(a, ring),
        tone || "#d4f3eb81",
        tone ? 3.6 * factor : 1.5 * factor,
      );
    }
    function draw(p, kind, focus = false) {
      c.save();
      c.translate(x(p), y(p));
      const t = world.tick / 12;
      const selected = r.item?.p === p;
      if (selected) {
        c.save();
        c.strokeStyle = color[kind];
        c.lineWidth = 2 * factor;
        c.setLineDash([3, 5]);
        c.beginPath();
        c.arc(
          0,
          0,
          (kind === "hunter" ? 47 : kind === "fruit" ? 27 : 37) * factor,
          0,
          2 * pi,
        );
        c.stroke();
        c.restore();
      }
      const f = scale * (focus ? 1 : kind === "body" ? 0.88 : 1);
      c.scale(f, f);
      if (kind === "hunter") A.biter(c, p.phi, t, p.state === "rush");
      else if (kind === "fruit") A.apple(c, t);
      else if (kind === "light") A.firefly(c, p.phi, t);
      else {
        c.scale(p.r / 0.2, p.r / 0.2);
        A.swimmer(c, p.id, p.phi, t, 0.6, p.effort, p.rest > 0, p.hurt > 0);
      }
      c.restore();
    }
    const visible = r.surfaces.filter((row) => !(missing && row === r.item));
    for (const row of visible) draw(row.p, row.kind);
    draw(b, "body", true);
    const push = shown.command;
    if (push.strength > 0.025) {
      const angle = push.angle;
      // The gold arrow shows the request, before turn limits are applied.
      const nearMoss =
        demo && Math.abs(W.turn(angle, W.angle(b, world.bodies[1]))) < 0.45;
      const radius = nearMoss
        ? 1.4 * k - 23 * scale
        : ring + factor * (33 + 45 * push.strength);
      const head = Math.min(factor * 15, (radius - ring) * 0.42);
      let placement = center;
      let d = radius,
        tail = ring + factor * 6;
      const tip = radial(angle, d);
      if (
        tip[0] < 9 ||
        tip[0] > width - 9 ||
        tip[1] < 9 ||
        tip[1] > height - 9
      ) {
        // At a bank, move the whole arrow inwards and keep its direction.
        d = radius - ring;
        tail = 0;
        placement = [
          clamp(center[0], d + 5, width - d - 5),
          clamp(center[1], d + 5, height - d - 5),
        ];
      }
      const vx = Math.cos(angle),
        vy = Math.sin(angle);
      const start = [placement[0] + tail * vx, placement[1] + tail * vy],
        to = [placement[0] + d * vx, placement[1] + d * vy];
      c.save();
      c.shadowColor = "#0e332c";
      c.shadowBlur = 3;
      for (const [col, lw] of [
        ["#173e3a", 9],
        ["#ffe173", 5.3],
      ]) {
        const width = lw * factor;
        segment(start, to, col, width);
        for (const side of [-1, 1]) {
          const a = angle + side * 0.68;
          segment(
            to,
            [to[0] - head * Math.cos(a), to[1] - head * Math.sin(a)],
            col,
            width,
          );
        }
      }
      c.restore();
    }
    if (demo) {
      const h = world.hunter,
        friend = world.bodies[1];
      labelAt(b, "Pip", -73 * factor);
      labelAt(
        friend,
        "Moss",
        offset >= 3 ? 43 * factor : -46 * factor,
        "#bfeffa",
      );
      if (!missing) labelAt(h, "Biter", -62 * factor, "#ffc1ac");
    } else {
      const sign = y(b) < height * 0.47 ? 1 : -1;
      labelAt(b, names(b.id), sign * (ring + 17 * factor));
      if (r.item && !missing) {
        const p = r.item.p;
        const up = y(p) > height * 0.52;
        labelAt(
          p,
          label(r.item),
          (up ? -1 : 1) * 52 * factor,
          color[r.item.kind],
        );
      }
    }
  }
  return { paint };
})();
