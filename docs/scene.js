"use strict";
// Both views use the same recorded samples, viewport, periodic seams and trails.
const Scene = (() => {
  function context(canvas) {
    const w = canvas.clientWidth,
      h = canvas.clientHeight,
      dpr = Math.min(3, window.devicePixelRatio || 1);
    if (
      canvas.width !== Math.round(w * dpr) ||
      canvas.height !== Math.round(h * dpr)
    ) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }

  function draw(
    ctx,
    view,
    {
      data,
      panel,
      frame,
      color,
      selected = null,
      trails = true,
      background = null,
      samples = null,
      sampleColor = null,
    },
  ) {
    const { scale } = view,
      { frames } = panel,
      current = frames[frame],
      focus = panel.byId[frame].get(selected);
    ctx.save();
    ctx.translate(view.left, view.top);
    ctx.beginPath();
    ctx.rect(0, 0, view.w, view.h);
    ctx.clip();
    ctx.fillStyle = "#112d32";
    ctx.fillRect(0, 0, view.w, view.h);
    if (background) {
      background(ctx, view, panel);
    } else {
      ctx.strokeStyle = "#234347";
      ctx.lineWidth = 0.7;
      for (let i = 0; i <= 8; i++) {
        ctx.beginPath();
        ctx.moveTo((view.w * i) / 8, 0);
        ctx.lineTo((view.w * i) / 8, view.h);
        ctx.moveTo(0, (view.h * i) / 8);
        ctx.lineTo(view.w, (view.h * i) / 8);
        ctx.stroke();
      }
    }
    function copies(x, y, pad, draw) {
      const xs = [x],
        ys = [y];
      if (data.periodic) {
        if (x < pad) xs.push(x + view.w);
        if (x > view.w - pad) xs.push(x - view.w);
        if (y < pad) ys.push(y + view.h);
        if (y > view.h - pad) ys.push(y - view.h);
      }
      for (const u of xs) for (const v of ys) draw(u, v);
    }
    if (trails) {
      ctx.strokeStyle = color;
      ctx.lineCap = "round";
      for (let t = Math.max(1, frame - 22); t <= frame; t++) {
        const prior = panel.byId[t - 1];
        for (const [id, x, y] of frames[t][2]) {
          const p = prior.get(id);
          if (!p) continue;
          const dx =
            scale * Recording.delta(x - p[1], data.extent[0], data.periodic);
          const dy =
            scale * Recording.delta(y - p[2], data.extent[1], data.periodic);
          ctx.globalAlpha =
            (1 - (frame - t) / 24) *
            (selected === null ? 0.45 : id === selected ? 0.85 : 0.14);
          ctx.lineWidth = selected === id ? 2.4 : 1.35;
          copies(x * scale, y * scale, Math.hypot(dx, dy) + 2, (a, b) => {
            ctx.beginPath();
            ctx.moveTo(a - dx, b - dy);
            ctx.lineTo(a, b);
            ctx.stroke();
          });
        }
      }
      ctx.globalAlpha = 1;
    }
    function glyph(x, y, r, angle, focus, marker, still = false) {
      const radius = Math.min(
        Math.max(2.5, r * scale),
        2 * Math.max(view.w, view.h),
      );
      copies(x * scale, y * scale, 2 * radius + 4, (a, b) => {
        ctx.save();
        ctx.translate(a, b);
        ctx.rotate(angle);
        if (focus) {
          ctx.strokeStyle = "#fff";
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.arc(0, 0, radius + 4, 0, 2 * Math.PI);
          ctx.stroke();
        }
        ctx.beginPath();
        if (marker) {
          ctx.moveTo(radius * 1.28, 0);
          ctx.lineTo(0, radius);
          ctx.lineTo(-radius, 0);
          ctx.lineTo(0, -radius);
        } else if (still) {
          ctx.arc(0, 0, radius, 0, Math.PI * 2);
        } else {
          ctx.moveTo(radius * 1.32, 0);
          ctx.lineTo(-radius * 0.87, radius * 0.84);
          ctx.lineTo(-radius * 0.56, 0);
          ctx.lineTo(-radius * 0.87, -radius * 0.84);
        }
        ctx.closePath();
        ctx.fillStyle = marker ? "#ff6c72" : focus ? "#fff" : color;
        ctx.strokeStyle = "#0e2427";
        ctx.lineWidth = 1.05;
        ctx.fill();
        ctx.stroke();
        if (marker) {
          ctx.beginPath();
          ctx.moveTo(0, 0);
          ctx.lineTo(radius * 0.8, 0);
          ctx.stroke();
        }
        ctx.restore();
      });
    }
    const still = (row) =>
      data.restProperty !== undefined && row[5 + data.restProperty] === 0;
    for (const body of current[2])
      if (body[0] !== selected)
        glyph(...body.slice(1, 5), false, false, still(body));
    for (const [x, y, r, angle] of current[3])
      glyph(x, y, r, angle, false, true);
    if (background && samples && focus) {
      const r = data.field.span * scale;
      copies(focus[1] * scale, focus[2] * scale, r + 3, (x, y) => {
        for (let i = 0; i < data.field.tips; i++) {
          const a = (i * 2 * Math.PI) / data.field.tips;
          ctx.beginPath();
          ctx.arc(
            x + r * Math.cos(a),
            y + r * Math.sin(a),
            Math.min(2.6, r * 0.12),
            0,
            Math.PI * 2,
          );
          ctx.fillStyle = "rgb(" + sampleColor(samples[i + 1]).join(",") + ")";
          ctx.strokeStyle = "#ecf7ff";
          ctx.lineWidth = 0.9;
          ctx.fill();
          ctx.stroke();
        }
      });
    }
    if (focus) glyph(...focus.slice(1, 5), true, false, still(focus));
    ctx.restore();
  }
  return { context, draw };
})();
