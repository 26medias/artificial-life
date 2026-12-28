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
      rays = null,
      highlighted = null,
    },
  ) {
    const { scale } = view,
      { frames } = panel,
      current = frames[frame],
      focus = panel.byId[frame].get(selected);
    const ink = (id) => {
      if (!data.populations) return color;
      const index = id % data.populations.length;
      return index
        ? ["#ff8e9f", "#c9afff", "#f8d86e", "#8acbff"][(index - 1) % 4]
        : color;
    };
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
      ctx.lineCap = "round";
      for (let t = Math.max(1, frame - 22); t <= frame; t++) {
        const prior = panel.byId[t - 1];
        for (const [id, x, y] of frames[t][2]) {
          const p = prior.get(id);
          if (!p) continue;
          ctx.strokeStyle = ink(id);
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
    if (focus && rays) {
      ctx.save();
      const x = focus[1] * scale,
        y = focus[2] * scale;
      rays.forEach(({ hit, dx, dy }, i) => {
        const selectedRay = highlighted === i;
        const shade = "rgb(" + sampleColor(samples[i]).join(",") + ")";
        ctx.globalAlpha = selectedRay
          ? 1
          : highlighted !== null
            ? 0.15
            : hit
              ? 0.98
              : 0.35;
        ctx.setLineDash(hit ? [] : [2, 4]);
        ctx.lineWidth = selectedRay ? 3 : hit ? 2 : 1;
        ctx.strokeStyle = hit ? shade : "#c7e2e2";
        ctx.fillStyle = shade;
        copies(x, y, Math.hypot(dx, dy) * scale + 5, (a, b) => {
          const px = a + dx * scale,
            py = b + dy * scale;
          ctx.beginPath();
          ctx.moveTo(a, b);
          ctx.lineTo(px, py);
          ctx.stroke();
          if (hit || selectedRay) {
            ctx.beginPath();
            ctx.arc(px, py, selectedRay ? 4.5 : 3, 0, Math.PI * 2);
            ctx.fill();
            ctx.save();
            ctx.setLineDash([]);
            ctx.lineWidth = 1;
            ctx.strokeStyle = "#f9ffff";
            ctx.stroke();
            ctx.restore();
          }
        });
      });
      ctx.restore();
    }
    function glyph(
      x,
      y,
      r,
      angle,
      focus,
      marker,
      still = false,
      pigment = color,
    ) {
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
        const disk = marker && data.markerShape === "disk";
        if (disk) {
          ctx.arc(0, 0, radius, 0, Math.PI * 2);
        } else if (marker) {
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
        ctx.fillStyle = disk
          ? "#efc06a"
          : marker
            ? "#ff6c72"
            : focus
              ? "#fff"
              : pigment;
        ctx.strokeStyle = "#0e2427";
        ctx.lineWidth = 1.05;
        ctx.fill();
        ctx.stroke();
        if (disk) {
          ctx.strokeStyle = "#83572f";
          ctx.beginPath();
          ctx.arc(0, 0, 0.65 * radius, 0, Math.PI * 2);
          ctx.stroke();
        } else if (marker) {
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
        glyph(...body.slice(1, 5), false, false, still(body), ink(body[0]));
    for (const [x, y, r, angle] of current[3])
      glyph(x, y, r, angle, false, true);
    if (background && samples && focus) {
      const r = data.field.span * scale;
      copies(focus[1] * scale, focus[2] * scale, r + 3, (x, y) => {
        for (let i = 0; i < data.field.tips; i++) {
          const a =
            (i * 2 * Math.PI) / data.field.tips +
            (data.field.relative ? focus[4] : 0);
          ctx.beginPath();
          ctx.arc(
            x + r * Math.cos(a),
            y + r * Math.sin(a),
            Math.min(2.6, r * 0.12),
            0,
            Math.PI * 2,
          );
          ctx.fillStyle =
            "rgb(" +
            sampleColor(samples[i + Number(data.field.center ?? true)]).join(
              ",",
            ) +
            ")";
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
