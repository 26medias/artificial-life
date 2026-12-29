"use strict";

const visionModel = (() => {
  const find = (id) => document.getElementById(id);
  const paint = ["#ffb35f", "#90a6f1", "#e98992", "#91cda5", "#ceadf7"];
  const percent = (x) => (x * 100).toFixed(1) + "%";
  const toBands = (frames) => frames.map((row) => row.map((r) => r.bands));
  const index = (c) =>
    c > 0 ? "+" + c : c === 0 ? "Now" : String(c).replace("-", "−");
  const canvas = find("view");
  const c = canvas.getContext("2d");
  const angleAt = (i, n) => (Eye.tau * i) / n;

  // Every frame is drawn from the same trajectory. The model saw times −3 to 0.
  function render(cfg, objects, frames, touch, clock) {
    const { width, height } = canvas,
      R = cfg.rays;
    const surface = objects[0];
    const extent = Math.max(
      1.12,
      ...objects.flatMap((o) =>
        [-3, 5].map((t) => Math.hypot(...Eye.at(o, t)) + o.r),
      ),
    );
    const scale = (height * 0.43) / extent,
      length = 1.6 * extent;
    c.save();
    c.clearRect(0, 0, width, height);
    c.translate(width / 2, height / 2);
    c.scale(scale, -scale);
    c.lineCap = "round";
    const line = (from, to, color, size = 1.4) => {
      c.strokeStyle = color;
      c.lineWidth = size / scale;
      c.beginPath();
      c.moveTo(...from);
      c.lineTo(...to);
      c.stroke();
    };
    const dot = (p, r, color, outline = "", weight = 1) => {
      c.beginPath();
      c.arc(...p, r, 0, Eye.tau);
      if (color) {
        c.fillStyle = color;
        c.fill();
      }
      if (outline) {
        c.strokeStyle = outline;
        c.lineWidth = weight / scale;
        c.stroke();
      }
    };
    const zero = [0, 0];
    for (const d of [0.25, 0.5, 0.75, 1, 1.25, 1.5])
      dot(zero, d, null, "#87bfaf27");
    for (let i = 0; i < R; i++) {
      const dir = Eye.xy(angleAt(i, R));
      const pixel = clock <= 0 ? frames[3 + clock][i] : null;
      const hit = pixel && pixel.which >= 0;
      const edge = hit ? pixel.length : length;
      line(
        zero,
        dir.map((v) => v * edge),
        hit ? paint[pixel.which] + "9a" : i % 16 ? "#87bfaf18" : "#8dbcaf4a",
        hit ? 1.85 : 1,
      );
      if (hit)
        dot(
          dir.map((v) => v * edge),
          3.1 / scale,
          paint[pixel.which],
        );
    }
    const stop = Math.min(5, touch.time);
    c.setLineDash([7 / scale, 8 / scale]);
    line(surface.p, Eye.at(surface, stop), "#ffc185", 2.7);
    c.setLineDash([]);
    if (touch.port)
      dot(Eye.at(surface, stop), surface.r, null, "#ffc1859a", 2.2);
    for (let t = -3; t < 0; t++) {
      dot(Eye.at(surface, t), surface.r, null, "#ffc18588", 1.8);
      dot(Eye.at(surface, t), 2.6 / scale, "#ffc185aa");
    }
    for (let i = objects.length - 1; i >= 0; i--) {
      const ob = objects[i],
        p = Eye.at(ob, clock);
      dot(p, ob.r, paint[i], i === 0 ? "#ffe5bf" : "#ffffff55", 2);
      if (i === 0) {
        const u = Math.atan2(ob.v[1], ob.v[0]);
        const arrow = (angle, k) =>
          Eye.xy(u + angle).map((v, j) => v * ob.r * k + p[j]);
        const end = arrow(0, 0.52);
        line(arrow(0, -0.52), end, "#603600", 3);
        for (const offset of [-1.44, 1.44])
          line(arrow(offset, 0.39), end, "#603600", 3);
      }
    }
    dot(zero, cfg.radius, "#66dfc0", "#ebfff9", 2.7);
    dot(zero, 0.38 * cfg.radius, "#12433d");
    if (touch.port && clock >= touch.time) {
      const port = Eye.xy(angleAt(touch.bearing, R)).map((v) => v * cfg.radius);
      dot(port, 5 / scale, "#fff3d9", "#f9a95f", 2);
    }
    c.restore();
    find("instant").textContent =
      clock > 0
        ? "Future · tick " + index(clock)
        : clock
          ? "Past · tick " + index(clock)
          : "Present";
    find("when").textContent = index(clock);
    canvas.setAttribute(
      "aria-label",
      `Overhead view at ${index(clock)}. Surface at ${Eye.at(surface, clock)
        .map((v) => v.toFixed(2))
        .join(", ")} relative to the observer.`,
    );
    for (const cell of document.querySelectorAll(".strip"))
      cell.classList.toggle("selected", Number(cell.dataset.tick) === clock);
  }

  function strips(target, rows, first, labels) {
    const table = find(target);
    table.replaceChildren();
    for (let i = 0; i < rows.length; i++) {
      const tag = document.createElement("span"),
        row = document.createElement("div");
      tag.textContent = index(first + i);
      row.className = "strip";
      row.dataset.tick = first + i;
      row.setAttribute("role", "img");
      row.setAttribute("aria-label", labels[i]);
      for (const [k, info] of rows[i].entries()) {
        const cell = document.createElement("i");
        cell.style.backgroundColor = info.fill;
        cell.title =
          ((360 * k) / rows[i].length).toFixed(1) + "° · " + info.title;
        row.append(cell);
      }
      table.append(tag, row);
    }
    const axis = document.createElement("div");
    axis.className = "axis";
    for (const word of ["E", "N", "W", "S", "E"]) {
      const d = document.createElement("span");
      d.textContent = word;
      axis.append(d);
    }
    table.append(axis);
  }

  function analyze(cfg, frames, p, q, touch, twin) {
    const n = cfg.rays,
      h = cfg.horizon;
    const widths = frames.map(
      (f) => f.filter((pixel) => pixel.which === 0).length,
    );
    strips(
      "image",
      frames.map((f) =>
        f.map((pixel) => ({
          fill: paint[pixel.which] || "#e2e9e2",
          title:
            pixel.which < 0
              ? "No signal"
              : pixel.bands.map((v) => v.toFixed(2)).join(", "),
        })),
      ),
      1 - cfg.frames,
      widths.map((v) => `${v} rays see the moving surface`),
    );
    find("observed").textContent =
      (twin ? "Identical images at both scales. " : "") +
      "Rays that see the orange surface over time — " +
      widths.join(" → ") +
      ".";
    const first = 1 - p[0],
      second = 1 - q[0];
    find("history").textContent = percent(first);
    find("snapshot").textContent = percent(second);
    find("hbar").style.width = percent(first);
    find("sbar").style.width = percent(second);
    let peak = 1;
    const cells = [],
      descriptions = [];
    for (let i = 0; i < h; i++) {
      const row = [];
      let total = 0;
      for (let r = 0; r < n; r++) {
        const k = 1 + i * n + r;
        if (p[k] > p[peak]) peak = k;
        total += p[k];
        const strength = Math.min(1, Math.sqrt(p[k] / 0.2));
        row.push({
          fill: "rgba(0,100,84," + strength + ")",
          title: percent(p[k]) + " chance of touch",
        });
      }
      cells.push(row);
      descriptions.push(
        percent(total) + " probability of first touch in tick " + (i + 1),
      );
    }
    strips("map", cells, 1, descriptions);
    const time = Math.ceil(peak / n),
      degrees = (((peak - 1) % n) * 360) / n;
    find("maximum").textContent =
      `Most likely touch cell at tick +${time}, ${degrees.toFixed(1)}° (${percent(p[peak])}). No touch has ${percent(p[0])} probability.`;
    find("touch").textContent = touch.port
      ? "At " + touch.time.toFixed(2) + " ticks"
      : Number.isFinite(touch.time)
        ? "After horizon · " + touch.time.toFixed(2)
        : "None in 5 ticks";
  }

  function start(model) {
    const cfg = model.camera,
      clock = find("clock"),
      form = find("parameters");
    const buttons = document.querySelectorAll("button[data-path]");
    let path = "approach";
    function refresh() {
      const control = { path, surround: find("surround").value };
      const twin = path === "small" || path === "large";
      for (const b of buttons)
        b.setAttribute("aria-pressed", String(b.dataset.path === path));
      for (const input of form.querySelectorAll("input"))
        control[input.id] = input.valueAsNumber;
      const objects = Eye.scene(cfg, control);
      const frames = Eye.camera(cfg, objects),
        images = toBands(frames);
      const touch = Eye.touch(cfg, objects);
      for (const input of form.elements)
        input.disabled = twin && input.id !== "angle";
      const values = {
        angle: control.angle + "°",
        speed: Math.hypot(...objects[0].v).toFixed(3),
        radius: objects[0].r.toFixed(3),
        delay: (twin ? touch.time : control.delay).toFixed(2),
      };
      for (const output of form.querySelectorAll("output"))
        output.textContent = values[output.getAttribute("for")];
      if (twin) find("surround").value = "clear";
      analyze(
        cfg,
        frames,
        Eye.forecast(model, images, "history"),
        Eye.forecast(model, images, "snapshot"),
        touch,
        twin,
      );
      clock.oninput = () =>
        render(cfg, objects, frames, touch, clock.valueAsNumber);
      clock.oninput();
    }
    for (const b of buttons)
      b.onclick = () => {
        path = b.dataset.path;
        clock.value = 0;
        refresh();
      };
    form.oninput = refresh;
    find("reset").onclick = () => {
      path = "approach";
      clock.value = 0;
      form.reset();
      refresh();
    };
    refresh();
    find("loading").hidden = true;
    find("bench").hidden = false;
  }

  const weights = fetch("eyes.json").then((r) => {
    if (!r.ok) throw new Error("Weights failed to load");
    return r.json();
  });
  weights.then(start).catch((err) => {
    console.error(err);
    find("loading").textContent =
      "Cannot load the models. Check your connection and reload this page.";
  });
  return weights;
})();
