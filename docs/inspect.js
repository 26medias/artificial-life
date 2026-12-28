"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const colors = ["#6fe1c7", "#ffb37b"],
    strokes = ["#08796c", "#ac531c"];
  const controls = [
    "save",
    "play",
    "previous",
    "next",
    "cursor",
    "rate",
    "focus",
    "trails",
    "metric",
  ];
  let data,
    panels = [],
    frame = 0,
    playing = false,
    last = 0,
    request = 0,
    selected = null,
    loaded = "";
  const label = (tag, text) => {
    const e = document.createElement(tag);
    e.textContent = text;
    return e;
  };
  const option = (title, value) => new Option(title, String(value));
  const number = (n) => n.toFixed(3).replace(/\.?0+$/, "");
  const ramp = [
    [14, 35, 46],
    [23, 103, 107],
    [182, 199, 114],
  ];
  const palette = Array.from({ length: 256 }, (_, i) => {
    const u = (i * 2) / 255,
      j = Math.min(1, Math.floor(u));
    return ramp[j].map((v, k) =>
      Math.round(v + (ramp[j + 1][k] - v) * (u - j)),
    );
  });
  function colorIndex(value, spec = data.field) {
    const [lo, hi] = spec.range;
    return Math.max(
      0,
      Math.min(255, Math.round((255 * (value - lo)) / (hi - lo))),
    );
  }
  function background(ctx, view, panel) {
    const [nx, ny] = data.field.cells;
    const pixels = Recording.pixels(data.field, panel.layers[frame][0]);
    const plane = panel.plane;
    if (plane.width !== nx || plane.height !== ny) {
      plane.width = nx;
      plane.height = ny;
    }
    const raster = plane.getContext("2d");
    const tile = raster.createImageData(nx, ny);
    for (let i = 0; i < pixels.length; i++) {
      tile.data.set(palette[pixels.charCodeAt(i)], 4 * i);
      tile.data[4 * i + 3] = 255;
    }
    raster.putImageData(tile, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(plane, 0, 0, view.w, view.h);
  }
  const ringRadius = (w, h) => Math.min(w, h) * 0.34;
  function probes(ctx, w, h, readings, spec, highlighted) {
    ctx.save();
    ctx.translate(w / 2, h / 2);
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    if (!readings) {
      ctx.fillStyle = "#eef6ee";
      ctx.font = "13px system-ui";
      ctx.fillText(selected === null ? "Select a body" : "Body absent", 0, 0);
      ctx.restore();
      return;
    }
    const n = spec.tips;
    const center = spec.center ?? true;
    const distance = ringRadius(w, h);
    const radius = Math.min(
      34,
      distance * 0.38,
      distance * Math.sin(Math.PI / Math.max(2, n)) * 0.89,
    );
    const marks = readings.map((value, k) => {
      const angle = k - Number(center);
      const theta = (2 * Math.PI * angle) / n;
      return {
        value,
        x: angle >= 0 ? distance * Math.cos(theta) : 0,
        y: angle >= 0 ? distance * Math.sin(theta) : 0,
      };
    });
    ctx.lineWidth = 1;
    ctx.strokeStyle = "#3a565a";
    ctx.beginPath();
    ctx.arc(0, 0, distance, 0, Math.PI * 2);
    for (const { x, y } of marks) {
      ctx.moveTo(0, 0);
      ctx.lineTo(x, y);
    }
    ctx.stroke();
    for (const { x, y, value } of marks) {
      const p = colorIndex(value, spec);
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.fillStyle = "rgb(" + palette[p].join(",") + ")";
      ctx.fill();
      ctx.strokeStyle = "#bed4d4";
      ctx.stroke();
      if (radius >= 18) {
        ctx.font =
          "600 " + Math.min(15, radius * 0.53) + "px ui-monospace, monospace";
        ctx.fillStyle = p >= 164 ? "#081b24" : "#f6fafa";
        ctx.fillText(
          value.toFixed(3).replace(/^0\./, "."),
          x,
          y,
          radius * 1.76,
        );
      }
    }
    if (highlighted !== null) {
      const { x, y } = marks[highlighted];
      ctx.beginPath();
      ctx.arc(x, y, radius + 3, 0, 2 * Math.PI);
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 2.5;
      ctx.stroke();
    }
    ctx.restore();
  }
  function pause() {
    playing = false;
    $("play").textContent = "Play";
  }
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
  function viewMode() {
    const mode = data.field || data.rings ? $("field-mode").value : "off";
    const channel = mode.startsWith("ring-") ? Number(mode.slice(5)) : null;
    const local = channel !== null || mode === "probes";
    const spec = channel === null ? data.field : data.rings[channel];
    return { mode, channel, local, spec };
  }
  function bearings() {
    const { local, spec } = viewMode();
    const control = $("bearing");
    $("bearing-control").hidden = !local;
    if (!local) {
      control.replaceChildren();
      return;
    }
    const prior = control.value,
      sameSize = control.dataset.tips === String(spec.tips);
    const items = [option("All", "")];
    if (spec.center ?? true) items.push(option("Center", -1));
    for (let i = 0; i < spec.tips; ++i) {
      items.push(option(number((360 * i) / spec.tips) + "°", i));
    }
    control.dataset.tips = String(spec.tips);
    control.replaceChildren(...items);
    if (sameSize && items.some((item) => item.value === prior))
      control.value = prior;
  }
  function map(panel, index) {
    const { canvas, frames } = panel;
    const current = frames[frame],
      { ctx, w, h } = context(canvas);
    const view = Recording.viewport(w, h, data.extent),
      { scale } = view;
    ctx.fillStyle = "#0b1f23";
    ctx.fillRect(0, 0, w, h);
    const { mode, channel, local, spec } = viewMode();
    const focus = panel.byId[frame].get(selected);
    let samples = null;
    if (spec?.tips && focus && mode !== "off") {
      const rows =
        channel === null ? panel.layers[frame][1] : panel.rings[frame][channel];
      samples = rows[current[2].indexOf(focus)];
    }
    const description = local
      ? "Local readings of " + spec.name
      : mode === "map"
        ? "Positions and " + data.field.name
        : "Positions and headings";
    canvas.setAttribute(
      "aria-label",
      panel.title +
        " — " +
        description +
        (samples && mode !== "off"
          ? (channel !== null && !spec.center
              ? ". Clockwise from the right, "
              : ". Center then clockwise from the right, ") +
            samples.map(number).join(", ")
          : ""),
    );
    canvas.style.cursor = local && !samples ? "default" : "crosshair";
    const bearing = $("bearing");
    const highlighted =
      local && samples && bearing.value !== ""
        ? Number(bearing.value) + Number(spec.center ?? true)
        : null;
    panel.reading.hidden = highlighted === null;
    panel.reading.textContent =
      highlighted === null
        ? ""
        : [
            bearing.selectedOptions[0].text,
            spec.name,
            samples[highlighted].toFixed(5),
          ].join(" · ");
    if (local) {
      probes(ctx, w, h, samples, spec, highlighted);
    } else {
      ctx.save();
      ctx.translate(view.left, view.top);
      ctx.beginPath();
      ctx.rect(0, 0, view.w, view.h);
      ctx.clip();
      ctx.fillStyle = "#112d32";
      ctx.fillRect(0, 0, view.w, view.h);
      if (mode === "map") {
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
      if ($("trails").checked) {
        ctx.strokeStyle = colors[index];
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
        const radius = Math.min(Math.max(2.5, r * scale), 2 * Math.max(w, h));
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
          ctx.fillStyle = marker ? "#ff6c72" : focus ? "#fff" : colors[index];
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
      if (mode === "map" && samples) {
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
            ctx.fillStyle =
              "rgb(" + palette[colorIndex(samples[i + 1])].join(",") + ")";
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
    panel.count.textContent =
      current[2].length === 1 ? "1 body" : current[2].length + " bodies";
    panel.values.forEach(
      (element, i) => (element.textContent = current[1][i].toFixed(3)),
    );
    panel.status.textContent =
      selected === null
        ? "Group view"
        : !focus
          ? "Body " + selected + " absent"
          : [
              "Body " + selected,
              ...data.properties.map(
                (key, i) => key + " " + number(focus[5 + i]),
              ),
            ].join("  ·  ");
  }
  function history() {
    const { ctx, w, h } = context($("history"));
    const n = panels[0].frames.length;
    const series = Number($("metric").value);
    let low = Infinity,
      high = -Infinity;
    for (const p of panels)
      for (const row of p.frames) {
        low = Math.min(low, row[1][series]);
        high = Math.max(high, row[1][series]);
      }
    $("metric-range").textContent =
      low === high
        ? "Fixed at " + number(low)
        : number(low) + " to " + number(high);
    if (low === high) {
      low -= 0.5;
      high += 0.5;
    }
    const x = (i) => 7 + ((w - 14) * i) / Math.max(1, n - 1);
    const y = (v) => h - 2 - ((h - 5) * (v - low)) / (high - low || 1);
    if (low < 0 && high > 0) {
      ctx.strokeStyle = "#a6bdbd";
      ctx.beginPath();
      ctx.moveTo(x(0), y(0));
      ctx.lineTo(x(n - 1), y(0));
      ctx.stroke();
    }
    for (const [index, p] of panels.entries()) {
      ctx.beginPath();
      ctx.strokeStyle = strokes[index];
      ctx.lineWidth = 1.6;
      p.frames.forEach((r, i) =>
        i
          ? ctx.lineTo(x(i), y(r[1][series]))
          : ctx.moveTo(x(i), y(r[1][series])),
      );
      ctx.stroke();
    }
    ctx.strokeStyle = "#293d42";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x(frame), 0);
    ctx.lineTo(x(frame), h);
    ctx.stroke();
  }
  function draw() {
    if (!data) return;
    const n = panels[0].frames.length;
    frame = Math.max(0, Math.min(n - 1, frame));
    panels.forEach(map);
    if (data.field || data.rings) {
      const { mode, local, spec } = viewMode();
      $("field-title").textContent = mode === "off" ? "" : spec.name;
      if (spec) {
        $("field-low").textContent = number(spec.range[0]);
        $("field-high").textContent = number(spec.range[1]);
      }
      $("field-help").textContent = local
        ? "Select a reading · clockwise from right"
        : mode === "map"
          ? "Observer view · all cells"
          : "Field hidden";
      document.querySelector(".scale").hidden = mode === "off";
    }
    $("tick").textContent = "Tick " + panels[0].frames[frame][0];
    $("cursor").value = frame;
    $("previous").disabled = frame === 0;
    $("next").disabled = frame === n - 1;
    history();
  }
  function seek(i) {
    pause();
    frame = i;
    draw();
  }
  function showFamilies() {
    for (const panel of panels) {
      const controls = panel.links;
      const member = panel.family?.get(selected);
      controls.hidden = !member;
      controls.replaceChildren();
      if (!member) continue;
      function button(title, id, index) {
        const b = label("button", title);
        b.type = "button";
        b.onclick = () => {
          pause();
          frame = index;
          follow(id);
        };
        controls.append(b);
      }
      button("First frame", member.id, member.first);
      button("Last frame", member.id, member.last);
      const parent = panel.family.get(member.parent);
      if (parent)
        button(
          "Parent #" + member.parent,
          member.parent,
          Math.min(member.first, parent.last),
        );
      if (member.children.length) {
        const list = document.createElement("select");
        list.setAttribute("aria-label", "Follow an offspring");
        list.append(option("Offspring (" + member.children.length + ")", ""));
        for (const id of member.children) {
          const child = panel.family.get(id);
          list.append(
            option("#" + id + " · tick " + panel.frames[child.first][0], id),
          );
        }
        list.onchange = () => {
          if (list.value === "") return;
          const id = Number(list.value);
          pause();
          frame = panel.family.get(id).first;
          follow(id);
        };
        controls.append(list);
      }
    }
  }
  function follow(id) {
    selected = id;
    $("focus").value = id === null ? "" : String(id);
    showFamilies();
    draw();
  }
  function install(value, source) {
    Recording.validate(value);
    pause();
    data = value;
    loaded = source;
    $("field-controls").hidden = !data.field && !data.rings;
    const choices = [];
    if (data.field) choices.push(option("Full field", "map"));
    if (data.field?.tips)
      choices.push(
        option(
          data.rings ? data.field.name + " samples" : "Receptors",
          "probes",
        ),
      );
    for (const [i, ring] of (data.rings ?? []).entries())
      choices.push(option(ring.name, "ring-" + i));
    choices.push(option("Positions only", "off"));
    $("field-mode").replaceChildren(...choices);
    $("field-mode").value = data.field ? "map" : "off";
    bearings();
    selected = null;
    $("panels").replaceChildren();
    const ids = new Set();
    panels = data.panels.map((entry) => {
      const root = $("panel").content.firstElementChild.cloneNode(true);
      root.querySelector("h2").textContent = entry.title;
      const canvas = root.querySelector("canvas");
      canvas.setAttribute(
        "aria-label",
        entry.title + " — recorded positions and headings",
      );
      if (data.metricBody !== undefined) {
        const owner = label("div", "Measurements for body " + data.metricBody);
        owner.className = "metric-owner";
        root.querySelector("dl").before(owner);
      }
      const values = data.metrics.map((name) => {
        const group = label("div", ""),
          value = label("dd", "0");
        group.append(label("dt", name), value);
        root.querySelector("dl").append(group);
        return value;
      });
      $("panels").append(root);
      const links = root.querySelector(".family");
      links.setAttribute("aria-label", "Family history in " + entry.title);
      const byId = entry.frames.map(
        (row) =>
          new Map(
            row[2].map((b) => {
              ids.add(b[0]);
              return [b[0], b];
            }),
          ),
      );
      canvas.addEventListener("click", (event) => {
        const rect = canvas.getBoundingClientRect();
        const { local, spec } = viewMode();
        if (local) {
          const index = Recording.probeAt(
            event.clientX - rect.left - rect.width / 2,
            event.clientY - rect.top - rect.height / 2,
            ringRadius(rect.width, rect.height),
            spec,
          );
          $("bearing").value = index === null ? "" : String(index);
          draw();
          return;
        }
        const v = Recording.viewport(rect.width, rect.height, data.extent);
        const q = [
          (event.clientX - rect.left - v.left) / v.scale,
          (event.clientY - rect.top - v.top) / v.scale,
        ];
        if (q.some((x, i) => x < 0 || x > data.extent[i])) return;
        const id = Recording.closest(
          entry.frames[frame],
          q,
          data.extent,
          data.periodic,
        );
        if (id !== undefined) follow(id === selected ? null : id);
      });
      return {
        canvas,
        title: entry.title,
        layers: entry.layers,
        rings: entry.rings,
        plane: data.field ? document.createElement("canvas") : null,
        values,
        byId,
        frames: entry.frames,
        links,
        family:
          data.parentProperty === undefined
            ? null
            : Recording.families(entry.frames, data.parentProperty),
        count: root.querySelector("small"),
        reading: root.querySelector(".reading"),
        status: root.querySelector(".body"),
      };
    });
    $("focus").replaceChildren(
      option("All", ""),
      ...[...ids].sort((a, b) => a - b).map((id) => option("#" + id, id)),
    );
    $("error").hidden = true;
    $("note").textContent = data.note;
    $("state").textContent =
      panels[0].frames.length +
      " frames · " +
      (data.periodic ? "Periodic" : "Non-wrapping view");
    $("definitions").hidden = source === "local" && !data.guide?.length;
    $("guide").replaceChildren(...(data.guide || []).map((s) => label("p", s)));
    $("movement").hidden = Boolean(data.guide?.length);
    $("metric").replaceChildren(...data.metrics.map((s, i) => option(s, i)));
    $("landmarks").replaceChildren(
      ...(data.landmarks || []).map(([tick, name]) => {
        const b = label("button", name);
        b.type = "button";
        b.onclick = () =>
          seek(panels[0].frames.findIndex((row) => row[0] === tick));
        return b;
      }),
    );
    if (data.focusBody !== undefined || ids.size === 1) {
      selected = data.focusBody ?? ids.values().next().value;
      $("focus").value = String(selected);
    }
    showFamilies();
    $("rate").value = panels[0].frames.length < 60 ? "3" : "12";
    controls.forEach((id) => ($(id).disabled = false));
    $("cursor").max = panels[0].frames.length - 1;
    frame =
      data.startTick === undefined
        ? Math.floor((panels[0].frames.length - 1) * 0.75)
        : panels[0].frames.findIndex((row) => row[0] === data.startTick);
    draw();
  }
  function error(message) {
    $("state").textContent = data
      ? "Current recording retained"
      : "No recording loaded";
    $("error").textContent = message;
    $("error").hidden = false;
    if (data) $("recording").value = loaded;
  }
  async function get(file) {
    const response = await fetch("records/" + file);
    if (!response.ok) throw Error("Recording could not be loaded.");
    return response.json();
  }
  async function load(file) {
    if (!file || file === "local") return;
    pause();
    const now = ++request;
    $("state").textContent = "Loading…";
    try {
      const result = await get(file);
      if (now !== request) return;
      install(result, file);
      const locationKey = new URL(location.href);
      locationKey.searchParams.set("record", file);
      window.history.replaceState(null, "", locationKey);
      $("recording").querySelector('option[value="local"]')?.remove();
    } catch (e) {
      if (now === request) error(e.message);
    }
  }
  $("recording").onchange = (e) => load(e.target.value);
  $("metric").onchange = draw;
  $("focus").onchange = (e) =>
    follow(e.target.value === "" ? null : Number(e.target.value));
  $("trails").onchange = draw;
  $("field-mode").onchange = () => {
    bearings();
    draw();
  };
  $("bearing").onchange = draw;
  $("previous").onclick = () => seek(frame - 1);
  $("next").onclick = () => seek(frame + 1);
  $("cursor").oninput = (e) => seek(Number(e.target.value));
  $("history").onclick = (e) => {
    if (data)
      seek(
        Math.round(
          ((e.offsetX - 7) / (e.currentTarget.clientWidth - 14)) *
            Number($("cursor").max),
        ),
      );
  };
  $("play").onclick = () => {
    if (playing) {
      pause();
      return;
    }
    if (frame === Number($("cursor").max)) frame = 0;
    playing = true;
    last = performance.now();
    $("play").textContent = "Pause";
    draw();
  };
  function animate(now) {
    if (playing) {
      const dt = 1000 / Number($("rate").value);
      if (now - last >= dt) {
        frame++;
        last = now - ((now - last) % dt);
        draw();
        if (frame >= Number($("cursor").max)) pause();
      }
    }
    requestAnimationFrame(animate);
  }
  $("open").onclick = () => $("import").click();
  $("import").onchange = async (e) => {
    const f = e.target.files[0];
    e.target.value = "";
    if (!f) return;
    const now = ++request;
    try {
      if (f.size > 16000000)
        throw Error("Choose a recording smaller than 16 MB.");
      const x = JSON.parse(await f.text());
      if (now !== request) return;
      install(x, "local");
      $("recording").querySelector('option[value="local"]')?.remove();
      $("recording").append(option(data.name, "local"));
      $("recording").value = "local";
    } catch (e) {
      if (now === request) error(e.message);
    }
  };
  $("save").onclick = () => {
    if (!data) return;
    const link = document.createElement("a");
    link.href = URL.createObjectURL(
      new Blob([JSON.stringify(data)], { type: "application/json" }),
    );
    link.download = loaded === "local" ? "recording.json" : loaded;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };
  window.addEventListener("resize", draw);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) pause();
  });
  controls.forEach((id) => ($(id).disabled = true));
  requestAnimationFrame(animate);
  if (location.protocol === "file:") {
    error(
      "Open a JSON recording from the records folder, or serve this directory over HTTP to browse the catalog.",
    );
    return;
  }
  get("catalog.json")
    .then((items) => {
      if (request) return;
      if (!Array.isArray(items) || !items.length)
        throw Error("The recording catalog is empty.");
      const groups = new Map();
      for (const r of items) {
        const name = r.group || "Collective movement";
        if (!groups.has(name)) {
          const g = document.createElement("optgroup");
          g.label = name;
          groups.set(name, g);
        }
        groups.get(name).append(option(r.title, r.file));
      }
      $("recording").replaceChildren(...groups.values());
      const requested = new URLSearchParams(location.search).get("record");
      const current = items.find((r) => r.file === requested) || items[0];
      $("recording").value = current.file;
      return load(current.file);
    })
    .catch((e) => error(e.message));
})();
