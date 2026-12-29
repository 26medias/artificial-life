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
    "symbols",
    "watch-now",
    "metric",
  ];
  let data,
    story,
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
  const opticalPalette = Array.from({ length: 256 }, (_, i) => {
    const value = (i * 2) / 255 - 1;
    const to = value < 0 ? [243, 135, 93] : [119, 230, 214];
    return [131, 147, 168].map((v, k) =>
      Math.round(v + (to[k] - v) * Math.abs(value)),
    );
  });
  function sampleColor(value, spec) {
    return (data.optics && spec !== data.field ? opticalPalette : palette)[
      colorIndex(value, spec)
    ];
  }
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
      ctx.fillStyle = "rgb(" + sampleColor(value, spec).join(",") + ")";
      ctx.fill();
      ctx.strokeStyle = "#bed4d4";
      ctx.stroke();
      if (radius >= 18) {
        ctx.font =
          "600 " + Math.min(15, radius * 0.53) + "px ui-monospace, monospace";
        ctx.fillStyle =
          (data.optics && spec !== data.field) || p >= 164
            ? "#081b24"
            : "#f6fafa";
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
  const context = Scene.context;
  function viewMode() {
    const mode = data.field || data.rings ? $("field-mode").value : "off";
    const channel = mode.startsWith("ring-") ? Number(mode.slice(5)) : null;
    const local = channel !== null || mode === "probes";
    const spec = channel === null ? data.field : data.rings[channel];
    const projected = Boolean(
      channel !== null && data.optics && $("project").checked,
    );
    const relative =
      channel !== null && data.optics
        ? data.optics.relative !== false
        : Boolean(spec?.relative);
    return { mode, channel, local, spec, projected, relative };
  }
  function bearings() {
    const { local, spec, channel, relative } = viewMode();
    document
      .querySelector(".ramp")
      .classList.toggle("optical", Boolean(data.optics && channel !== null));
    $("optics-control").hidden = !data.optics || channel === null;
    const control = $("bearing");
    control.setAttribute(
      "aria-label",
      relative
        ? "Bearing clockwise from the body's heading"
        : "Bearing clockwise from right",
    );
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
    const view = Recording.viewport(w, h, data.extent);
    ctx.fillStyle = "#0b1f23";
    ctx.fillRect(0, 0, w, h);
    const { mode, channel, local, spec, projected, relative } = viewMode();
    const focus = panel.byId[frame].get(selected);
    let samples = null;
    if (spec?.tips && focus && mode !== "off") {
      const rows =
        channel === null ? panel.layers[frame][1] : panel.rings[frame][channel];
      samples = rows[current[2].indexOf(focus)];
    }
    const description =
      mode === "portrait"
        ? "Four feeding tips, remaining food and selected opening"
        : projected
          ? "Positions and recorded rays for " + spec.name
          : local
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
          ? ((spec.center ?? true)
              ? ". Center then clockwise from "
              : ". Clockwise from ") +
            (relative ? "the body's heading, " : "the right, ") +
            samples.map(number).join(", ")
          : ""),
    );
    canvas.style.cursor =
      local && !projected && !samples ? "default" : "crosshair";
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
    if (mode === "portrait") {
      const animal = current[2][0];
      const food = panel.layers[frame][1][0] ?? [0, 0, 0, 0];
      FeederArt.portrait(ctx, w, h, {
        angle: panel.frames[0][2][0][4],
        dead: !animal,
        opening: animal?.[5] ?? 0,
        energy: current[1][0],
        food,
        time: frame * 0.25,
        base: index ? "#a790e5" : "#47bfb2",
      });
      canvas.style.cursor = "default";
      canvas.setAttribute(
        "aria-label",
        panel.title +
          (animal
            ? ". Open tip " +
              (animal[5] || "none") +
              ". Food units by tip " +
              food.map(number).join(", ")
            : ". Out of energy"),
      );
    } else if (local && !projected) {
      probes(ctx, w, h, samples, spec, highlighted);
    } else {
      Scene.draw(ctx, view, {
        ...($("symbols").checked || projected
          ? {}
          : RecordingGuide.appearance(story)),
        data,
        panel,
        frame,
        color: colors[index],
        selected,
        trails: $("trails").checked,
        background: mode === "map" ? background : null,
        samples,
        rays:
          projected && focus
            ? Recording.rays(
                data.optics,
                focus,
                panel.rings[frame],
                current[2].indexOf(focus),
              )
            : null,
        highlighted,
        sampleColor: (x) => sampleColor(x, spec),
      });
    }
    if (story) {
      const [main, detail] = RecordingGuide.read(story, current);
      panel.interpret.firstElementChild.textContent = main;
      panel.interpret.lastElementChild.textContent = detail;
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
          ? Recording.identity(data.populations, selected) + " absent"
          : [
              Recording.identity(data.populations, selected),
              ...data.properties.map((key, i) => {
                const value = focus[5 + i];
                return (
                  key +
                  " " +
                  (i === data.parentProperty && data.populations
                    ? value < 0
                      ? "none"
                      : Recording.identity(data.populations, value)
                    : number(value))
                );
              }),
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
    $("symbol-label").hidden = !story || story.study === 80 || viewMode().local;
    panels.forEach(map);
    if (data.field || data.rings) {
      const { mode, local, spec, projected, relative } = viewMode();
      $("field-title").textContent =
        mode === "off" || mode === "portrait" ? "" : spec.name;
      if (spec) {
        $("field-low").textContent = number(spec.range[0]);
        $("field-high").textContent = number(spec.range[1]);
      }
      $("field-help").textContent =
        mode === "portrait"
          ? "The open tip glows. Each gold dot shows one unit of food. Only you see the supply."
          : projected
            ? selected === null
              ? "Select a body to see its rays"
              : "Solid hits · dotted blanks · " +
                (relative ? "0° ahead" : "0° right")
            : local
              ? relative
                ? "Select a reading · 0° ahead"
                : "Select a reading · clockwise from right"
              : mode === "map"
                ? "Observer view · all cells"
                : "Field hidden";
      document.querySelector(".scale").hidden =
        mode === "off" || mode === "portrait";
    }
    const tick = panels[0].frames[frame][0];
    $("tick").textContent = "Tick " + tick;
    $("cursor").setAttribute("aria-valuetext", "Step " + tick);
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
      const name = (id) =>
        data.populations ? Recording.identity(data.populations, id) : "#" + id;
      button("First frame", member.id, member.first);
      button("Last frame", member.id, member.last);
      const parent = panel.family.get(member.parent);
      if (parent)
        button(
          "Parent " + name(member.parent),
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
            option(name(id) + " · tick " + panel.frames[child.first][0], id),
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
    story = RecordingGuide.get(source);
    $("question").textContent = story?.title ?? data.name;
    $("watch").textContent =
      story?.watch ??
      "Select a body or drag the playhead to a decision. The two panels show the same moment.";
    $("watch-now").hidden = !story;
    $("read-study").parentElement.hidden = !story;
    $("illustrated").hidden = !story || story.study === 80;
    if (story) {
      $("read-study").textContent = "Read study " + story.study + " →";
      $("read-study").href = "index.html#study-" + story.study;
    }
    for (const el of document.querySelectorAll("[data-file]"))
      el.setAttribute("aria-pressed", String(el.dataset.file === loaded));
    $("field-controls").hidden = !data.field && !data.rings;
    const choices = [];
    if (story?.study === 80) choices.push(option("Feeding tips", "portrait"));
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
    $("project").checked = true;
    $("field-mode").value =
      story?.study === 80
        ? "portrait"
        : data.optics && !data.initialField
          ? "ring-0"
          : data.field
            ? "map"
            : "off";
    bearings();
    selected = null;
    $("panels").replaceChildren();
    const ids = new Set();
    panels = data.panels.map((entry, i) => {
      const root = $("panel").content.firstElementChild.cloneNode(true);
      root.querySelector("h2").textContent =
        story?.study === 6
          ? ["Direct hits in training", "Crowds blocked hits"][i]
          : entry.title;
      const interpret = root.querySelector(".interpret");
      interpret.hidden = !story;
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
        const { local, spec, projected, mode } = viewMode();
        if (mode === "portrait") return;
        if (local && !projected) {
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
        interpret,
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
      ...[...ids]
        .sort((a, b) => {
          const n = data.populations?.length ?? 1;
          return (a % n) - (b % n) || a - b;
        })
        .map((id) =>
          option(
            data.populations
              ? Recording.identity(data.populations, id)
              : "#" + id,
            id,
          ),
        ),
    );
    $("error").hidden = true;
    $("note").textContent =
      story?.study === 80
        ? "The central ring shows energy before each decision. A full ring holds 12 units. After a meal the patch refills a quarter of its missing food per step. Choose Full field to see the ground or Opening probability to see the brain’s preferences."
        : data.note;
    $("state").textContent =
      panels[0].frames.length +
      " frames · " +
      (data.periodic ? "Opposite edges meet" : "Fixed window");
    $("definitions").hidden = source === "local" && !data.guide?.length;
    $("guide").replaceChildren(...(data.guide || []).map((s) => label("p", s)));
    $("movement").hidden = Boolean(data.guide?.length);
    $("metric").replaceChildren(...data.metrics.map((s, i) => option(s, i)));
    $("landmarks").replaceChildren(
      ...(
        data.landmarks ||
        (story?.study === 6
          ? [
              [0, "Shared start"],
              [32, "32 steps"],
              [144, "Later"],
              [192, "End"],
            ]
          : [])
      ).map(([tick, name]) => {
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
    for (const el of document.querySelectorAll("[data-file]"))
      el.disabled = false;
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
  async function load(file, tick = null) {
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
      const position = panels[0].frames.findIndex(
        (row) => String(row[0]) === tick,
      );
      if (position >= 0) {
        seek(position);
        locationKey.searchParams.set("tick", tick);
      } else {
        locationKey.searchParams.delete("tick");
      }
      window.history.replaceState(null, "", locationKey);
      $("recording").querySelector('option[value="local"]')?.remove();
    } catch (e) {
      if (now === request) error(e.message);
    }
  }
  $("recording").onchange = (e) => load(e.target.value);
  for (const el of document.querySelectorAll("[data-file]")) {
    el.disabled = true;
    el.onclick = () => {
      $("recording").value = el.dataset.file;
      load(el.dataset.file);
    };
  }
  $("metric").onchange = draw;
  $("focus").onchange = (e) =>
    follow(e.target.value === "" ? null : Number(e.target.value));
  $("trails").onchange = draw;
  $("symbols").onchange = draw;
  $("field-mode").onchange = () => {
    bearings();
    draw();
  };
  $("bearing").onchange = draw;
  $("project").onchange = draw;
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
  $("watch-now").onclick = () => {
    if (!story) return;
    seek(panels[0].frames.findIndex((row) => row[0] === story.start));
    $("play").click();
    const area = $("panels").getBoundingClientRect();
    if (area.bottom > innerHeight || area.top < 0)
      $("panels").scrollIntoView({ block: "center" });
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
      const params = new URLSearchParams(location.search);
      const requested = params.get("record");
      const current = items.find((r) => r.file === requested) || items[0];
      $("recording").value = current.file;
      return load(
        current.file,
        requested === current.file ? params.get("tick") : null,
      );
    })
    .catch((e) => error(e.message));
})();
