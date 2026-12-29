"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const TAU = 2 * Math.PI;
  const light = "#f7f7ed";
  const clamp = (x) => Math.min(1, Math.max(0, x));
  const mix = (from, to, amount) =>
    "rgb(" +
    from.map((v, i) => Math.round(v + (to[i] - v) * clamp(amount))).join(",") +
    ")";
  const tint = (x) => mix([19, 52, 57], [157, 245, 206], x);
  const pct = (x) => (100 * x).toFixed(1) + "%";
  const probability = (x) =>
    x < 0.001 ? "&lt;0.1%" : x > 0.999 ? "&gt;99.9%" : pct(x);
  const treatments = {
    visible:
      "Only the injured recipient dims. Move the slider to change how much light its surface reflects.",
    constant:
      "Both recipients keep their original brightness. One is still injured.",
    reverse:
      "The intact recipient dims instead. The real injury stays where it was.",
    unrelated:
      "Both moving discs look different from the materials offered later. R follows the physical material.",
    rotated:
      "The recipients appear a quarter turn away from their original positions after contact.",
    offset:
      "Both incoming paths move sideways by 0.18 units. The discs still reach their recipients.",
    erase: "The private memory matrix is cleared just before the final frame.",
    exchange:
      "The observers trade only their private memory matrices just before the offer.",
  };
  const stages = [
    [
      "Approach.",
      "Two discs travel away from the central observer. Each is heading toward a different recipient.",
    ],
    [
      "Contact.",
      "This is the last image before both recipients absorb a disc. Neither has been hurt yet.",
    ],
    [
      "First response.",
      "Compare the two recipients marked R. The same material left one intact in A and caused injury in B.",
    ],
    [
      "Second response.",
      "The coatings still reflect the same amount of light as in frame 3. Only sensor noise changes.",
    ],
    [
      "Delay.",
      "The scene is gone. All six bands now contain sensor noise alone.",
    ],
    [
      "Delay.",
      "The two observers receive identical noise. Their memories can still differ.",
    ],
    [
      "Before the offer.",
      "The last empty frame arrives. A memory edit, if selected, takes effect immediately after this.",
    ],
    [
      "First offer.",
      "Every reading is identical across the two eyes. The observer now makes the only choice that affects its own body.",
    ],
  ];
  const cache = new Map();
  let result,
    request = 0,
    following = true,
    timer = null;
  const defaults = {
    training: "paired",
    seed: "237102",
    world: "1",
    arm: "visible",
    dim: "80",
    frame: "3",
  };
  for (let seed = 237101; seed <= 237112; seed++)
    $("seed").add(
      new Option(seed === 237101 ? seed + " · Pilot" : String(seed), seed),
    );
  for (let i = 1; i <= 16; i++) $("world").add(new Option(i + " of 16", i));

  function initialize(search) {
    for (const [name, value] of Object.entries(defaults)) {
      const el = $(name),
        v = search.get(name);
      const valid = el.options
        ? Array.from(el.options).some((option) => option.value === v)
        : /^\d+$/.test(v) &&
          Number(v) >= Number(el.min) &&
          Number(v) <= Number(el.max);
      el.value = valid ? v : value;
    }
    const ray = Number(search.get("ray"));
    following = !(Number.isInteger(ray) && ray >= 1 && ray <= 64);
    if (!following) $("ray").value = ray;
  }
  function save() {
    const q = new URLSearchParams();
    for (const [k, v] of Object.entries(defaults))
      if ($(k).value !== v) q.set(k, $(k).value);
    if (!following) q.set("ray", $("ray").value);
    const url = location.pathname + (q.size ? "?" + q : "") + location.hash;
    if (location.href !== new URL(url, location.href).href)
      history.replaceState(null, "", url);
  }
  function stop() {
    clearInterval(timer);
    timer = null;
    $("play").textContent = "Play";
  }
  function chooseRay(ray) {
    following = false;
    $("ray").value = ray + 1;
    showFrame();
  }
  function focus(frame) {
    const k = result.world.index[0];
    const object =
      frame.surfaces[8] || frame.surfaces[1 + k] || frame.surfaces[3 + k];
    const [x, y] = object ? object.center : result.world.receivers[k];
    return (64 + Math.round((Math.atan2(y, x) * 64) / TAU)) % 64;
  }

  function panorama(canvas, frame, selected, world) {
    const ctx = canvas.getContext("2d");
    ctx.setTransform(1, 0, 0, 1, canvas.width / 2, canvas.height / 2);
    ctx.clearRect(-390, -360, 780, 720);
    const r = 314,
      unit = r / 2.2;
    function ring(x, y, radius, color, width, fill) {
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, TAU);
      if (fill) {
        ctx.fillStyle = fill;
        ctx.fill();
      }
      if (width) {
        ctx.strokeStyle = color;
        ctx.lineWidth = width;
        ctx.stroke();
      }
    }
    function line(x, y, u, v, color, width) {
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(u, v);
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.stroke();
    }
    ring(0, 0, r, "#557673", 1.7, "#113438");
    ctx.setLineDash([5, 7]);
    ring(0, 0, 1.15 * unit, "#41615f", 1.6);
    ctx.setLineDash([]);
    for (let i = 0; i < 64; i++) {
      const theta = (i * TAU) / 64;
      const dx = Math.cos(theta),
        dy = -Math.sin(theta);
      const id = frame.ids[i],
        obj = frame.surfaces[id];
      let d = r;
      if (obj) {
        const [x, y] = obj.center;
        const along = x * dx - y * dy,
          cross = x * dy + y * dx;
        d =
          unit * (along - Math.sqrt(Math.max(0, obj.radius ** 2 - cross ** 2)));
      }
      const active = i === selected;
      const color = active ? "#f9cf76" : id ? "#8bcbb7" : "#355559";
      line(0, 0, d * dx, d * dy, color, active ? 4.8 : id ? 2.4 : 1.15);
      const outer = r + (active ? 19 : i % 8 === 0 ? 13 : 6);
      line(
        (r + 3) * dx,
        (r + 3) * dy,
        outer * dx,
        outer * dy,
        active ? "#f9cf76" : "#668b85",
        active ? 5 : 2,
      );
    }
    let tag;
    frame.surfaces.forEach((obj) => {
      if (!obj) return;
      const { center, bands, index, kind } = obj;
      const x = center[0] * unit,
        y = -center[1] * unit,
        radius = obj.radius * unit;
      const color =
        "rgb(" +
        [0, 1, 2]
          .map((b) => Math.round((255 * (bands[b] + bands[b + 3])) / 2))
          .join(",") +
        ")";
      const recipient = kind === "recipient";
      const back = kind === "surface";
      ring(x, y, radius, back ? "#789b94" : light, back ? 1.4 : 2.8, color);
      if (recipient) ring(x, y, radius + 6, "#c7e4d9", 1.7);
      if (kind === "material") {
        const [vx, vy] = world.velocity[index].map((v) => v * 5);
        line(
          x - vx * 20,
          y + vy * 20,
          x - vx * 46,
          y + vy * 46,
          "#d3e5de",
          2.5,
        );
      }
      if (
        !back &&
        index === world.index[0] &&
        (!recipient || !frame.surfaces[index + 1])
      )
        tag = { x, y, radius };
    });
    ring(0, 0, 0.09 * unit, "#98efcd", 3.5, "#102729");
    ring(0, 0, 5, null, 0, "#98efcd");
    if (tag) {
      const { x, y, radius } = tag;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.font = "bold 28px monospace";
      const len = Math.hypot(x, y);
      const dx = -y / len,
        dy = x / len;
      const side = radius + 33;
      const a = x + dx * side,
        b = y + dy * side;
      ring(a, b, 19, "#f9e8b7", 1.5, "#112e33");
      ctx.fillStyle = "#f9e8b7";
      ctx.fillText("R", a, b + 1);
    }
    const total = frame.ids.filter((id) => id > 0).length;
    canvas.setAttribute(
      "aria-label",
      total +
        " of 64 bearings meet a surface. Selected ray " +
        (selected + 1) +
        " sees " +
        surfaceName(frame, selected).toLowerCase() +
        ".",
    );
  }
  function surfaceName(frame, ray) {
    return (
      {
        material: "Moving disc",
        recipient: "Recipient",
        probe: "Offer",
        surface: "Background surface",
      }[frame.surfaces[frame.ids[ray]]?.kind] || "Open space"
    );
  }
  function heat(canvas, frame, selected) {
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#0b2227";
    ctx.fillRect(0, 0, 1024, 124);
    for (let i = 0; i < 64; i++) {
      frame.image[i].forEach((reading, b) => {
        ctx.fillStyle = tint(reading);
        ctx.fillRect(16 * i + 1, b * 16 + 1, 14, 14);
      });
      ctx.fillStyle = mix(
        [31, 60, 65],
        [255, 201, 120],
        Math.sqrt(frame.writes[i]),
      );
      ctx.fillRect(16 * i + 1, 104, 14, 17);
    }
    ctx.strokeStyle = "#ffdd94";
    ctx.lineWidth = 3;
    ctx.strokeRect(selected * 16 + 1.5, 1.5, 13, 121);
  }
  function matrix(parent, links, scale) {
    const grid = document.createElement("div");
    grid.className = "matrix";
    grid.setAttribute("role", "img");
    grid.setAttribute(
      "aria-label",
      "Private matrix at the offer with 12 keys and four values",
    );
    for (let i = 0; i < 4; i++)
      links.forEach((v, j) => {
        const cell = document.createElement("span");
        cell.style.background = mix(
          [255, 255, 252],
          v[i] >= 0 ? [0, 105, 87] : [170, 70, 26],
          Math.abs(v[i]) / scale,
        );
        cell.title =
          "Key " + (j + 1) + " · Value " + (i + 1) + " · " + v[i].toFixed(5);
        grid.append(cell);
      });
    const note = document.createElement("p");
    note.innerHTML = "<strong>Memory at the offer</strong>12 keys × 4 values";
    parent.replaceChildren(grid, note);
  }
  function showFrame() {
    if (!result) return;
    const t = Number($("frame").value) - 1;
    $("count").textContent = "Frame " + (t + 1) + " / 8";
    const [title, note] = stages[t];
    $("phase").textContent = title;
    $("now").textContent = note;
    if (following) $("ray").value = 1 + focus(result.histories[0][t]);
    const ray = Number($("ray").value) - 1;
    $("direction").textContent =
      "Ray " + (ray + 1) + " · " + ((ray * 360) / 64).toFixed(1) + "°";
    $("follow").setAttribute("aria-pressed", String(following));
    for (let i = 0; i < 2; i++) {
      const frame = result.histories[i][t];
      panorama($("scene" + i), frame, ray, result.world);
      heat($("eye" + i), frame, ray);
      const bands = frame.image[ray].map((v) => v.toFixed(2)).join(" ");
      $("values" + i).innerHTML =
        "<b>" +
        surfaceName(frame, ray) +
        "</b> · " +
        bands +
        "<br>Write " +
        pct(frame.writes[ray]) +
        " · Motor attention " +
        pct(frame.attention[ray]);
    }
    save();
  }

  function drawOutcome() {
    const { world, outcomes, histories, referenceKey } = result;
    const pigment = world.materials[world.index[0]];
    $("offer").replaceChildren(
      ...pigment.map((v, i) => {
        const el = document.createElement("span");
        el.style.background = tint(v);
        el.style.color = v > 0.52 ? "#102d2b" : "#fff";
        el.textContent = v.toFixed(2);
        el.title = "Optical band " + (i + 1);
        return el;
      }),
    );
    const error = Math.max(...outcomes.map((x) => Math.abs(x.p - x.archived)));
    if (
      referenceKey &&
      (error > 1e-5 || outcomes.some((x) => x.open !== world.draw < x.archived))
    )
      throw new Error("Decision no longer matches the published trial");
    $("choices").innerHTML = outcomes
      .map(({ p, open, net }, i) => {
        const action = open ? "Opened" : "Closed";
        const gain = net === 1 ? "+1" : net === -1 ? "−1" : "0";
        return `<div class="result"><div class="offer-line"><strong>${i ? "B" : "A"} · ${action} (${gain})</strong><b title="${p}">${probability(p)} open</b></div>
        <div class="rail"><span style="width:${100 * p}%"></span><i style="left:${100 * world.draw}%"></i></div></div>`;
      })
      .join("");
    $("draw").textContent =
      "It opens when the bar passes the shared random draw (" +
      pct(world.draw) +
      ").";
    $("edit").textContent = treatments[$("arm").value];
    if ($("arm").value === "visible" && Number($("dim").value) === 0)
      $("edit").textContent = treatments.constant;
    $("match").textContent = referenceKey
      ? "Both choices match the archived trial."
      : "Custom light level · New prediction";
    $("match").classList.toggle("custom", !referenceKey);
    const matrices = histories.map((rows) => rows[7].before);
    const scale = Math.max(1e-8, ...matrices.flat(2).map(Math.abs));
    matrices.forEach((m, i) => matrix($("memory" + i), m, scale));
  }
  function refresh() {
    if (!cache.has($("seed").value)) return;
    const hidden = $("arm").value === "constant";
    $("dim").disabled = hidden;
    if (hidden) $("dim").value = 0;
    $("amount").textContent = $("dim").value + "%";
    result = Witness.replay(
      cache.get($("seed").value),
      $("training").value,
      Number($("world").value) - 1,
      $("arm").value,
      Number($("dim").value),
    );
    drawOutcome();
    showFrame();
    $("reading").hidden = false;
    $("notice").hidden = true;
  }
  async function load() {
    stop();
    result = null;
    const token = ++request;
    const seed = $("seed").value;
    try {
      if (!cache.has(seed)) {
        $("reading").hidden = true;
        $("notice").hidden = false;
        $("notice").textContent = "Loading observers " + seed + "…";
        const response = await fetch("witness/" + seed + ".json");
        if (!response.ok) throw new Error("Recording unavailable");
        const data = await response.json();
        if (String(data.seed) !== seed || data.worlds.length !== 16)
          throw new Error("Wrong recording");
        cache.set(seed, data);
      }
      if (token === request) refresh();
    } catch (e) {
      if (token !== request) return;
      cache.delete(seed);
      $("reading").hidden = true;
      $("notice").hidden = false;
      $("notice").textContent =
        e.message + ". Check the connection or select another pair.";
    }
  }
  $("seed").onchange = load;
  $("training").onchange = $("world").onchange = refresh;
  $("arm").onchange = () => {
    $("dim").value = 80;
    refresh();
  };
  $("dim").oninput = refresh;
  $("frame").oninput = () => {
    stop();
    showFrame();
  };
  $("play").onclick = () => {
    if (timer !== null) return stop();
    if ($("frame").value === "8") $("frame").value = 1;
    $("play").textContent = "Pause";
    showFrame();
    timer = setInterval(() => {
      $("frame").value = Number($("frame").value) + 1;
      showFrame();
      if ($("frame").value === "8") stop();
    }, 900);
  };
  $("ray").oninput = () => chooseRay(Number($("ray").value) - 1);
  $("follow").onclick = () => {
    following = true;
    showFrame();
  };
  for (let i = 0; i < 2; i++) {
    $("scene" + i).onclick = (event) => {
      const { left, top, width, height } =
        event.currentTarget.getBoundingClientRect();
      const angle = Math.atan2(
        top + height / 2 - event.clientY,
        event.clientX - left - width / 2,
      );
      chooseRay((64 + Math.round((angle * 64) / TAU)) % 64);
    };
    $("eye" + i).onclick = (event) => {
      const { left, width } = event.currentTarget.getBoundingClientRect();
      chooseRay(
        Math.min(63, Math.floor(64 * clamp((event.clientX - left) / width))),
      );
    };
  }
  $("reset").onclick = () => {
    initialize(new URLSearchParams());
    load();
  };
  initialize(new URLSearchParams(location.search));
  load();
})();
