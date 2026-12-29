const $ = (id) => document.getElementById(id);
const text = (id, v) => {
  if ($(id).textContent !== String(v)) $(id).textContent = v;
};
const E = Ecosystem,
  models = { policies, contact: contactWeights },
  tau = Math.PI * 2;
const family = ColonyFamily.start(95, models, 36);
const familyOptions = new URLSearchParams(location.search);
const transfer = familyOptions.get("start") === "copy";
const switchAtBirth = familyOptions.get("danger") === "blue";
let world = ColonyFamily.branch(family, {
    copy: transfer,
    flip: switchAtBirth,
  }).world,
  selected = family.child,
  tool = "inspect",
  playing = true,
  rate = 1,
  zoom = true,
  background,
  camera,
  inView = false;
const isPebble = (a) =>
  world.seed === 95 &&
  a?.id === family.child &&
  a.parent === family.parent &&
  world.tick - a.age === ColonyFamily.birth;
const nick = (a) => (isPebble(a) ? "Pebble" : "#" + a.id);
let last = 0,
  acc = 0,
  dirty = true,
  lastUI = 0,
  lastList = "",
  lastLog = null;
const pct = (x) => Math.round(x * 100) + "%";
const hue = (x) => (x === 1 ? "coral" : "blue");
const active = () => world.agents.find((a) => a.id === selected);
const water = new Image();
water.onload = () => {
  dirty = true;
};
water.src = "pond.webp";
const palette = ["#529b67", "#bf6d5e", "#db763f", "#5687cf"];
let previous = new Map();
function interpolate(a) {
  const p = previous.get(a.id);
  if (!p || !playing || rate !== 1) return a;
  const fraction = acc / 100;
  const turn = a.heading - p.heading;
  return {
    ...a,
    x: p.x + (a.x - p.x) * fraction,
    y: p.y + (a.y - p.y) * fraction,
    heading: p.heading + Math.atan2(Math.sin(turn), Math.cos(turn)) * fraction,
  };
}
function render() {
  const s = world,
    focus = active() ? interpolate(active()) : null,
    [c, w, h] = canvas($("water"));
  const scale = (w / E.W) * (zoom && focus ? (w < 490 ? 3.35 : 2.55) : 1);
  let left =
    zoom && focus
      ? Math.max(0, Math.min(E.W - w / scale, focus.x - w / scale / 2))
      : 0;
  let top =
    zoom && focus
      ? Math.max(0, Math.min(E.H - h / scale, focus.y - h / scale / 2))
      : 0;
  // Dampen only the camera. Movement and contact remain in world coordinates.
  if (
    zoom &&
    rate === 1 &&
    inView &&
    playing &&
    camera?.scale === scale &&
    camera.id === selected
  ) {
    const k = 1 - Math.exp(-Math.max(0, performance.now() - camera.time) / 95);
    left = Encounter.mix(camera.left, left, k);
    top = Encounter.mix(camera.top, top, k);
  }
  camera = { scale, left, top, id: selected, time: performance.now() };
  if (
    !water.naturalWidth &&
    (!background || background.width !== Math.round(w) * 2)
  )
    background = habitat(Math.round(w), Math.round(h));
  c.save();
  c.scale(scale, scale);
  c.translate(-left, -top);
  c.drawImage(water.naturalWidth ? water : background, 0, 0, E.W, E.H);
  const t = (s.tick + (playing ? acc / 100 : 0)) / 10;
  const onCamera = (p) =>
    p.x > left - 0.35 &&
    p.x < left + w / scale + 0.35 &&
    p.y > top - 0.35 &&
    p.y < top + h / scale + 0.35;
  const layer = $("layer").value;
  c.fillStyle = "rgba(8,17,47," + 0.65 * (1 - s.light) + ")";
  c.fillRect(0, 0, E.W, E.H);
  if (layer === "scent")
    s.scent.forEach((v, i) => {
      if (v < 0.0001) return;
      c.fillStyle =
        "rgba(251,195,96," + Math.min(0.82, Math.sqrt(v) * 1.15) + ")";
      c.fillRect(
        ((i % E.NX) * E.W) / E.NX,
        (Math.floor(i / E.NX) * E.H) / E.NY,
        E.W / E.NX + 0.001,
        E.H / E.NY + 0.001,
      );
    });
  for (const r of s.rocks) {
    oval(c, r.x + 0.04, r.y + 0.06, r.r, r.r, "#0c2e32b0");
    oval(c, r.x, r.y, r.r, r.r, "#254747");
    oval(c, r.x - 0.018, r.y - 0.03, r.r * 0.92, r.r * 0.86, "#4b6960", -0.4);
    oval(c, r.x - 0.04, r.y - 0.04, r.r * 0.77, r.r * 0.68, "#3c5954", -0.4);
    for (let i = 1; i < 6; i++)
      oval(
        c,
        r.x + Math.cos(i * 2.4) * r.r * 0.6,
        r.y + Math.sin(i * 2.4) * r.r * 0.63,
        0.036,
        0.017,
        "#8fb47f65",
        i * 0.8,
      );
  }
  for (const p of s.plants) {
    if (!onCamera(p) || p.mass < 0.003) continue;
    Encounter.berry(
      c,
      p.x,
      p.y,
      0.143 * Math.sqrt(p.mass),
      p.flavor ? 0 : 1,
      t,
    );
  }
  if (focus) {
    if (layer === "vision") {
      c.beginPath();
      for (let i = 0; i < 150; i++) {
        const a = (tau * i) / 150,
          dx = Math.cos(a),
          dy = Math.sin(a);
        let d = focus.vision;
        for (const r of s.rocks) {
          const x = r.x - focus.x,
            y = r.y - focus.y,
            t = x * dx + y * dy,
            q = r.r * r.r - (x * dy - y * dx) ** 2;
          if (q >= 0 && t > 0) d = Math.min(d, Math.max(0, t - Math.sqrt(q)));
        }
        c.lineTo(focus.x + d * dx, focus.y + d * dy);
      }
      c.closePath();
      c.fillStyle = "#b6f4cb24";
      c.fill();
      c.lineWidth = 0.011;
      c.strokeStyle = "#c4f39bac";
      c.stroke();
      if (focus.goal) {
        c.beginPath();
        c.moveTo(focus.x, focus.y);
        c.lineTo(...focus.goal);
        c.strokeStyle = "#ffdc84";
        c.stroke();
      }
    }
    c.beginPath();
    c.strokeStyle = "#e3fbdbad";
    c.setLineDash([0.016, 0.042]);
    c.lineWidth = 0.017;
    for (const p of focus.trail.slice(-19)) c.lineTo(...p);
    c.lineTo(focus.x, focus.y);
    c.stroke();
  }
  c.setLineDash([]);
  for (const v of s.visitors.map(interpolate)) {
    if (!onCamera(v)) continue;
    if (v.cool > 0) c.globalAlpha = 0.7;
    else if (v.hue === s.danger)
      Encounter.dot(c, v.x, v.y, 0.16, null, "#ffad65", 0.012);
    const bite =
      v.cool === 50 &&
      s.agents.some(
        (a) => a.pain === 0.7 && E.dist(a, v) < 0.132 && v.hue === s.danger,
      );
    VisitorView.visitor(
      c,
      v.x,
      v.y,
      v.heading,
      0.122,
      v.hue === 1,
      t + v.id,
      bite,
    );
    c.globalAlpha = 1;
  }
  const group = s.agents.filter((a) => a.id !== selected).map(interpolate);
  if (focus) group.push(focus);
  for (const a of group) {
    if (!onCamera(a)) continue;
    if (a.pain > 0.18) oval(c, a.x, a.y, 0.22, 0.22, "#fd754273");
    const size = 0.005 + 0.002 * Math.min(1, a.age / 190);
    if (layer === "stress" || layer === "lines") {
      const tint =
        layer === "lines"
          ? "hsl(" + a.lineage * 137.5 + " 75% 72%)"
          : "hsl(" + (113 - 110 * a.brain.stress) + " 80% 70%)";
      animal(c, a.x, a.y, a.heading, true, tint, t + a.id, size);
    } else
      Encounter.swimmer(
        c,
        isPebble(a) ? 1 : 6,
        a.x,
        a.y,
        a.heading,
        size * 15,
        t,
        {
          hurt: a.pain > 0.2,
          eating: a.food > 0.05,
          effort: Math.min(1, Math.hypot(a.vx, a.vy) / 0.078),
          stroke: t * 6 + a.id,
        },
      );
    if (a.id === selected)
      Encounter.dot(c, a.x, a.y, 0.22, null, "#f6fff4", 0.014);
  }
  c.restore();
  if (focus) {
    const x = scale * (focus.x - left),
      y = scale * (focus.y - top),
      contact = focus.experience[0];
    const event =
      contact && s.tick - contact.tick < 13
        ? contact.hurt
          ? " · bitten!"
          : " · safe touch"
        : focus.age < 12 && focus.parent
          ? " · newborn"
          : focus.food > 0
            ? " · eating"
            : "";
    const color = event.includes("bitten")
      ? "#ffcfb4"
      : event.includes("eating")
        ? "#eeffb5"
        : "#fffbe6";
    const above = y > 0.22 * scale + 40;
    Encounter.tag(
      c,
      x,
      y + (0.22 * scale + 19) * (above ? -1 : 1),
      nick(focus) + event,
      color,
      "#152d2a",
      w < 500 ? 12 : 14,
      above,
    );
  }
}
function plot(el, rows, colors, maximum, length) {
  const [c, w, h] = canvas($(el));
  c.clearRect(0, 0, w, h);
  c.fillStyle = "#e7ece5";
  for (let i = 0; i <= 4; i++) c.fillRect(0, 2 + (i * (h - 4)) / 4, w, 1);
  for (const [i, color] of colors.entries()) {
    c.strokeStyle = color;
    c.lineWidth = 2;
    c.beginPath();
    rows.forEach((r, j) =>
      c.lineTo((j * w) / (length - 1), h - 2 - ((h - 4) * r[i]) / maximum),
    );
    c.stroke();
  }
}
const meterNames = ["Energy", "Health", "Alarm", "Stress"];
meterNames.forEach((name, i) => {
  const div = document.createElement("div");
  div.className = "meter";
  div.innerHTML =
    '<div class="row small"><span>' +
    name +
    '</span><strong id="m' +
    i +
    '"></strong></div><div class="bar"><b id="bar' +
    i +
    '"></b></div>';
  $("meters").append(div);
  $("bar" + i).style.background = palette[i];
});
function ui() {
  const s = world,
    a = active();
  text("day", "Day " + (1 + Math.floor(s.tick / E.DAY)) + " · " + s.tick);
  text(
    "weather",
    s.light < 0.55 ? "Night" : s.light > 0.8 ? "Daylight" : "Twilight",
  );
  text("population", s.agents.length + " living");
  text("generation", "Gen " + s.generation);
  text("danger", "Bites · " + hue(s.danger));
  text("nutrition", "Rich food · " + (s.good ? "plum" : "gold"));
  text("seed", "Seed " + s.seed);
  for (const key of ["births", "deaths", "bites"]) text(key, s[key]);
  text("lines", new Set(s.agents.map((x) => x.lineage)).size);
  const ids = s.agents.map((x) => x.id).sort((x, y) => x - y);
  if (lastList !== ids.join(",")) {
    lastList = ids.join(",");
    $("who").replaceChildren(...ids.map((id) => new Option("#" + id, id)));
  }
  $("who").value = String(selected);
  $("personal").hidden = !a;
  text(
    "action-note",
    a
      ? describe(s, a)
      : "This colony has no survivors. Add a forager or load an earlier save.",
  );
  text(
    "identity",
    a
      ? "Age " +
          a.age +
          " ticks · generation " +
          a.generation +
          " · " +
          a.births +
          " offspring"
      : "Colony extinct. Add a forager or restore a save.",
  );
  if (a) {
    [a.energy, a.health, a.brain.alarm, a.brain.stress].forEach((v, i) => {
      text("m" + i, pct(v));
      $("bar" + i).style.width = pct(v);
    });
    plot("trace", a.signals, [palette[2], palette[3], palette[0]], 1, 90);
    text("sense", a.tracking ?? "—");
    const v = s.visitors.find((x) => x.id === a.focus);
    text("focus", v ? hue(v.hue) + " #" + v.id : "None");
    text("risk", [1, -1].map((h) => pct(E.risk(s, a, h))).join(" / "));
    text("taste", a.taste.map(pct).join(" / "));
    text(
      "contacts",
      a.experience
        .slice(0, 3)
        .map(
          (e) => e.tick + " · " + hue(e.cue) + (e.hurt ? " bite" : " contact"),
        )
        .join("\n") || "No contact yet",
    );
    text(
      "genetics",
      "Founder #" +
        a.lineage +
        " · " +
        (a.parent ? "parent #" + a.parent : "founding generation") +
        "\nPolicy " +
        a.policy +
        "\n" +
        Object.entries(a.genes)
          .map(([k, v]) => k + "  " + v.toFixed(3))
          .join(" · "),
    );
  }
  const rows = s.history.slice(-90).map((r) => [r.count, r.biomass]);
  plot(
    "census",
    rows,
    [palette[0], "#cd9934"],
    Math.max(40, ...rows.flat()),
    90,
  );
  if (lastLog !== s.events[0]) {
    lastLog = s.events[0];
    $("journal").replaceChildren(
      ...s.events.slice(0, 20).map((e) => {
        const li = document.createElement("li"),
          at = document.createElement("time");
        at.textContent = e.tick;
        li.append(at, e.message);
        return li;
      }),
    );
  }
}
function describe(s, a) {
  const name = nick(a);
  const touch = a.experience[0];
  const danger = a.memory.last;
  if (a.age === 0 && a.parent)
    return (
      name +
      " has just been born. Parent #" +
      a.parent +
      " passed on a movement network. " +
      (danger
        ? "We also copied the warning about " + hue(danger) + "."
        : "This newborn starts without a bite memory.")
    );
  if (touch && s.tick - touch.tick <= 22)
    return (
      name +
      (touch.hurt ? " was bitten by a " : " had a harmless touch from a ") +
      hue(touch.cue) +
      " visitor." +
      (danger
        ? " The last bite on record was " + hue(danger) + "."
        : " No bite on record.")
    );
  if (a.births && s.tick - a.lastBirth <= 35) {
    const baby = s.agents.find(
      (b) => b.parent === a.id && b.age === s.tick - a.lastBirth,
    );
    if (baby)
      return (
        name +
        " just gave birth to #" +
        baby.id +
        ". Select #" +
        baby.id +
        " to check what the newborn remembers."
      );
  }
  const v = s.visitors.find((v) => v.id === a.focus);
  const eating = a.food > 0;
  const move = eating
    ? " is feeding."
    : a.tracking === "sight"
      ? " can see a food patch."
      : a.tracking === "scent"
        ? " can smell food out of sight."
        : " is exploring.";
  if (v)
    return (
      name +
      move +
      " The brain is tracking the " +
      hue(v.hue) +
      " visitor." +
      (a.recall > 0.5 ? " Its color matches a warning." : "")
    );
  return name + move + " No visitor is in view.";
}
function update() {
  if (!active()) selected = world.agents[0]?.id ?? null;
  render();
  ui();
  dirty = false;
}
function animate(now) {
  if (inView && playing) {
    acc += Math.min(200, now - last) * rate;
    while (acc >= 100) {
      if (rate === 1)
        previous = new Map(
          [...world.agents, ...world.visitors].map((a) => [
            a.id,
            { x: a.x, y: a.y, heading: a.heading },
          ]),
        );
      E.tick(world, models);
      acc -= 100;
      dirty = true;
    }
  }
  last = now;
  if (dirty && now - lastUI > 33) {
    update();
    lastUI = now;
  } else if (inView && playing && rate === 1) render();
  requestAnimationFrame(animate);
}
function play(on) {
  playing = on;
  previous.clear();
  dirty = true;
  text("pause", on ? "Ⅱ" : "▶");
  $("pause").setAttribute("aria-label", on ? "Pause" : "Play");
}
function choose(which, el) {
  $(which)
    .querySelectorAll("button")
    .forEach((b) => b.setAttribute("aria-pressed", b === el));
}
function change(worldState, follow = null) {
  previous.clear();
  world = worldState;
  selected = follow ?? world.agents[0]?.id ?? null;
  acc = 0;
  $("memory").value = world.mode;
  $("growth").value = world.growth;
  $("mutation").checked = world.mutation;
  $("freeze").checked = world.freeze;
  text("factor", world.growth.toFixed(1) + "×");
  update();
}
$("who").onchange = (e) => {
  selected = +e.target.value;
  dirty = true;
};
$("layer").onchange = () => (dirty = true);
$("pause").onclick = () => play(!playing);
$("step").onclick = () => {
  play(false);
  E.tick(world, models);
  update();
};
$("zoom").onclick = () => {
  zoom = !zoom;
  text("zoom", zoom ? "Zoom −" : "Zoom +");
  dirty = true;
};
$("rates").onclick = (e) => {
  if (e.target.tagName !== "BUTTON") return;
  choose("rates", e.target);
  rate = parseInt(e.target.textContent);
  play(true);
};
$("tools").onclick = (e) => {
  if (!e.target.dataset.tool) return;
  choose("tools", e.target);
  tool = e.target.dataset.tool;
  text(
    "hint",
    tool === "inspect"
      ? "Select any swimmer to follow its life. The orange ring shows which visitors can bite."
      : "Click open water to place. Select Inspect when done.",
  );
};
$("water").onclick = (e) => {
  const rect = $("water").getBoundingClientRect();
  const p = {
    x: (e.clientX - rect.left) / camera.scale + camera.left,
    y: (e.clientY - rect.top) / camera.scale + camera.top,
  };
  const nearest = world.agents
    .slice()
    .sort((a, b) => E.dist(a, p) - E.dist(b, p))[0];
  text("message", "");
  if (tool === "inspect") {
    if (nearest) selected = nearest.id;
  } else if (world.rocks.some((r) => E.dist(p, r) < r.r + 0.07))
    text("message", "Choose open water.");
  else if (tool === "food") {
    if (!E.plant(world, p)) text("message", "Food patch limit reached.");
  } else if (tool === "prey") {
    const a = E.spawn(world, p);
    if (a) selected = a.id;
    else text("message", "Population limit reached.");
  } else if (world.visitors.length < 20)
    E.visitor(world, p, tool === "coral" ? 1 : -1);
  else text("message", "Visitor limit reached.");
  update();
};
$("freeze").onchange = (e) => (world.freeze = e.target.checked);
$("flip").onclick = () => {
  E.reverse(world);
  update();
};
$("diet").onclick = () => {
  world.good = 1 - world.good;
  E.log(world, "Food values switched");
  update();
};
$("mutation").onchange = (e) => (world.mutation = e.target.checked);
$("memory").onchange = (e) => {
  world.mode = e.target.value;
  E.log(world, "Memory · " + e.target.selectedOptions[0].text);
  update();
};
$("growth").oninput = (e) => {
  world.growth = +e.target.value;
  text("factor", world.growth.toFixed(1) + "×");
};
function download(data, extension) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob([data], { type: "application/octet-stream" }),
  );
  a.download = "colony-" + world.seed + "-" + world.tick + "." + extension;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}
$("save").onclick = () => {
  play(false);
  download(JSON.stringify(world), "json");
};
$("load").onclick = () => {
  play(false);
  $("upload").click();
};
$("upload").onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  try {
    if (file.size > 4000000) throw Error("This file is too large.");
    const s = E.restore(await file.text());
    change(s);
    play(false);
    text("message", "World restored. Press play to continue.");
  } catch {
    text(
      "message",
      "Could not open this world. Choose an unmodified colony JSON file.",
    );
  }
  e.target.value = "";
};
$("csv").onclick = () => {
  const keys = [
    "tick",
    "count",
    "energy",
    "speed",
    "biomass",
    "bites",
    "births",
    "deaths",
  ];
  download(
    [
      keys.join(","),
      ...world.history.map((r) => keys.map((k) => Number(r[k])).join(",")),
    ].join("\n") + "\n",
    "csv",
  );
};
let runningBefore;
$("new").onclick = () => {
  runningBefore = playing;
  play(false);
  $("worldSeed").value = (world.seed + 1) >>> 0;
  $("setup").showModal();
};
$("cancel").onclick = () => $("setup").close();
$("setup").onclose = () => play(runningBefore);
$("config").onsubmit = (e) => {
  e.preventDefault();
  change(E.create(+$("worldSeed").value, +$("count").value));
  runningBefore = true;
  text("message", "");
  $("setup").close();
};
window.addEventListener("resize", () => (dirty = true));
// Preserve the colony across navigation in this tab. File snapshots are portable.
const storageKey = "artificial-life.world.1";
window.addEventListener("pagehide", () => {
  try {
    sessionStorage.setItem(storageKey, JSON.stringify(world));
  } catch {
    /* file downloads still work */
  }
});
try {
  const previousWorld = sessionStorage.getItem(storageKey);
  if (previousWorld) {
    world = E.restore(previousWorld);
    play(false);
    text("message", "Colony restored in this tab. Press play to continue.");
  }
} catch {
  /* storage may be disabled */
}
if (
  world.tick === family.world.tick &&
  isPebble(world.agents.find((a) => a.id === family.child))
) {
  change(world, family.child);
} else change(world);
$("zoom").textContent = zoom ? "Zoom −" : "Zoom +";
if (matchMedia("(prefers-reduced-motion: reduce)").matches) play(false);
new IntersectionObserver(([entry]) => {
  inView = entry.isIntersecting;
  last = performance.now();
  dirty = true;
}).observe($("water"));
requestAnimationFrame(animate);
document.querySelector("main").inert = false;
