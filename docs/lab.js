const $ = (id) => document.getElementById(id);
const set = (id, value) => {
  $(id).textContent = value;
};
const tau = Math.PI * 2;
const pct = (v) => Math.round(100 * v) + "%";
let trial = 0,
  time = 0,
  playing = true,
  rate = 1,
  last = 0;
let dirty = true;
window.addEventListener("resize", () => {
  dirty = true;
});
let scenario = { danger: 1 },
  states,
  cache;
let weights = policies.cost4.seed2,
  report = scores.cost4.seed2;
const copy = [
  [
    "A blank memory",
    "A visitor approaches the food patch. Only a bite can write a memory. Each following test starts from this first encounter’s memory, with all other body signals reset.",
  ],
  [
    "Recognizing a past threat",
    "Replay the same approach. Try blocking recall or both hormones and watch how close the visitor gets. The network weights stay fixed.",
  ],
  [
    "A harmless lookalike",
    "The other color follows the same pursuit rule but cannot injure the forager. Swap memory cues to see the cost of a false alarm.",
  ],
];
function play(on) {
  dirty = true;
  playing = on;
  set("play", on ? "Ⅱ" : "▶");
  $("play").setAttribute("aria-label", on ? "Pause" : "Play");
}
function select(index) {
  trial = index;
  time = 0;
  const base = { ...scenario, hue: scenario.danger };
  const first = createTrial(weights, base);
  states =
    trial === 0
      ? first
      : createTrial(weights, {
          ...base,
          key: first.at(-1).memory,
          hue: trial === 1 ? base.hue : -base.hue,
          mode: $("mode").value,
          speed: 0.052 * +$("pace").value,
        });
  document.querySelectorAll("[data-trial]").forEach((b, i) => {
    b.classList.toggle("active", i === trial);
    b.setAttribute("aria-pressed", i === trial);
  });
  set("title", copy[trial][0]);
  set("desc", copy[trial][1]);
  if (trial && first.at(-1).memory === null) {
    set("title", "No injury to recall");
    set(
      "desc",
      "This forager avoided the first bite. Its memory is empty, so blocking recall has no effect. Compare another policy or start a new world.",
    );
  }
  $("visitor").style.setProperty(
    "--visitor",
    states[0].hue > 0 ? "#ff9274" : "#9eb6ff",
  );
  set(
    "stats",
    "Across 4,096 held-out lives with this policy, the dangerous visitor caused injury in " +
      report.full.bite_pct.toFixed(2) +
      "% of normal-speed danger tests, compared with " +
      report.amnesia.bite_pct.toFixed(2) +
      "% with recall blocked.",
  );
  play(true);
}
document
  .querySelectorAll("[data-trial]")
  .forEach((b) => (b.onclick = () => select(+b.dataset.trial)));
$("mode").onchange = $("pace").onchange = () => select(trial || 1);
$("play").onclick = () => {
  if (time >= 32) time = 0;
  play(!playing);
};
$("reset").onclick = () => select(trial);
$("scrub").oninput = () => {
  time = +$("scrub").value;
  play(false);
};
$("speed").onclick = () => {
  rate = rate === 1 ? 2 : rate === 2 ? 0.5 : 1;
  set("speed", rate + "×");
};
$("new").onclick = () => {
  const theta = Math.random() * tau,
    r = 0.16 + 0.16 * Math.random();
  scenario = {
    danger: Math.random() < 0.5 ? 1 : -1,
    angle: Math.random() * tau,
    distance: 0.85 + Math.random() * 0.25,
    target: [Math.cos(theta) * r, Math.sin(theta) * r],
  };
  $("mode").value = "full";
  $("pace").value = "1";
  select(0);
};
function draw(t) {
  const [c, w, h] = canvas($("pond"));
  if (!cache || cache.width !== w * 2 || cache.height !== h * 2)
    cache = habitat(w, h);
  c.drawImage(cache, 0, 0, w, h);
  const idx = Math.floor(t),
    s = states[idx],
    next = states[Math.min(32, idx + 1)];
  const points = states.flatMap((v) => [v.pos, v.other, v.target]);
  const [cx, cy, dx, dy] = [0, 1].reduce((acc, j) => {
    const lo = Math.min(...points.map((p) => p[j])),
      hi = Math.max(...points.map((p) => p[j]));
    acc[j] = (lo + hi) / 2;
    acc[j + 2] = hi - lo;
    return acc;
  }, []);
  const k = Math.min((w - 120) / dx, (h - 125) / dy, Math.min(w, h) * 0.79);
  const xy = ([x, y]) => [w / 2 + (x - cx) * k, h / 2 + (y - cy) * k];
  const p = (which) =>
    xy(s[which].map((v, j) => v + (next[which][j] - v) * (t - idx)));
  const [fx, fy] = xy(s.target);
  for (let i = 4; i >= 1; i--) oval(c, fx, fy, 14 * i, 14 * i, "#ffd7700c");
  for (let i = 0; i < 10; i++) {
    const a = i * 2.4,
      r = Math.sqrt(i) * 6;
    oval(c, fx + r * Math.cos(a), fy + r * Math.sin(a), 4, 3, "#ffcf6b", a);
  }
  const size = Math.max(0.54, Math.min(1, k / 300));
  const color = s.hue > 0 ? "#ff9274" : "#9eb6ff";
  for (const name of ["other", "pos"]) {
    const prey = name === "pos",
      tint = prey ? "#c4f398" : color;
    c.beginPath();
    c.lineWidth = 2.4;
    c.strokeStyle = tint + "a8";
    c.setLineDash([3, 4]);
    for (let i = 0; i <= idx; i++) c.lineTo(...xy(states[i][name]));
    c.lineTo(...p(name));
    c.stroke();
    c.setLineDash([]);
    const [x, y] = p(name),
      [x0, y0] = xy(states[Math.max(0, idx - 1)][name]);
    const [x1, y1] = xy(next[name]),
      a = Math.atan2(y1 - y0, x1 - x0);
    if (prey && s.alarm > 0.1) {
      c.strokeStyle = "#ffad77aa";
      c.lineWidth = 1.4;
      c.beginPath();
      c.arc(x, y, (28 + 2 * Math.sin(t)) * size, 0, tau);
      c.stroke();
    }
    animal(c, x, y, a, prey, tint, t, size * (prey ? 0.92 : 1.08));
  }
  set("tick", "Step " + String(idx).padStart(2, "0") + " / 32");
  set(
    "event",
    s.hit
      ? "Bite recorded"
      : idx === 32
        ? "Unhurt"
        : s.recall > 0.6
          ? "Memory matched"
          : "",
  );
  set(
    "memory",
    s.memory === null
      ? "Empty"
      : s.memory > 0
        ? "Coral visitor"
        : "Blue visitor",
  );
  for (const key of ["alarm", "stress", "energy", "recall"])
    set(key, pct(s[key]));
  const [g, width, height] = canvas($("plot"));
  g.clearRect(0, 0, width, height);
  for (let i = 0; i <= 4; i++) {
    g.fillStyle = "#e0e7de";
    g.fillRect(0, 4 + (i * (height - 8)) / 4, width, 1);
  }
  for (const [name, color] of [
    ["alarm", "#e37644"],
    ["stress", "#5687cf"],
  ]) {
    g.beginPath();
    g.strokeStyle = color;
    g.lineWidth = 2.3;
    for (let i = 0; i <= idx; i++)
      g.lineTo((i * width) / 32, height - 4 - states[i][name] * (height - 8));
    g.stroke();
  }
  $("scrub").value = t;
}
function loop(now) {
  if (playing) {
    time += Math.min(0.08, (now - last) / 1000) * rate * 4;
    if (time > 37) {
      if (trial < 2) select(trial + 1);
      else play(false);
    }
  }
  last = now;
  if (playing || dirty) {
    draw(Math.min(32, time));
    dirty = false;
  }
  requestAnimationFrame(loop);
}
for (const [group, title] of [
  ["cost4", "Injury cost 4"],
  ["cost2", "Injury cost 2"],
  ["varied", "Cost 4 · varied speed"],
]) {
  const row = document.createElement("div");
  const name = document.createElement("span");
  name.textContent = title;
  row.append(name);
  for (let i = 1; i <= 5; i++) {
    const b = document.createElement("button");
    b.textContent = "" + i;
    b.setAttribute("aria-label", title + ", seed " + i);
    b.setAttribute("aria-pressed", weights === policies[group]["seed" + i]);
    b.onclick = () => {
      weights = policies[group]["seed" + i];
      report = scores[group]["seed" + i];
      $("runs")
        .querySelectorAll("button")
        .forEach((btn) => btn.setAttribute("aria-pressed", btn === b));
      set("id", group + " / " + i);
      select(trial);
      $("pond").scrollIntoView({ block: "center", behavior: "smooth" });
    };
    row.append(b);
  }
  $("runs").append(row);
}
set("id", "cost4 / 2");
select(0);
play(false);
// Prepare the same second visit for a reader who continues to the inspector.
// Free exploration below stays independent until another story is chosen.
function inspectVisit({ mode = "full", hue = 1, speed = 0.052 }) {
  scenario = { danger: 1 };
  weights = policies.cost4.seed2;
  report = scores.cost4.seed2;
  set("id", "cost4 / 2");
  $("runs")
    .querySelectorAll("button")
    .forEach((btn, i) => btn.setAttribute("aria-pressed", i === 1));
  $("mode").value = mode;
  $("pace").value = String(speed / 0.052);
  select(hue === 1 ? 1 : 2);
  play(false);
}
requestAnimationFrame(loop);
document.querySelector("main").inert = false;
