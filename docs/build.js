// A design selects receptors and a motor. Only the shared simulation decides
// what the animal does. Labels, diagrams and summaries here are observers.
"use strict";
(async () => {
  const $ = (id) => document.getElementById(id);
  const A = BodyPlan,
    S = BloomWorld,
    letters = "ABCDEFGH",
    standard = A.original,
    extra = "11101010";
  const find = (s) => [...document.querySelectorAll(s)];
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const intro = () => ({ ...standard, arms: extra });
  const armCount = (p) => A.mounts(p).length;
  const number = (x) => Number(x.toFixed(2)).toString();
  const countText = (n) => n + " arm" + (n === 1 ? "" : "s");
  const nodes = ["parent", "child"].map((id) => $(id));
  const request = async (path) => {
    const r = await fetch(path);
    if (!r.ok) throw Error("Failed to load " + path);
    return r.json();
  };
  const [data, more, weights] = await Promise.all(
    ["bloom-data.json", "body-data.json", "feeding-brain.json"].map(request),
  );
  const brain = FeedingBrain.compile(weights);
  const nori = A.test(data, more, brain, standard);
  const url = new URL(location.href);
  const q = url.searchParams;
  let design = intro(),
    shore = data.example,
    edit,
    pair,
    choice,
    parts,
    bed,
    still,
    maxStep,
    stage = 0,
    phase = 1,
    lastStamp = 0,
    loop = 0,
    playing = false;
  const setText = (node, s) => {
    if (node.textContent !== s) node.textContent = s;
  };
  const usedArm = (run, r) =>
    r.action ? letters[run.world.slots[r.action - 1]] : "";
  const act = (run, r) => (r.action ? "Arm " + usedArm(run, r) : "Wait");
  const same = (p, a) => Object.keys(standard).every((k) => p[k] === a[k]);
  const result = (x) =>
    x.alive
      ? "Alive at 48"
      : (x.reason === "out of energy" ? "Starved" : "Too injured") +
        " at " +
        x.length;
  const scrollTo = (id) =>
    $(id).scrollIntoView({ block: "start", behavior: "instant" });
  const message = (s) => {
    $("notice").hidden = !s;
    $("notice").textContent = s;
  };
  const patchCount = (run, r) =>
    new Set(S.tips(run.world, r.before.position).map(S.address)).size;
  function readURL() {
    try {
      const v = { ...intro() };
      for (const k of ["walk", "recall"]) {
        if (q.has(k) && !["0", "1"].includes(q.get(k))) throw Error("Bad flag");
        if (q.has(k)) v[k] = q.get(k) === "1";
      }
      if (q.has("arms")) v.arms = q.get("arms");
      if (q.has("reach")) v.reach = Number(q.get("reach"));
      design = A.validate(v);
      const i = Number(q.get("shore")) - 1;
      shore = Number.isInteger(i) && data.worlds[i] ? i : data.example;
    } catch {
      message(
        "That link did not describe a usable body. Here’s a five-arm example.",
      );
    }
  }
  function link() {
    const ref = new URL(location.href);
    ref.search = "";
    ref.hash = "";
    for (const k of ["arms", "reach", "walk", "recall"]) {
      if (design[k] !== intro()[k])
        ref.searchParams.set(
          k,
          typeof design[k] === "boolean" ? +design[k] : design[k],
        );
    }
    if (shore !== data.example) ref.searchParams.set("shore", shore + 1);
    if (choice !== firstChoice()) ref.searchParams.set("step", choice + 1);
    if (!$("restore").disabled) ref.searchParams.set("draw", $("draw").value);
    return ref;
  }
  function describe() {
    const [a, b] = pair;
    if (same(design, intro())) {
      if (shore === 2)
        return "The new arm B never opens. Its presence changes the first bite from G to E. Your creature then feeds from two patches while Nori keeps draining one.";
      if (shore === 1)
        return "On this shore the fifth arm costs a life. Nori opens E. Your creature opens C instead. The first bite takes all its remaining health.";
    }
    if (same(design, standard))
      return "These are identical creatures. Each makes the same choices and lives the same life. Add an arm, change its reach or let it move to a meal.";
    const index = firstChoice();
    const r = a.rows[index],
      s = b.rows[index];
    const x = usedArm(a, r),
      y = usedArm(b, s);
    const opening = (l) => (l ? "opens " + l : "waits");
    let first = "";
    if (x !== y)
      first = `On step ${index + 1}, Nori ${opening(x)} and your design ${opening(y)}.`;
    else if (y && design.reach !== standard.reach)
      first = `Both open ${x} on step ${index + 1}. Their arms reach different spots.`;
    else if (y && design.walk)
      first = `Both open ${x} on step ${index + 1}. Only your creature pulls itself to the patch.`;
    else first = "Both creatures make the same movements on this shore.";
    const delta = b.length - a.length;
    if (delta === 0)
      return (
        first +
        (a.alive === b.alive
          ? " Both complete the same number of steps."
          : " Only one survives the final step.")
      );
    return (
      first +
      " Your design lasts " +
      Math.abs(delta) +
      " step" +
      (Math.abs(delta) === 1 ? "" : "s") +
      (delta > 0 ? " longer." : " less.")
    );
  }
  function firstChoice() {
    const [a, b] = pair;
    let meal = -1;
    for (let i = 0; i < Math.min(a.length, b.length); i++) {
      const x = a.rows[i],
        y = b.rows[i];
      if (meal === -1 && (x.action || y.action)) meal = i;
      if (
        usedArm(a, x) !== usedArm(b, y) ||
        (x.action && (design.walk || design.reach !== standard.reach))
      )
        return i;
    }
    return Math.max(0, meal);
  }
  const angle = (i) => {
    const [x, y] = more.worlds[shore].points[design.reach][i];
    return Math.atan2(y, x);
  };
  const socket = (i, r) => [r * Math.cos(angle(i)), r * Math.sin(angle(i))];
  const diagram = $("diagram"),
    drawing = diagram.querySelector("canvas");
  const ports = Array.from(letters, (k, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.dataset.slot = k;
    b.onclick = () => {
      const arms = [...design.arms];
      arms[i] = arms[i] === "1" ? "0" : "1";
      if (!arms.includes("1")) {
        $("instructions").textContent =
          "Keep one arm so your creature can eat.";
        return;
      }
      change({ arms: arms.join("") });
    };
    diagram.append(b);
    return b;
  });
  function shape() {
    const c = drawing.getContext("2d"),
      ratio = Math.min(window.devicePixelRatio || 1, 2.5);
    drawing.width = Math.round(drawing.clientWidth * ratio);
    drawing.height = drawing.width;
    c.setTransform(
      drawing.width / 360,
      0,
      0,
      drawing.height / 360,
      drawing.width / 2,
      drawing.height / 2,
    );
    const r = { 0.8: 90, 1.2: 114, 1.8: 143 }[design.reach];
    c.lineWidth = 1.3;
    c.strokeStyle = "#c7f7d355";
    c.setLineDash([3, 6]);
    for (const dist of [54, 90, 114, 143, 163]) {
      c.beginPath();
      c.arc(0, 0, dist, 0, Math.PI * 2);
      c.stroke();
    }
    const active = A.mounts(design);
    for (const [i, b] of ports.entries()) {
      const on = active.includes(i);
      const [x, y] = socket(i, on ? r : 133);
      b.style.left = 50 + x / 3.6 + "%";
      b.style.top = 50 + y / 3.6 + "%";
      b.setAttribute("aria-pressed", String(on));
      b.setAttribute(
        "aria-label",
        (on ? "Remove" : "Add") + " arm " + letters[i],
      );
      b.title = b.getAttribute("aria-label");
      b.classList.toggle("amber", !!(i % 2) && on);
      setText(b, on ? letters[i] : "+");
      c.beginPath();
      c.moveTo(0, 0);
      c.lineTo(x, y);
      c.stroke();
    }
    c.setLineDash([]);
    const arms = active.map((i) => ({
      angle: angle(i),
      radius: r,
      size: r < 100 ? 0.86 : 1,
      color: i % 2 ? "#ebb15d" : "#4cb4a8",
    }));
    FeederArt.body(c, { opening: 0, arms, energy: 10, labels: false });
  }
  function showPlan() {
    $("count").textContent = countText(armCount(design));
    $("childCount").textContent = $("count").textContent;
    $("instructions").textContent = "Tap an arm to remove it or + to grow one.";
    for (const b of find("[data-arms]"))
      b.setAttribute("aria-pressed", String(design.arms === b.dataset.arms));
    for (const b of find("[data-reach]"))
      b.setAttribute("aria-pressed", String(design.reach === +b.dataset.reach));
    for (const k of ["walk", "recall"]) $(k).checked = design[k];
    $("plan").textContent = JSON.stringify(design, null, 2);
  }
  function habitat(index) {
    const [a, b] = [nori.runs[index], edit.runs[index]];
    return [a, b];
  }
  function fillShores() {
    const lives = nori.runs.map((a, i) => edit.runs[i].length - a.length);
    const more = lives.filter((n) => n > 0).length,
      less = lives.filter((n) => n < 0).length;
    $("score").textContent =
      `Your design survived all 48 steps on ${edit.survived} of 16 shores. Nori survived on ${nori.survived}. Your design lasted longer on ${more}, less time on ${less} and just as long on ${16 - more - less}.`;
    const group = $("trials");
    group.replaceChildren();
    for (let i = 0; i < 16; i++) {
      const b = document.createElement("button");
      b.type = "button";
      b.innerHTML = `<strong>Shore ${i + 1}</strong>`;
      const [a, y] = habitat(i);
      for (const row of [a, y]) {
        const bar = document.createElement("span");
        bar.innerHTML = `<i class="${row.alive ? "lived" : ""}" style="width:${(100 * row.length) / 48}%"></i><em>${row.length}</em>`;
        b.append(bar);
      }
      b.setAttribute(
        "aria-label",
        `Shore ${i + 1}. Nori, ${result(a)}. Your design, ${result(y)}. Watch both lives.`,
      );
      b.onclick = () => {
        selectShore(i);
        scrollTo("lifeTitle");
        $("shore").focus({ preventScroll: true });
      };
      group.append(b);
    }
  }
  function meters() {
    for (const [i, node] of nodes.entries()) {
      const run = pair[i],
        t = Math.min(stage, run.length - 1),
        r = run.rows[t];
      const done = phase > 0.46 || stage > t;
      const what = done ? r.after : r.before.stores;
      const label =
        stage > t
          ? result(run)
          : act(run, r) +
            (r.action
              ? " · " +
                number(r.received) +
                " food" +
                (r.damage ? " · " + number(r.damage) + " harm" : "")
              : "");
      setText(node.querySelector(".receipt"), label);
      node.querySelector(".receipt").classList.toggle("danger", !!r.damage);
      node.querySelectorAll(".meters div").forEach((el, k) => {
        setText(el.querySelector("b"), number(what[k]));
        el.querySelector("i").style.width = (what[k] / 12) * 100 + "%";
      });
      node
        .querySelector("canvas")
        .setAttribute(
          "aria-label",
          `Step ${t + 1}. ${label}. Energy ${number(what[0])}. Health ${number(what[1])}.`,
        );
    }
    $("step").value = stage + 1;
    setText($("now"), "Step " + (stage + 1));
    $("prev").disabled = stage === 0;
    $("next").disabled = stage >= maxStep - 1;
  }
  function paint() {
    if (!bed) return;
    for (const [i, node] of nodes.entries()) {
      const { world, rows } = pair[i];
      BloomArt.draw(
        node.querySelector("canvas"),
        bed,
        world,
        rows,
        stage,
        phase,
        stage + phase,
      );
    }
  }
  function pause(end = true) {
    cancelAnimationFrame(loop);
    playing = false;
    lastStamp = 0;
    if (end) {
      phase = 1;
      paint();
      meters();
    }
    $("play").textContent = stage >= maxStep - 1 ? "Replay" : "Play";
  }
  function advance(now) {
    if (!playing) return;
    const oldPhase = phase;
    phase +=
      lastStamp === 0 || document.hidden
        ? 0
        : Math.min(85, now - lastStamp) / 1060;
    lastStamp = now;
    if (phase >= 1) {
      if (stage === maxStep - 1) {
        pause();
        return;
      }
      if (still != null && stage === still) {
        pause();
        return;
      }
      stage++;
      phase = 0;
      meters();
    } else if (phase > 0.46 && oldPhase <= 0.46) meters();
    paint();
    loop = requestAnimationFrame(advance);
  }
  function play(until = null) {
    if (stage >= maxStep - 1 && phase >= 1) {
      stage = 0;
      phase = 0;
    }
    still = until;
    lastStamp = 0;
    playing = true;
    $("play").textContent = "Pause";
    meters();
    loop = requestAnimationFrame(advance);
  }
  function jump(to) {
    stage = Math.min(Math.max(0, to), maxStep - 1);
    pause();
  }
  function selectShore(i, initial = false) {
    pause(false);
    if (i !== shore || !bed) bed = BloomArt.seabed(nori.runs[i].world);
    shore = i;
    $("shore").value = String(i);
    $("other").textContent = i === 2 ? "Try shore 2" : "Try shore 3";
    pair = habitat(i);
    shape();
    $("spot").textContent = "Shore " + (shore + 1) + " · Steps lived";
    $("quickResult").textContent =
      "Nori " + pair[0].length + " · Yours " + pair[1].length;
    maxStep = Math.max(...pair.map((r) => r.length));
    $("step").max = maxStep;
    for (const [i, el] of nodes.entries()) {
      const x = el.querySelector(".result");
      x.textContent = pair[i].alive
        ? "Survives 48 steps"
        : (pair[i].reason === "out of energy" ? "Starves" : "Too injured") +
          " at step " +
          pair[i].length;
      x.classList.toggle("ok", pair[i].alive);
    }
    $("story").textContent = describe();
    $("decision").replaceChildren();
    for (let j = 0; j < Math.min(...pair.map((r) => r.length)); j++)
      $("decision").add(new Option("Step " + (j + 1), String(j)));
    [...$("trials").children].forEach((x, k) =>
      x.setAttribute("aria-pressed", String(k === i)),
    );
    const t = initial && q.has("step") ? +q.get("step") - 1 : -1;
    choice =
      Number.isInteger(t) && t >= 0 && pair.every((r) => r.rows[t])
        ? t
        : firstChoice();
    setChoice(choice, initial && q.has("draw") ? Number(q.get("draw")) : -1);
    if (
      initial &&
      !reduced.matches &&
      !q.has("step") &&
      !location.hash &&
      choice >= 2
    ) {
      stage = choice - 1;
      phase = 0;
      play(Math.min(maxStep - 1, choice + 3));
    } else jump(choice);
  }
  function change(diff, initial = false) {
    design = A.validate({ ...design, ...diff });
    if (!initial) message("");
    edit = A.test(data, more, brain, design);
    showPlan();
    fillShores();
    selectShore(shore, initial);
  }
  function drawStart() {
    return pair[0].world.draws[choice];
  }
  const palette = [
    "#d7ddd2",
    "#93d9c8",
    "#f7c473",
    "#99c7dc",
    "#e8b78d",
    "#c1bbec",
    "#efb6c4",
    "#9dd39f",
    "#eedc9f",
  ];
  const bars = [$("nori"), $("yours")];
  const svgDot = (x, y, size, color) =>
    `<circle cx="${x}" cy="${y}" r="${size}" fill="${color}"/>`;
  const arrow = (x, y, u, v, w = 2, color = "#436e60") =>
    `<path d="M${x} ${y}L${u} ${v}" stroke-width="${w}" stroke="${color}" stroke-linecap="round"/>`;
  function icons(run, r) {
    const k = run.world.slots;
    let tips = "",
      net = "",
      act = "";
    for (const [i, j] of k.entries()) {
      const [x, y] = socket(j, 25);
      const on = r.action === i + 1;
      tips +=
        arrow(50, 31, 50 + x, 31 + y, 4) +
        svgDot(50 + x, 31 + y, 5, j % 2 ? "#c77833" : "#328c72");
      act +=
        arrow(50, 31, 50 + x, 31 + y, on ? 7 : 3, on ? "#c8782e" : "#b1c6b6") +
        svgDot(50 + x, 31 + y, on ? 7 : 4, on ? "#db7c23" : "#93afa4");
    }
    $("tips").innerHTML = tips + svgDot(50, 31, 10, "#185c4f");
    $("act").innerHTML =
      act + svgDot(50, 31, 10, r.action ? "#185c4f" : "#df8629");
    const cols = [
      [6, 22, 39, 55],
      [12, 31, 50],
      [20, 43],
    ];
    for (const [i, column] of cols.entries())
      for (const [j, y] of column.entries()) {
        const x = 13 + i * 37;
        if (i < 2)
          for (const v of cols[i + 1])
            net += arrow(x, y, x + 37, v, 1.7, "#91b3a2");
        net += svgDot(x, y, 5, i === 2 ? "#bf712b" : "#185c4f");
        if (i === 2) net += svgDot(x, y, 8 * r.levels[j], "#d4833e");
      }
    $("network").innerHTML = net;
  }
  function flow(option) {
    const run = pair[1],
      r = option.rows[choice];
    const n = armCount(design),
      p = patchCount(run, r);
    const touched = run.world.slots;
    $("senseCount").textContent = n + " touch sensor" + (n === 1 ? "" : "s");
    $("senses").textContent =
      `${p} patch${p === 1 ? "" : "es"} within reach. Each tip senses six properties of a surface. It can’t tell how much food is left.`;
    const memory = r.state.book.length;
    $("stores").textContent =
      `${number(r.before.stores[0])} energy and ${number(r.before.stores[1])} health. ` +
      (design.recall
        ? memory
          ? `${memory} saved contact${memory === 1 ? "" : "s"} to compare with these surfaces.`
          : "No previous meals to remember."
        : "Recall is off. New contacts still enter memory.");
    $("choices").textContent =
      `The same network scores each arm. It can choose among ${n + 1} actions, including waiting.`;
    $("chosen").textContent = r.action
      ? `Open ${letters[touched[r.action - 1]]}`
      : "Wait";
    const moved = design.walk && r.action;
    $("effect").textContent =
      (r.action
        ? `${number(r.received)} food, ${number(r.damage)} harm. `
        : "No food this step. ") +
      (moved
        ? "The body pulls itself to the meal. "
        : "The body stays here. ") +
      (!r.alive
        ? result(option) + "."
        : `Energy ends at ${number(r.after[0])}.`);
    icons(run, r);
  }
  const fairStart = () => Math.min(9999, Math.round(drawStart() * 10000));
  function draw(value) {
    const exact = value === -1;
    const v = exact ? drawStart() : value / 10000;
    const label = (100 * v).toFixed(2) + "%";
    $("draw").value = exact ? fairStart() : value;
    $("draw").setAttribute("aria-valuetext", label);
    $("restore").disabled = exact;
    $("drawValue").textContent = label;
    const futures = parts.map((group) => A.atDraw(group, v));
    for (const [i, bar] of bars.entries()) {
      const outcome = futures[i],
        r = outcome.rows[choice];
      bar.querySelector(".parts").style.setProperty("--line-x", v * 100 + "%");
      const answer = bar.querySelector(".answer");
      answer.innerHTML = `<b>${act(pair[i], r)}</b> ${result(outcome)}`;
    }
    flow(futures[1]);
    const [x, y] = futures;
    const prefix = exact ? "With the original draw, " : "With this draw, ";
    const a = x.rows[choice],
      b = y.rows[choice];
    const explain =
      a.action === 0 && b.action === 0
        ? "both wait."
        : act(pair[0], a) === act(pair[1], b)
          ? "both open " + usedArm(pair[0], a) + "."
          : `Nori ${a.action ? "opens " + usedArm(pair[0], a) : "waits"} and your design ${b.action ? "opens " + usedArm(pair[1], b) : "waits"}.`;
    const fate =
      x.alive && y.alive
        ? "Both live to the end."
        : x.alive
          ? "Only Nori survives."
          : y.alive
            ? "Only your design survives."
            : "Neither survives.";
    $("after").textContent = prefix + explain + " " + fate;
  }
  function setChoice(t, x = -1) {
    choice = t;
    const [a, b] = pair,
      r = b.rows[t];
    $("decision").value = t;
    $("onShore").textContent =
      `Shore ${shore + 1} · Step ${t + 1} · Your design`;
    const count = patchCount(b, r);
    const n = armCount(design);
    $("reason").textContent =
      same(design, intro()) && t === 3 && [1, 2].includes(shore)
        ? `The added arm B touches the very same patch as ${shore === 2 ? "A" : "C"}. It adds a possible action and one more reading for the brain. Watch how that shifts the other choices.`
        : `The extra information each arm can supply depends on where it reaches. ` +
          (count === n
            ? "Every arm touches a different patch on this step."
            : `Your ${n} arms reach only ${count} patch${count === 1 ? "" : "es"}. Some share the same food.`);
    parts = pair.map((run) => A.alternatives(brain, run, t));
    for (const [i, bar] of bars.entries()) {
      const track = bar.querySelector(".parts");
      track.replaceChildren();
      const [run, group] = [pair[i], parts[i]];
      for (const option of group) {
        const { action, hi, lo } = option,
          slot = action ? run.world.slots[action - 1] : -1;
        const item = document.createElement("span");
        item.style.backgroundColor = palette[slot + 1];
        item.style.width = (hi - lo) * 100 + "%";
        const name = slot === -1 ? "Wait" : letters[slot];
        item.title = `${name} · ${number((hi - lo) * 100)}% · ${result(option)}`;
        if (hi - lo > (slot === -1 ? 0.16 : 0.047)) item.textContent = name;
        item.setAttribute("aria-label", item.title);
        track.append(item);
      }
    }
    const percentages = parts.map((group) =>
      (
        100 * group.reduce((s, p) => s + (p.alive ? p.hi - p.lo : 0), 0)
      ).toFixed(1),
    );
    $("odds").textContent =
      `Across every possible draw at step ${t + 1}, Nori survives ${percentages[0]}% of the time and your design survives ${percentages[1]}%. We keep the later random numbers fixed. The creatures can still change what they do next.`;
    draw(Number.isInteger(x) && x >= 0 && x < 10000 ? x : -1);
  }
  for (const bar of bars) {
    const node = bar.querySelector(".parts");
    const choose = (e) => {
      const b = node.getBoundingClientRect();
      draw(
        Math.min(
          9999,
          Math.max(0, Math.round((10000 * (e.clientX - b.left)) / b.width)),
        ),
      );
    };
    node.onpointerdown = (e) => {
      node.setPointerCapture(e.pointerId);
      choose(e);
    };
    node.onpointermove = (e) => {
      if (node.hasPointerCapture(e.pointerId)) choose(e);
    };
  }
  for (const node of nodes) {
    node.querySelector(".meters").innerHTML = ["Energy", "Health"]
      .map((k) => `<div>${k}<b></b><span><i></i></span></div>`)
      .join("");
  }
  for (let i = 0; i < data.worlds.length; i++)
    $("shore").add(new Option("Shore " + (i + 1), String(i)));
  $("draw").oninput = () => draw(+$("draw").value);
  $("restore").onclick = () => draw(-1);
  $("decision").onchange = () => {
    setChoice(+$("decision").value);
    jump(choice);
  };
  $("explain").onclick = () => {
    setChoice(firstChoice());
    jump(choice);
  };
  $("other").onclick = () => selectShore(shore === 2 ? 1 : 2);
  $("shore").onchange = () => selectShore(+$("shore").value);
  $("play").onclick = () => (playing ? pause() : play());
  $("prev").onclick = () => jump(stage - 1);
  $("next").onclick = () => jump(stage + 1);
  $("step").oninput = () => jump(+$("step").value - 1);
  for (const b of find("[data-reach]"))
    b.onclick = () => change({ reach: +b.dataset.reach });
  for (const b of find("[data-arms]"))
    b.onclick = () => change({ arms: b.dataset.arms });
  for (const k of ["walk", "recall"])
    $(k).onchange = () => change({ [k]: $(k).checked });
  $("reset").onclick = () => {
    shore = data.example;
    bed = null;
    change(intro());
    history.replaceState(null, "", location.pathname);
  };
  $("copy").onclick = async () => {
    const ref = link();
    if (ref.searchParams.has("step") || ref.searchParams.has("draw"))
      ref.hash = "chance";
    try {
      await navigator.clipboard.writeText(ref.href);
      const el = $("copy").lastChild;
      el.nodeValue = "Copied!";
      setTimeout(() => {
        el.nodeValue = "Copy link";
      }, 1700);
      message("");
    } catch {
      message("Share this link to the design and shore. " + ref.href);
    }
  };
  $("save").onclick = () => {
    const blob = new Blob([JSON.stringify(design, null, 2) + "\n"], {
      type: "application/json",
    });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "body.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 3000);
  };
  $("load").onclick = () => $("file").click();
  $("file").onchange = async () => {
    const f = $("file").files[0];
    if (!f) return;
    try {
      if (f.size > 4096) throw Error("Too large");
      const plan = A.validate(JSON.parse(await f.text()));
      change(plan);
    } catch {
      message(
        "This file couldn’t be loaded. Choose a saved body.json with at least one arm.",
      );
    }
    $("file").value = "";
    scrollTo("builder");
  };
  readURL();
  $("loading").hidden = true;
  $("app").hidden = false;
  change({}, true);
  new ResizeObserver(() => {
    shape();
    paint();
  }).observe($("app"));
  document.addEventListener("visibilitychange", () => {
    lastStamp = 0;
  });
  await document.fonts.ready;
  shape();
  paint();
  if (["#builder", "#chance", "#take", "#shores"].includes(location.hash))
    scrollTo(location.hash.slice(1));
})().catch((e) => {
  console.error(e);
  document.getElementById("app").hidden = true;
  const message = document.getElementById("loading");
  message.hidden = false;
  message.textContent =
    "The brain or shore could not be loaded. Reload the page or serve the kit’s docs folder over HTTP.";
});
