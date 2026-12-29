"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const all = (q) => Array.from(document.querySelectorAll(q));
  const reduce = matchMedia("(prefers-reduced-motion: reduce)");
  const el = (tag, text) => {
    const e = document.createElement(tag);
    if (text !== undefined) e.textContent = text;
    return e;
  };
  const tone = ["#97f4cc", "#ffc48d"];
  const instructions = {
    fixed: "This controller trained on just one source of each nutrient.",
    repeated:
      "This controller trained where moving far enough could reveal another copy of a source.",
    repeat:
      "A programmed agent repeats its last movement, ignoring memory and current need.",
    last: "A programmed agent uses a displacement estimate to steer toward its last meal, whichever nutrient is low.",
    scarce:
      "A programmed agent uses displacement estimates to steer toward the site of the nutrient it needs.",
    uniform:
      "A programmed agent draws a random command at each step. Both copies share the draws.",
  };
  const changes = {
    intact: "Its weights stay frozen during this test.",
    hide: "The readings for both reserves stay at half capacity after release. The test still tracks the true needs.",
    erase:
      "The scorer loses the two directional projections onto remembered displacements. It keeps distance and recent motion.",
    exchange:
      "The two displacement records trade places. The real needs, physical sites and previous approach stay the same.",
  };
  const phases = { forward: "left", reverse: "right", side: "across" };
  const values = {
    brain: 227104,
    case: 1,
    route: "forward",
    policy: "fixed",
    change: "intact",
    first: 0,
  };
  const state = { ...values };
  const trained = () => ["fixed", "repeated"].includes(state.policy);
  const system = () =>
    trained() ? state.policy + "." + state.change : state.policy;
  const points = (value) =>
    value === 0
      ? "0.0"
      : (value > 0 ? "+" : "−") + (Math.abs(value) * 100).toFixed(Math.abs(value)<.0005?2:1);
  const percent = (x) => (100 * x).toFixed(1) + "%";
  const indexBySeed = new Map();
  let meta,
    record,
    twins,
    measure,
    clock = 6,
    loaded = 0,
    frame = null,
    clipTime,
    copyTimer;

  function layout() {
    const canvas = $("view0");
    const w = canvas.clientWidth,
      h = canvas.clientHeight;
    // During a breakpoint change a grid cell can briefly be narrower than
    // the margins. Its next ResizeObserver notification supplies the new size.
    if (w <= 56 || h <= 54) return;
    let x = 2.3,
      low = -1.02,
      high = 1.02;
    for (const twin of twins)
      for (const [a, b] of [...twin.points, ...twin.approach]) {
        x = Math.max(x, Math.abs(a));
        low = Math.min(low, b);
        high = Math.max(high, b);
      }
    const scale = Math.min((w - 56) / (2 * x), (h - 54) / (high - low));
    const center = h / 2 + 6 - ((high + low) * scale) / 2;
    for (let need = 0; need < 2; need++)
      paint($("view" + need), twins[need], need, w, h, scale, center);
  }

  function paint(canvas, path, need, w, h, scale, centerY) {
    const ratio = Math.min(3, window.devicePixelRatio || 1);
    if (
      canvas.width !== Math.round(ratio * w) ||
      canvas.height !== Math.round(ratio * h)
    ) {
      canvas.width = Math.round(ratio * w);
      canvas.height = Math.round(ratio * h);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const pos = ([x, y]) => [w / 2 + scale * x, centerY + scale * y];
    const [cx, cy] = pos([0, 0]);
    function line(a, b, color, width = 1, dash = []) {
      ctx.save();
      ctx.setLineDash(dash);
      ctx.beginPath();
      ctx.moveTo(...a);
      ctx.lineTo(...b);
      ctx.lineWidth = width;
      ctx.strokeStyle = color;
      ctx.lineCap = "round";
      ctx.stroke();
      ctx.restore();
    }
    function disk(p, r, fill, stroke = null, weight = 1, dash = []) {
      ctx.save();
      ctx.setLineDash(dash);
      ctx.beginPath();
      ctx.arc(...p, r, 0, 2 * Math.PI);
      if (fill) {
        ctx.fillStyle = fill;
        ctx.fill();
      }
      if (stroke) {
        ctx.strokeStyle = stroke;
        ctx.lineWidth = weight;
        ctx.stroke();
      }
      ctx.restore();
    }
    function text(message, x, y, style, color) {
      ctx.save();
      ctx.font = style;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.lineJoin = "round";
      ctx.lineWidth = 4;
      ctx.strokeStyle = "#113436";
      ctx.strokeText(message, x, y);
      ctx.fillStyle = color;
      ctx.fillText(message, x, y);
      ctx.restore();
    }
    const between = (a, b, x) => [
      a[0] + x * (b[0] - a[0]),
      a[1] + x * (b[1] - a[1]),
    ];
    const size = scale * 0.375;
    ctx.fillStyle = "#8ec8b232";
    for (let i = -Math.floor(cx / size); i <= cx / size; i++)
      for (let j = -Math.floor(cy / size); j <= (h - cy) / size; j++) {
        if (size < 13 && (i % 2 || j % 2)) continue;
        ctx.fillRect(cx + size * i - 0.75, cy + size * j - 0.75, 1.5, 1.5);
      }
    line([0, cy], [w, cy], "#d3fff421");
    line([cx, 0], [cx, h], "#d3fff421");
    for (const [id, site] of path.sites.entries()) {
      const center = pos(site),
        r = scale * 0.5,
        active = id === path.target;
      const dye = tone[id ^ state.first];
      if (active) {
        const glow = ctx.createRadialGradient(...center, 0, ...center, 1.8 * r);
        glow.addColorStop(0, dye + "32");
        glow.addColorStop(1, dye + "00");
        disk(center, 1.8 * r, glow);
      }
      disk(
        center,
        r,
        active ? dye + "13" : dye + "08",
        dye + (active ? "d8" : "8a"),
        active ? 1.6 : 1,
        active ? [] : [3, 4],
      );
      text(
        (id ? "LATER" : "EARLIER") +
          (scale < 28 ? " · " + (id ^ state.first ? "B" : "A") : ""),
        scale < 28 ? w * (id ? 0.72 : 0.28) : center[0],
        14,
        "11px monospace",
        "#c2d3c9",
      );
    }

    const pts = path.points.map(pos),
      guide = path.approach.map(pos);
    function arrow(from, to, color) {
      const angle = Math.atan2(to[1] - from[1], to[0] - from[0]);
      for (const offset of [-0.56, 0.56])
        line(
          to,
          [
            to[0] - 8 * Math.cos(angle + offset),
            to[1] - 8 * Math.sin(angle + offset),
          ],
          color,
          2,
        );
    }
    const back = Math.max(-4, Math.min(0, clock));
    if (clock < 0) {
      for (let i = 0; i < 4 + back; i++) {
        const end = between(guide[i], guide[i + 1], Math.min(1, 4 + back - i));
        line(guide[i], end, "#d0ddd6", 2, [4, 4]);
      }
    } else {
      const from = guide[3],
        to = guide[4];
      const toArrow = between(from, to, 0.7);
      line(from, between(from, to, 0.84), "#dbedeabd", 2, [4, 4]);
      arrow(from, toArrow, "#dcefe7");
    }
    let where = clock < 0 ? guide[0] : pts[0];
    if (clock < 0) {
      const i = Math.floor(back) + 4;
      where = between(guide[i], guide[i + 1], back - Math.floor(back));
    }
    let reached = null;
    for (let i = 0; i < Math.min(clock, 6); i++) {
      const p = pts[i],
        q = pts[i + 1],
        t = Math.min(1, clock - i);
      const end = between(p, q, t);
      const before =
        path.hit === null ? t : Math.max(0, Math.min(t, path.hit - i));
      if (before > 0) {
        const stop = between(p, q, before);
        line(p, stop, "#082422", 7);
        line(p, stop, tone[need], 3.8);
        if (i > 0) disk(p, 3.4, "#09292d", tone[need], 1.7);
      }
      if (path.hit !== null && path.hit <= i + t && path.hit > i)
        reached = between(p, q, before);
      if (before < t)
        line(between(p, q, before), end, tone[need] + "a6", 2, [2, 5]);
      where = end;
    }
    disk([cx, cy], 5, "#0d3030", "#ecf9ea", 1.8);
    for (const [id, site] of path.sites.entries()) {
      if (scale < 28) continue;
      const [x, y] = pos(site),
        k = id ^ state.first;
      text(
        k ? "B" : "A",
        x,
        y + 1,
        "600 " + (scale > 57 ? 19 : 15) + "px Arial",
        tone[k],
      );
    }
    if (reached) {
      disk(reached, 8, tone[need] + "26");
      disk(reached, 5.7, "#082b2b", tone[need], 2.8);
      disk(reached, 1.9, tone[need]);
    }
    if (
      !reached ||
      Math.hypot(reached[0] - where[0], reached[1] - where[1]) > 12
    ) {
      const col = clock < 0 ? "#e9f6e7" : tone[need];
      disk(where, reached ? 4.2 : 7, col, "#092628", 1.9);
      if (!reached) disk(where, 2.3, "#0d3433");
    }
  }

  function status() {
    if (!twins) return;
    let scores = [];
    for (const [i, t] of twins.entries()) {
      let label = "Searching";
      const hit = t.hit !== null && t.hit <= clock;
      const score = hit ? (t.site === t.target ? 1 : -1) : 0;
      if (clock < 0) label = "Guided path";
      else if (clock === 0) label = "Released";
      else if (hit)
        label =
          (t.site ^ state.first ? "B" : "A") +
          " first · " +
          (score === 1 ? "needed" : "other");
      else if (clock >= 6) label = "Missed";
      $("out" + i).textContent = label;
      $("view" + i).setAttribute(
        "aria-label",
        "Copy needing " + (i ? "B" : "A") + ". " + label + ".",
      );
      scores.push(score);
    }
    const step = Math.round(clock);
    $("move").value = step;
    $("phase").textContent =
      step === 0
        ? "Release"
        : step < 0
          ? "Guide " + (step + 4) + " / 4"
          : "Move " + step + " / 6";
    $("move").setAttribute("aria-valuetext", $("phase").textContent);
    let answer;
    if (clock < 0)
      answer =
        "The host guides both copies through the same four final movements.";
    else if (clock === 0)
      answer = "Both copies start here. Their current reserves differ.";
    else if (clock < 6 && scores.includes(0))
      answer = "The first crossing of either empty site counts.";
    else if (scores.every((x) => x === 1))
      answer = "Each copy went to the site of its missing nutrient.";
    else if (scores.every((x) => x === -1))
      answer = "Both reached the other site first.";
    else if (scores.every((x) => !x))
      answer = "Both missed the two sites in six moves.";
    else if (scores.includes(0))
      answer =
        "One copy missed both sites. The other reached " +
        (scores.includes(1) ? "its needed site." : "the other site.");
    else
      answer =
        "Both went " +
        (twins[0].site ? "right to the later" : "left to the earlier") +
        " site. Only one needed it.";
    $("answer").textContent = answer;
    layout();
  }

  function drawTable() {
    const key = system();
    const header = $("policy").selectedOptions[0].textContent;
    $("summaryName").textContent =
      header +
      (trained() && state.change !== "intact"
        ? " · " + $("change").selectedOptions[0].textContent
        : "");
    const totals = [0, 0, 0];
    $("table").replaceChildren(
      ...meta.fits.map((fit) => {
        const tr = el("tr");
        const title = el("th", fit.seed);
        title.scope = "row";
        if (fit.seed === state.brain) title.className = "selected";
        tr.append(title);
        for (const [j, route] of meta.routes.entries()) {
          const score = fit.scores[route][key][0];
          totals[j] += score;
          const td = el("td"),
            btn = el("button", points(score));
          btn.setAttribute(
            "aria-label",
            "Brain " +
              fit.seed +
              ", " +
              phases[route] +
              ", score " +
              points(score),
          );
          btn.setAttribute(
            "aria-pressed",
            String(route === state.route && fit.seed === state.brain),
          );
          const shade = score >= 0 ? "27 153 109" : "216 101 48";
          btn.style.background =
            "rgb(" + shade + " / " + (0.06 + 0.39 * Math.abs(score)) + ")";
          btn.onclick = () => {
            state.brain = fit.seed;
            state.route = route;
            refresh();
            $("controls").scrollIntoView({
              behavior: reduce.matches ? "instant" : "smooth",
            });
            $("play").focus({ preventScroll: true });
          };
          td.append(btn);
          tr.append(td);
        }
        return tr;
      }),
    );
    const last = el("tr");
    last.append(
      el("th", "Mean"),
      ...totals.map((x) => el("td", points(x / meta.fits.length))),
    );
    $("mean").replaceChildren(last);
    $("fitLabel").textContent =
      state.brain + " · " + phases[state.route] + " · " + points(measure.score);
    $("breakdown").replaceChildren();
    $("counts").replaceChildren();
    for (const [name, x, shade] of [
      ["Needed", measure.correct, "#097b61"],
      ["Other", measure.wrong, "#b75526"],
      ["Miss", measure.miss, "#81958b"],
    ]) {
      const piece = el("div");
      piece.style.backgroundColor = shade;
      piece.style.width = x * 100 + "%";
      $("breakdown").append(piece);
      const note = el("span"),
        dot = el("i");
      dot.style.backgroundColor = shade;
      note.append(dot, name + " " + percent(x));
      $("counts").append(note);
    }
    $("pairedRate").textContent =
      "Both copies reached their own needed site first in " +
      percent(measure.both) +
      " of pairs.";
  }

  function address() {
    const url = new URL(location.href);
    url.search = "";
    for (const [k, v] of Object.entries(state)) url.searchParams.set(k, v);
    history.replaceState(null, "", url);
  }
  function stop() {
    if (frame !== null) cancelAnimationFrame(frame);
    frame = null;
    $("play").replaceChildren(el("span", "▶"), clock >= 6 ? "Replay" : "Play");
  }
  function move(t) {
    clock = t;
    status();
  }
  function advance(now) {
    const t = clipTime + (now - started) / 570;
    move(t >= 6 ? 6 : reduce.matches ? Math.floor(t) : t);
    if (t >= 6) stop();
    else frame = requestAnimationFrame(advance);
  }
  let started = 0;
  function play() {
    if (frame !== null) {
      stop();
      return;
    }
    if (!twins) return;
    clipTime = clock >= 6 ? -4 : clock;
    started = performance.now();
    $("play").replaceChildren(el("span", "Ⅱ"), "Pause");
    advance(started);
  }

  async function fetchJSON(url) {
    const res = await fetch(url);
    if (!res.ok) throw Error("Recording unavailable.");
    return res.json();
  }
  function error(e) {
    $("error").textContent = e.message + " Reload to try again.";
    $("error").hidden = false;
    $("field").setAttribute("aria-busy", "false");
    $("play").disabled = true;
  }
  async function refresh() {
    const id = ++loaded;
    clock = 6;
    stop();
    $("error").hidden = true;
    for (const k of ["brain", "case", "policy", "change", "first"])
      $(k).value = state[k];
    $("change").disabled = !trained();
    for (const b of all("[data-route]"))
      b.setAttribute("aria-pressed", String(b.dataset.route === state.route));
    $("try").textContent =
      state.route === "side" ? "Try left ←" : "Try across ↑";
    $("details").textContent =
      instructions[state.policy] +
      (trained() ? " " + changes[state.change] : "");
    address();
    $("field").setAttribute("aria-busy", "true");
    $("play").disabled = $("move").disabled = true;
    try {
      if (!indexBySeed.has(state.brain)) {
        $("answer").textContent = "Reconstructing the paths…";
        const raw = await fetchJSON("returns/" + state.brain + ".json");
        if (loaded !== id) return;
        if (raw.seed !== state.brain) throw Error("Wrong controller returned.");
        indexBySeed.set(raw.seed, ReturnReplay.open(meta, raw));
      }
      record = indexBySeed.get(state.brain);
      const i = state.case - 1;
      const project = record.project(i);
      twins = [0, 1].map((need) => {
        const t = record.trace(i, state.route, system(), state.first, need);
        for (const key of ["sites", "points", "approach"])
          t[key] = t[key].map(project);
        return t;
      });
      measure = record.measure(state.route, system());
      $("source").href =
        "https://github.com/26medias/artificial-life/blob/main/results/sites/approaches/" +
        state.brain +
        ".json.gz";
      $("field").setAttribute("aria-busy", "false");
      $("play").disabled = $("move").disabled = false;
      move(6);
      drawTable();
    } catch (e) {
      if (id === loaded) error(e);
    }
  }
  function choose(k, v) {
    if (k === "case") {
      if (!Number.isInteger(v) || v < 1 || v > meta.count) {
        $("case").value = state.case;
        return;
      }
    }
    state[k] = v;
    refresh();
  }
  async function start() {
    meta = await fetchJSON("returns/index.json");
    if (meta.format !== "artificial-life/returns/1")
      throw Error("Unsupported data format.");
    for (const item of meta.fits)
      $("brain").append(new Option(item.seed, item.seed));
    const q = new URLSearchParams(location.search);
    for (const k of ["brain", "policy", "change", "first"]) {
      const s = $(k);
      if (Array.from(s.options).some((o) => o.value === q.get(k)))
        state[k] = typeof values[k] === "number" ? +q.get(k) : q.get(k);
      s.onchange = () =>
        choose(k, typeof values[k] === "number" ? +s.value : s.value);
    }
    if (meta.routes.includes(q.get("route"))) state.route = q.get("route");
    const id = +q.get("case");
    if (Number.isInteger(id) && id >= 1 && id <= meta.count) state.case = id;
    $("case").onchange = () => choose("case", +$("case").value);
    $("case").onkeydown = (e) => {
      if (e.key === "Enter") $("case").blur();
    };
    for (const b of all("[data-route]"))
      b.onclick = () => choose("route", b.dataset.route);
    $("try").onclick = () =>
      choose("route", state.route === "side" ? "forward" : "side");
    $("next").onclick = () => choose("case", (state.case % meta.count) + 1);
    $("previous").onclick = () =>
      choose("case", ((state.case + meta.count - 2) % meta.count) + 1);
    $("reset").onclick = () => {
      Object.assign(state, values);
      refresh();
    };
    $("copy").onclick = async () => {
      try {
        const url = new URL(location.href);
        url.hash = "";
        await navigator.clipboard.writeText(url.href);
        $("copy").textContent = "Copied";
      } catch {
        $("copy").textContent = "Use URL";
      }
      clearTimeout(copyTimer);
      copyTimer = setTimeout(() => ($("copy").textContent = "Copy link"), 2000);
    };
    $("move").oninput = () => {
      clock = +$("move").value;
      stop();
      status();
    };
    $("play").onclick = play;
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) stop();
    });
    new ResizeObserver(() => {
      if (twins) layout();
    }).observe($("view0"));
    await refresh();
    const getDemo=async()=>{
      if (!indexBySeed.has(values.brain)) {
        const raw=await fetchJSON("returns/"+values.brain+".json");
        indexBySeed.set(values.brain, ReturnReplay.open(meta,raw));
      }
      return indexBySeed.get(values.brain);
    };
    ReturnScene.start(getDemo(), (route,change)=>{
      Object.assign(state,values,{route,change});refresh();
    },state.route,state.change);
  }
  start().catch(error);
})();
