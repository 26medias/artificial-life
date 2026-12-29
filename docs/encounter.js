// Shared playback and drawing for the illustrated experiments. Each experiment
// supplies its own data, choices and interpretation. Display time is in seconds.
"use strict";
const Encounter = (() => {
  const tau = Math.PI * 2,
    clamp = (x) => Math.max(0, Math.min(1, x));
  const ramp = (t, a, b) => clamp((t - a) / (b - a));
  const ease = (t) => t * t * (3 - 2 * t);
  const mix = (a, b, t) => a + (b - a) * t;
  const point = (a, b, t) => a.map((v, i) => mix(v, b[i], t));
  const icons = {
    play: "M4 2L15 8 4 14Z",
    pause: "M3 2H7V14H3ZM10 2H14V14H10Z",
    again: "M3.2 2v2A6.8 6.8 0 1 1 1.4 10H3.6A4.65 4.65 0 1 0 5 5.2H7V7H1V2Z",
  };
  const icon = (name) =>
    '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="' +
    icons[name] +
    '"/></svg>';
  function dot(c, x, y, r, fill, stroke, width = 1.8) {
    c.beginPath();
    c.arc(x, y, r, 0, tau);
    if (fill) {
      c.fillStyle = fill;
      c.fill();
    }
    if (stroke) {
      c.strokeStyle = stroke;
      c.lineWidth = width;
      c.stroke();
    }
  }
  function trail(c, points, color = "#fffad4bd", width = 2.3, dash = [3, 8]) {
    c.save();
    c.beginPath();
    c.setLineDash(dash);
    c.moveTo(...points[0]);
    for (let i = 1; i < points.length; i++) c.lineTo(...points[i]);
    c.lineWidth = width;
    c.strokeStyle = color;
    c.stroke();
    c.restore();
  }
  function halo(c, x, y, r, rgb = "178,252,148", alpha = 0.46) {
    const g = c.createRadialGradient(x, y, 0, x, y, r);
    g.addColorStop(0, "rgba(" + rgb + "," + alpha + ")");
    g.addColorStop(1, "rgba(" + rgb + ",0)");
    dot(c, x, y, r, g);
  }
  function tag(
    c,
    x,
    y,
    label,
    bg = "#fffae7",
    color = "#173729",
    size = 17,
    pointer = true,
  ) {
    c.save();
    c.font = "700 " + size + "px 'DM Sans', sans-serif";
    const h = size * 1.82,
      w = c.measureText(label).width + size * 1.37;
    const max = c.canvas.width / c.getTransform().a;
    const mid = Math.max(w / 2 + 5, Math.min(max - 5 - w / 2, x));
    c.fillStyle = bg;
    c.beginPath();
    c.roundRect(mid - w / 2, y - h / 2, w, h, h / 2);
    c.fill();
    if (pointer) {
      c.beginPath();
      c.moveTo(x - 7, y + h / 2 - 3);
      c.lineTo(x + 7, y + h / 2 - 3);
      c.lineTo(x, y + h / 2 + 5);
      c.fill();
    }
    c.textAlign = "center";
    c.textBaseline = "middle";
    c.fillStyle = color;
    c.fillText(label, mid, y + 1);
    c.restore();
  }
  function swimmer(
    c,
    id,
    x,
    y,
    angle,
    r,
    t,
    {
      effort = 0.28,
      eating = false,
      hurt = false,
      blink = null,
      stroke = t * 4.8 + id,
    } = {},
  ) {
    c.save();
    c.translate(x, y);
    c.scale(r / 25, r / 25);
    dot(c, 0, 6, 27, "#06282440");
    PondArt.swimmer(
      c,
      id,
      angle,
      t,
      stroke,
      effort,
      eating,
      hurt,
      blink ?? (t + 0.47 * id) % 3.53 < 0.085,
    );
    c.restore();
  }
  function bite(c, x, y, t, r = 42) {
    c.save();
    c.translate(x, y);
    for (let i = -1; i <= 1; i++) {
      const a = -1.08 + i * 0.48;
      const pt = (d) => [d * Math.cos(a), d * Math.sin(a)];
      trail(c, [pt(r), pt(r + 9 + 4 * Math.sin(14 * t + i))], "#ffbc76", 5, []);
    }
    c.restore();
  }
  // The viewer can distinguish the two materials by both shape and color.
  function berry(c, x, y, r, type = 0, t = 0) {
    c.save();
    c.translate(x, y);
    c.scale(r / 19, r / 19);
    const colors =
      type === 0
        ? ["#ffedff", "#c79dff", "#743da0", "#522271"]
        : type === 1
          ? ["#fffdda", "#ffcb5b", "#e7771c", "#ad4e17"]
          : ["#f6ffcd", "#a6e76e", "#3cb372", "#105f54"];
    halo(
      c,
      0,
      0,
      48,
      type === 0 ? "233,175,255" : type === 1 ? "255,222,97" : "171,241,93",
      0.46,
    );
    c.rotate(0.06 * Math.sin(4 * t));
    const g = c.createRadialGradient(-6, -7, 1, 1, 1, 20);
    [0, 0.39, 0.89, 1].forEach((v, i) => g.addColorStop(v, colors[i]));
    c.beginPath();
    if (type === 1) {
      for (let i = 0; i < 10; i++) {
        const a = (i * Math.PI) / 5 - Math.PI / 2,
          d = i % 2 ? 13 : 22;
        c.lineTo(d * Math.cos(a), d * Math.sin(a));
      }
      c.closePath();
    } else c.arc(0, 0, 17, 0, tau);
    c.fillStyle = g;
    c.fill();
    c.strokeStyle = colors[0];
    c.lineWidth = 1.6;
    c.stroke();
    c.beginPath();
    c.moveTo(0, -15);
    c.quadraticCurveTo(1, -27, 15, -24);
    c.quadraticCurveTo(11, -14, 0, -15);
    c.fillStyle = "#caff84";
    c.fill();
    c.beginPath();
    c.moveTo(0, -15);
    c.quadraticCurveTo(-1, -26, -12, -22);
    c.quadraticCurveTo(-9, -14, 0, -15);
    c.fillStyle = "#70d684";
    c.fill();
    dot(c, -5, -5, 3, "#fff");
    dot(c, 5, 7, 1.65, "#fffec5");
    dot(c, 9, 3, 1.3, "#fff");
    c.restore();
  }
  function mount({
    choices,
    question,
    steps,
    render,
    explain,
    more,
    initial,
    select,
    finish,
    settle = 0.55,
  }) {
    const root = document.querySelector(".encounter");
    if (!root) return;
    const main = document.querySelector("main");
    main.classList.add("ec-detail");
    const anchor = document.createElement("div");
    anchor.id = "measurements";
    anchor.tabIndex = -1;
    main.before(anchor);
    root.insertAdjacentHTML(
      "beforeend",
      `
   <div class="ec-main">
    <div class="ec-stage">
     <div class="ec-window">
       <canvas class="ec-view" role="img" aria-describedby="ec-body" width="1320" height="800"></canvas>
     </div>
     <div class="ec-play">
      <button class="ec-toggle" type="button" aria-label="Play"></button>
      <input type="range" min="0" max="1000" step="1" value="0" aria-label="Step through the encounter">
      <button class="ec-restart" type="button" aria-label="Restart">${icon("again")}<span>Restart</span></button>
     </div>
    </div>
    <div class="ec-notes">
     <div class="ec-current" aria-live="polite" aria-atomic="true">
      <div class="ec-status"><div class="ec-label"></div><div class="ec-steps" aria-hidden="true">${steps.map(() => "<span></span>").join("")}</div></div>
      <h2></h2>
      <p id="ec-body"></p>
     </div>
     <div class="ec-actions">
      <h3 id="ec-change">${question}</h3>
      <div class="ec-tools" role="group" aria-labelledby="ec-change"></div>
     </div>
    </div>
   </div>
   <div class="ec-explain">
    <p>${explain}</p>
    <div class="ec-links"><a href="#measurements">${more} ↓</a><a href="index.html#experiments">Other experiments →</a></div>
   </div>`,
    );
    const get = (q) => root.querySelector(q);
    const toggle = get(".ec-toggle"),
      slider = get("input"),
      canvas = get("canvas"),
      c = canvas.getContext("2d");
    const reduced = matchMedia("(prefers-reduced-motion: reduce)");
    const duration = steps.at(-1)[0] + settle,
      pills = [...root.querySelectorAll(".ec-steps span")];
    let active = initial || choices[0][0],
      time = 0,
      ready = false,
      running = false,
      inView = false,
      frame,
      previous,
      stage = -1,
      lastText = "";
    const buttons = choices.map(([id, label]) => {
      const button = document.createElement("button");
      button.type = "button";
      button.dataset.setting = id;
      button.innerHTML = "<span aria-hidden='true'></span>" + label;
      get(".ec-tools").append(button);
      button.addEventListener("click", () => set(id, true));
      return button;
    });
    function resize() {
      const { clientWidth: w, clientHeight: h } = canvas;
      if (!w || !h) return;
      const ratio = Math.min(3, Math.max(1.5, devicePixelRatio));
      canvas.width = Math.round(w * ratio);
      canvas.height = Math.round(h * ratio);
      paint();
    }
    function paint() {
      if (!ready || !canvas.width) return;
      const w = canvas.clientWidth < 490 ? 510 : 680,
        h = (w * canvas.height) / canvas.width;
      const scale = canvas.width / w;
      c.setTransform(scale, 0, 0, scale, 0, 0);
      c.clearRect(0, 0, w, h);
      c.save();
      c.lineJoin = "round";
      c.lineCap = "round";
      const current = steps.findLastIndex(([start]) => time >= start);
      const [start, name] = steps[current],
        next = steps[current + 1]?.[0] || duration;
      const text = render({
        c,
        w,
        h,
        t: time,
        mode: active,
        stage: current,
        amount: ramp(time, start, next + 0.0001),
        reduced: reduced.matches,
      });
      c.restore();
      slider.value = Math.round((1000 * time) / duration);
      if (stage !== current || lastText !== text.join(" ")) {
        stage = current;
        lastText = text.join(" ");
        get(".ec-label").textContent = name;
        get("h2").textContent = text[0];
        get("#ec-body").textContent = text[1];
        canvas.setAttribute("aria-label", lastText);
        slider.setAttribute("aria-valuetext", name + " · " + text[0]);
        pills.forEach((e, i) => e.toggleAttribute("data-on", i <= stage));
        root.dataset.phase = String(stage);
      }
    }
    function run(now) {
      if (previous)
        time = Math.min(duration, time + Math.min(now - previous, 100) / 1000);
      previous = now;
      paint();
      if (time >= duration) {
        play(false);
        finish?.(active);
      } else if (running) frame = requestAnimationFrame(run);
    }
    function schedule() {
      cancelAnimationFrame(frame);
      previous = null;
      if (inView && running && ready && !document.hidden)
        frame = requestAnimationFrame(run);
    }
    function play(on) {
      running = on;
      if (on && time >= duration) time = 0;
      const label = on ? "Pause" : time >= duration ? "Replay" : "Play";
      toggle.innerHTML = icon(on ? "pause" : "play") + label;
      toggle.setAttribute("aria-label", label);
      schedule();
    }
    function set(id, user) {
      active = id;
      root.dataset.choice = id;
      buttons.forEach((b) =>
        b.setAttribute("aria-pressed", b.dataset.setting === id),
      );
      time = user && reduced.matches ? duration : 0;
      if (ready) select?.(id, user);
      paint();
      play(ready && !reduced.matches);
    }
    slider.oninput = () => {
      time = (duration * slider.valueAsNumber) / 1000;
      play(false);
      paint();
    };
    toggle.onclick = () => play(!running);
    get(".ec-restart").onclick = () => {
      time = 0;
      paint();
      play(!reduced.matches);
    };
    const io = new IntersectionObserver(
      ([e]) => {
        inView = e.isIntersecting;
        schedule();
      },
      { threshold: 0.06 },
    );
    io.observe(canvas);
    document.addEventListener("visibilitychange", schedule);
    new ResizeObserver(resize).observe(canvas);
    document.fonts.ready.then(resize);
    reduced.addEventListener("change", () => play(false));
    function enable(on) {
      for (const el of [slider, toggle, get(".ec-restart"), ...buttons])
        el.disabled = !on;
    }
    get("h2").textContent = "Loading the experiment…";
    enable(false);
    set(active, false);
    return {
      start(id = active) {
        resize();
        ready = true;
        enable(true);
        set(id, false);
      },
      error(message) {
        play(false);
        enable(false);
        ready = false;
        get("h2").textContent = "Couldn’t load the experiment.";
        get("#ec-body").textContent = message;
      },
      update() {
        paint();
      },
      get choice() {
        return active;
      },
    };
  }
  return {
    tau,
    clamp,
    ramp,
    ease,
    mix,
    point,
    dot,
    trail,
    halo,
    tag,
    swimmer,
    bite,
    berry,
    mount,
  };
})();
