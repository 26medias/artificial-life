// Two copies of one instant, followed until the biter misses or bites.
// All paths and outcomes come from the simulator, including on a replay.
"use strict";
const ChaseView = (() => {
  const dialog = document.getElementById("pd-eye");
  const el = (name) => document.getElementById("chase-" + name);
  const eye = (name) => document.getElementById("eye-" + name);
  const buttons = [...dialog.querySelectorAll("[data-chase]")];
  const targets = [el("empty"), el("warned")],
    badges = [el("left"), el("right")];
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
  let selected,
    net,
    original,
    version = 0;
  const panel = document.getElementById("chase");
  const answers = {
    first: "Pip bitten",
    second: "Moss bitten",
    safe: "Both safe",
  };
  const move = el("move"),
    hide = el("hide");
  let scene,
    brain,
    early,
    angle,
    runs,
    marks,
    time,
    end,
    previous,
    request,
    visible = true;
  function stop() {
    ++version;
    cancelAnimationFrame(request);
    request = null;
  }
  function say(node, t) {
    if (node.textContent !== t) node.textContent = t;
  }
  function explain() {
    const [a, b] = runs;
    const full = time >= end,
      hidden = hide.checked;
    let title, text;
    if (!full) {
      title =
        early && time < 12
          ? "The biter is taking aim."
          : "Watch the gap between Pip and Moss.";
      text = hidden
        ? "The dotted ring marks Moss. Pip can’t see Moss, but the two can still touch."
        : "The biter lunges in a straight line. It stops at the first swimmer it hits.";
      const { changed, warnedTouch } = marks;
      if (a.frames.length - 1 <= time || b.frames.length - 1 <= time) {
        const first = a.frames.length < b.frames.length ? a : b;
        if (first.outcome !== "safe") {
          title =
            (first.outcome === "first" ? "Pip" : "Moss") + " gets bitten.";
          text =
            "We paused that pond at the bite. Watch what happens in the other pond.";
        }
      } else if (warnedTouch !== null && time >= warnedTouch) {
        title = "The two swimmers touch.";
        text =
          "With the warning, their bodies first meet on stroke " +
          warnedTouch +
          ".";
      } else if (changed !== null && time >= changed && !hidden) {
        title = "Pip changes course.";
        text =
          "Only Moss got the warning. Pip’s two paths start to differ on stroke " +
          changed +
          ".";
      }
    } else {
      if (a.outcome === b.outcome) {
        title =
          a.outcome === "safe"
            ? "Everybody escapes."
            : (a.outcome === "first" ? "Pip" : "Moss") +
              " gets bitten either way.";
        const delay = b.step - a.step;
        text = delay
          ? "With the warning the bite comes " +
            Math.abs(delay) +
            " stroke" +
            (Math.abs(delay) === 1 ? "" : "s") +
            (delay > 0 ? " later." : " earlier.")
          : "The warning leaves the outcome unchanged.";
      } else if (b.outcome === "safe") {
        title =
          "The warning saves " +
          (a.outcome === "second" ? "Moss" : "Pip") +
          ".";
        text = "With the copied memory, both slip past the biter.";
      } else if (a.outcome === "safe") {
        title =
          (b.outcome === "first" ? "Pip" : "Moss") +
          " gets bitten only with the warning.";
        text =
          b.outcome === "first"
            ? "Only Moss got a new memory. A change in how Moss swims changes Pip’s path too."
            : "The extra memory put Moss in the biter’s path.";
      } else {
        title = "A different swimmer gets bitten.";
        text =
          "One swimmer gets away at the other’s expense. The biter still aimed at Pip.";
      }
      if (hidden)
        text +=
          " Pip can’t see Moss in either pond. Moss can still see and touch Pip.";
      else if (!early && angle === 12)
        text =
          "Pip’s paths start to differ on stroke " +
          marks.changed +
          ". With the warning, the two swimmers touch on stroke " +
          marks.warnedTouch +
          ". Try hiding Moss from Pip.";
      else if (
        early &&
        angle === 4 &&
        b.outcome === "safe" &&
        a.outcome !== "safe"
      )
        text += " Start Moss farther aside. Will that help even more?";
      else if (early && angle === 12)
        text += " Move Moss a little closer to the line of attack.";
      else if (angle !== 12) text += " Try starting Moss farther aside.";
    }
    say(el("result"), title);
    say(el("why"), text);
  }
  function paint() {
    if (!dialog.open || !runs || document.getElementById("chase").hidden)
      return;
    const pos = Math.floor(time);
    for (const [i, run] of runs.entries()) {
      const t = Math.min(time, run.frames.length - 1);
      const frame = Math.ceil(t);
      const done = t === run.frames.length - 1;
      const text = done
        ? answers[run.outcome]
        : early && pos < 12
          ? "Aiming"
          : "Charging";
      const badge = badges[i];
      say(badge, text);
      badge.dataset.result = done ? run.outcome : "";
      const canvas = targets[i];
      canvas.setAttribute(
        "aria-label",
        (i ? "With warning. " : "No warning. ") + text,
      );
      PondArt.render(canvas, run.frames.slice(0, frame + 1), {
        names: (id) => (id === 1 ? "Pip" : "Moss"),
        fraction: t - frame + 1,
        trace: true,
        labels: false,
        chargeLine: true,
        escaped: done && run.outcome === "safe",
        pair: {
          hidden: hide.checked,
          bitten:
            done && run.outcome !== "safe"
              ? run.outcome === "first"
                ? 1
                : 2
              : null,
        },
      });
    }
    move.value = pos;
    move.setAttribute("aria-valuetext", "Stroke " + pos + " of " + end);
    say(el("pos"), pos + " / " + end);
    say(
      el("play"),
      request != null ? "Pause" : time >= end ? "Replay" : "Play",
    );
    explain();
  }
  function advance(now) {
    if (!dialog.open) {
      stop();
      return;
    }
    if (visible && !document.hidden) {
      time = Math.min(end, time + Math.min(80, now - previous) * 0.006);
    }
    previous = now;
    request = time >= end ? null : requestAnimationFrame(advance);
    paint();
  }
  function play() {
    stop();
    if (time >= end) time = 0;
    previous = performance.now();
    request = requestAnimationFrame(advance);
    paint();
  }
  function start(pos, opts = null) {
    stop();
    angle = pos;
    const current = early
      ? PondSight.setup(SecondChances.quiet(brain, selected, "before"), brain)
      : scene;
    runs = TwoSwimmers.pair(current, pos, brain, {
      snapshot: PondArt.record,
      hidden: hide.checked,
    });
    const settings = { seed: selected, net, angle, hidden: hide.checked };
    if (!ChaseStudy.matches(runs, settings)) {
      problem(
        "This replay differs from the measured result. Try reloading the page.",
      );
      return;
    }
    ChaseStudy.show(settings, (s) => load(s, null, true));
    marks = TwoSwimmers.milestones(runs);
    end = Math.max(...runs.map((r) => r.frames.length)) - 1;
    move.max = end;
    eye("title").textContent = "Who gets bitten if we warn Moss?";
    eye("where").textContent = early
      ? "Pond " + selected + " · Brain " + net + " · Before aim"
      : "Pond 87 · Just before the charge";
    el("setup").textContent = early
      ? "We give both animals the same trained brain and start a second before the lunge in pond " +
        selected +
        ". Pip has experienced one bite in an otherwise empty pond. The names identify the two animals even when you change their brains."
      : "We pause the return attack in pond 87 and add Moss. Pip has already seen the biter taking aim. We chose this example before testing new ponds.";
    for (const b of buttons)
      b.setAttribute(
        "aria-pressed",
        String(+b.dataset.chase === Math.abs(pos)),
      );
    el("next").textContent = early ? "Back to pond 87 →" : "Try a new pond →";
    const url = new URLSearchParams({ chase: pos });
    if (early) url.set("case", selected);
    if (net !== "Pip") url.set("net", net);
    if (hide.checked) url.set("hidden", 1);
    eye("link").href = "vivarium.html?" + url;
    const initial = Number(opts?.get("move"));
    const seek =
      opts?.has("move") &&
      Number.isInteger(initial) &&
      initial >= 0 &&
      initial <= end;
    time = seek ? initial : reduced.matches ? end : 0;
    if (seek || reduced.matches) paint();
    else play();
  }
  let retry = null;
  function problem(message) {
    panel.hidden = true;
    eye("link").hidden = true;
    eye("wait").hidden = false;
    eye("wait").textContent = message;
    eye("title").textContent = "Chase unavailable";
    eye("where").textContent = "Your pond is safe";
  }
  async function load(s, opts = null, focus = false) {
    stop();
    const current = version;
    retry = () => load(s, opts, focus);
    angle = s.angle;
    runs = null;
    panel.hidden = true;
    eye("link").hidden = true;
    eye("wait").hidden = false;
    eye("wait").textContent = "Preparing two copies of the pond…";
    eye("where").textContent = "Pond " + s.seed;
    eye("title").textContent = "Who gets bitten if we warn Moss?";
    if (focus) eye("chase").focus({ preventScroll: true });
    dialog.scrollTop = 0;
    let model;
    try {
      model =
        s.seed === 87 ? original : await ChaseStudy.network(s.net, original);
    } catch {
      if (version === current)
        problem(
          "Couldn’t load this study. Choose Your pond to return to Pip, or choose Run the chase to retry.",
        );
      return;
    }
    if (version !== current || !dialog.open) return;
    brain = model;
    selected = s.seed;
    net = s.net;
    early = selected !== 87;
    hide.checked = s.hidden;
    eye("wait").hidden = true;
    eye("link").hidden = false;
    panel.hidden = false;
    el("more").open = false;
    el("how").open = false;
    start(s.angle, opts);
  }
  function open(network, example, offset, opts) {
    scene = example;
    original = network;
    load(ChaseStudy.parse(opts, offset), opts);
  }
  el("play").onclick = () => {
    if (request == null) play();
    else {
      stop();
      time = Math.floor(time);
      paint();
    }
  };
  move.oninput = () => {
    stop();
    time = Number(move.value);
    paint();
  };
  hide.onchange = () => start(angle);
  for (const b of buttons)
    b.onclick = () => start((angle < 0 ? -1 : 1) * Number(b.dataset.chase));
  el("next").onclick = () => {
    load(
      {
        seed: early ? 87 : 46135,
        net: "Pip",
        angle: early ? 12 : 4,
        hidden: false,
      },
      null,
      true,
    );
  };
  dialog.addEventListener("close", stop);
  new ResizeObserver(paint).observe(targets[0]);
  new IntersectionObserver(([e]) => {
    visible = e.isIntersecting;
  }).observe(dialog.querySelector(".chase-scenes"));
  function leave() {
    stop();
    eye("wait").hidden = true;
  }
  return {
    open,
    stop: leave,
    position: () => Math.abs(angle),
    retry: () => {
      if (panel.hidden) retry?.();
    },
  };
})();
