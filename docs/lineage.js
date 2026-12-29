// Two time scales. The moving creatures run a frozen network on new shores.
// Family trees and recorded actions come from study 116.
"use strict";
(() => {
  const A = AngleWorld,
    B = BloomWorld;
  const $ = (id) => document.getElementById(id),
    all = (sel, node = document) => Array.from(node.querySelectorAll(sel));
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const labels = {
    quarter: "Fast regrowth",
    eighth: "Slow regrowth",
    drift: "Drifting food",
    rooted: "Rooted body",
    hidden: "Recall hidden",
    neutral: "Equal chance",
  };
  const notes = {
    quarter: "After each step a quarter of the missing food grows back.",
    eighth:
      "A quarter of the missing food returns each step on the left, one eighth on the right.",
    drift:
      "Slow regrowth, plus a current. The food moves one patch to the right after each step. The surfaces stay in place.",
    rooted: "Slow regrowth. The roots keep this body still, even after a bite.",
    hidden:
      "Slow regrowth. The brain can’t look up the results of past meals. It can still feel the last bite.",
    neutral:
      "Each parent has an equal chance, regardless of its body. We draw family trees without simulating meals.",
  };
  const options = Object.keys(labels);
  const angle = (i) => A.degrees[i] + "°",
    number = (x) => String(+x.toFixed(2));
  const set = (el, text) => {
    if (el.textContent !== text) el.textContent = text;
  };
  const choose = (el, values, fn) => {
    el.replaceChildren(...values.map((k) => new Option(fn(k), k)));
  };
  const range = (size, offset = 1) =>
    Array.from({ length: size }, (_, i) => i + offset);
  const field = new URLSearchParams(location.search);
  const read = (key, min, max, defaultValue) => {
    const v = field.get(key),
      n = Number(v);
    return v !== null &&
      /^\d+$/.test(v) &&
      Number.isInteger(n) &&
      n >= min &&
      n <= max
      ? n
      : defaultValue;
  };
  const request = async (url) => {
    const res = await fetch(url);
    if (!res.ok) throw Error("Could not load " + url);
    return res.json();
  };
  const build = (arm) =>
    "build.html?arms=" +
    range(8, 0)
      .map((i) => +(i === 0 || i === arm + 1))
      .join("") +
    "&walk=1";
  const icons = A.degrees.map((deg, j) => {
    // Rotate each diagram so the two tips read as a straight line or a crook.
    const arm =
      '<path d="M0-4 Q7-6 13-3 L13 3 Q7 6 0 4Z" fill="currentColor"/><g transform="translate(13)">' +
      range(8, 0)
        .map(
          (i) =>
            `<ellipse rx="2.6" ry="2.3" cx="3.4" transform="rotate(${45 * i})" fill="currentColor"/>`,
        )
        .join("") +
      '<circle r="3.35" fill="#0a3541" stroke="#f3f1c0" stroke-width=".7"/></g>';
    return `<svg viewBox="-20 -20 40 40" aria-hidden="true"><g transform="translate(0 ${[6, 5, 2, 0][j]})">
<g transform="rotate(${-90 - deg / 2})">${arm}</g><g transform="rotate(${-90 + deg / 2})">${arm}</g>
<circle r="7.8" fill="currentColor"/><circle r="5.9" fill="#144853" stroke="#fcf5c6" stroke-width=".95"/>
<circle r="2.8" fill="${j === 3 ? "#ffda6d" : "#acead6"}"/><circle cx="-.9" cy="-.9" r="1" fill="#ffffde"/></g></svg>`;
  });
  const outcome = (rows) => {
    const end = rows.at(-1);
    if (end.alive) return "Survives all 48 steps";
    return (
      (!end.after[0]
        ? !end.after[1]
          ? "Both hit zero"
          : "Starves"
        : "Fatal injury") +
      " at step " +
      rows.length
    );
  };
  const action = (run, r) =>
    r.action
      ? "Arm " + String.fromCharCode(65 + run.world.slots[r.action - 1])
      : "Wait";
  function receipt(run, node, t, phase) {
    const rows = run.rows,
      i = Math.min(t, rows.length - 1),
      r = rows[i],
      over = t > i;
    const values = over || phase > 0.46 ? r.after : r.before.stores;
    const label = over
      ? outcome(rows)
      : action(run, r) +
        " · " +
        number(r.received) +
        " food" +
        (r.damage ? " · " + number(r.damage) + " harm" : " − 2 spent");
    const line = node.querySelector(".receipt");
    set(line, label);
    line.classList.toggle("danger", !!r.damage || over);
    const result = node.querySelector(".result");
    if (result) {
      set(
        result,
        !r.alive || i === 47
          ? outcome(rows)
          : (r.received >= 2 ? "+" : "−") +
              number(Math.abs(r.received - 2)) +
              " after cost",
      );
      result.className =
        "result" + (!r.alive || r.received < 2 ? " hurt" : " ok");
    }
    all(".meters div", node).forEach((meter, k) => {
      set(meter.firstElementChild, number(values[k]));
      meter.querySelector("i").style.width = (values[k] * 100) / 12 + "%";
    });
    node
      .querySelector("canvas")
      .setAttribute(
        "aria-label",
        angle(run.world.slots[1] - 1) +
          " body. Step " +
          (i + 1) +
          ". " +
          label +
          ". Energy " +
          number(values[0]) +
          ". Health " +
          number(values[1]) +
          ".",
      );
  }
  function player(root, onStep) {
    const figures = all("figure", root),
      controls = root.querySelector(".transport");
    const [play, back, next] = all("button", controls),
      step = controls.querySelector("input"),
      now = controls.querySelector("label");
    let runs = [],
      beds = [],
      t = 0,
      phase = 1,
      last = 0,
      limit = 0,
      active = false,
      frame = 0,
      stop = null;
    for (const fig of figures)
      fig.querySelector(".meters").innerHTML = ["Energy", "Health"]
        .map((name) => `<div>${name}<b></b><span><i></i></span></div>`)
        .join("");
    function draw() {
      runs.forEach(({ world, rows }, i) =>
        BloomArt.draw(
          figures[i].querySelector("canvas"),
          beds[i],
          world,
          rows,
          t,
          phase,
          Math.min(rows.length, t + phase),
        ),
      );
    }
    function sync() {
      set(play, active ? "Pause" : t === limit - 1 ? "Replay" : "Play");
      back.disabled = !t;
      next.disabled = t >= limit - 1;
      step.value = t + 1;
      set(now, "Step " + (t + 1));
      runs.forEach((run, i) => receipt(run, figures[i], t, phase));
      onStep?.(runs, t);
    }
    function pause() {
      cancelAnimationFrame(frame);
      active = false;
      phase = 1;
      if (runs.length) {
        draw();
        sync();
      }
    }
    function jump(i) {
      t = Math.max(0, Math.min(limit - 1, i));
      pause();
    }
    function advance(stamp) {
      if (!active) return;
      const prev = phase;
      phase +=
        last === 0 || document.hidden
          ? 0
          : Math.min(86, stamp - last) / (root.id === "ancestor" ? 745 : 920);
      last = stamp;
      if (phase >= 1) {
        if (t >= limit - 1 || stop === t) {
          pause();
          return;
        }
        t++;
        phase = 0;
        sync();
      } else if (phase > 0.46 && prev <= 0.46) {
        runs.forEach((run, i) => receipt(run, figures[i], t, phase));
      }
      draw();
      frame = requestAnimationFrame(advance);
    }
    function begin(until = null, again = false) {
      cancelAnimationFrame(frame);
      if (again || t >= limit - 1) {
        t = 0;
        phase = 0;
      }
      stop = until;
      last = 0;
      active = true;
      sync();
      draw();
      frame = requestAnimationFrame(advance);
    }
    function show(list, i) {
      runs = list;
      beds = runs.map((r) => BloomArt.seabed(r.world));
      limit = Math.max(...runs.map((r) => r.rows.length));
      step.max = limit;
      jump(i);
    }
    back.onclick = () => jump(t - 1);
    next.onclick = () => jump(t + 1);
    step.oninput = () => jump(+step.value - 1);
    play.onclick = () => (active ? pause() : begin());
    new ResizeObserver(draw).observe(root);
    return { pause, show, jump, begin };
  }
  let data,
    brain,
    shore = 20,
    arm = 3,
    other = "eighth";
  const isIntro = () =>
    shore === data.example && arm === 3 && other === "eighth";
  function tell([, b], t) {
    const row = b.rows[Math.min(t, b.rows.length - 1)]; // A shorter life stays at its last decision.
    let line;
    if (isIntro()) {
      line =
        t < 2
          ? "Each eats five units from a full patch. Watch the arms alternate. The other arm brings them back to their starting place."
          : t < 12
            ? "The same two meals, over and over. On the left, 2.19 food covers the cost of 2. On the right, 1.17 leaves the creature a little hungrier each time."
            : "Thirteen bites, no injuries. Food grows back too slowly on the right. The creature starves with full health. Try moving the food.";
      if (t > 12)
        line =
          "The fast shore supports the return trip. The other creature died on step 13, even though it ate every time.";
    } else if (shore === data.example && arm === 3 && other === "drift") {
      line =
        "Now both can live for 48 steps. A current brings food onto the old patch, even though it still grows back slowly.";
    } else {
      const visits = b.rows
        .slice(0, t + 1)
        .filter((r) => r.action)
        .map((r) => B.address(r.contact));
      const patches = new Set(visits).size;
      const times = visits.length;
      line =
        "On the right, " +
        times +
        (times === 1 ? " meal" : " meals") +
        " from " +
        patches +
        (patches === 1 ? " patch. " : " patches. ");
      line +=
        !row.alive || t === 47
          ? outcome(b.rows) + "."
          : row.damage
            ? "Eating the last meal cost health. A patch can be both nourishing and harmful."
            : !row.action
              ? "It waited. Even a step without a bite costs two energy."
              : row.received >= 2
                ? "The last bite paid for this step."
                : "The last bite was too small to pay for this step.";
    }
    set($("narration"), line);
    set(
      $("turn"),
      isIntro()
        ? t < 2
          ? "First return"
          : t < 12
            ? "Skip to step 13"
            : "Move the food"
        : other === "drift"
          ? "Stop the current"
          : "See the ending",
    );
    $("turn").onclick = () => {
      if (isIntro() && t >= 12) {
        other = "drift";
        preview(12);
      } else if (isIntro()) life.jump(t < 2 ? 2 : 12);
      else if (other === "drift") {
        other = "eighth";
        preview(t);
      } else life.jump(47);
    };
  }
  const life = player($("meals"), tell);
  function preview(i = 2, animate = false) {
    $("shore").value = shore + 1;
    $("contrast").value = other;
    $("worldNote").textContent = notes[other];
    $("otherTitle").textContent = labels[other];
    $("edit").href = build(arm);
    all("#forms button").forEach((btn, j) =>
      btn.setAttribute("aria-pressed", j === arm),
    );
    const lives = ["quarter", other].map((k) =>
      A.live(data, brain, k, arm, shore),
    );
    life.show(lives, i);
    if (animate && !reduced.matches) {
      const view = $("twins").getBoundingClientRect();
      if (view.bottom < 80) $("meals").scrollIntoView();
      life.begin(isIntro() ? 12 : null, true);
    }
  }
  function setup() {
    choose($("shore"), range(data.worlds.length), (n) => "Shore " + n);
    choose($("contrast"), A.kinds.slice(1), (k) => labels[k]);
    for (const [j, icon] of icons.entries()) {
      const btn = document.createElement("button");
      btn.dataset.arm = j;
      btn.innerHTML = icon + angle(j);
      btn.onclick = () => {
        arm = j;
        preview(2, !reduced.matches);
      };
      $("forms").append(btn);
    }
    $("shore").onchange = (e) => {
      shore = +e.target.value - 1;
      preview(2, true);
    };
    $("contrast").onchange = (e) => {
      other = e.target.value;
      preview(2, true);
    };
    $("start").onclick = () => {
      arm = 3;
      other = "eighth";
      shore = data.example;
      preview(2, true);
    };
    $("meals").hidden = false;
    $("loading").hidden = true;
    preview(2, !location.hash);
    const bars = $("bars116");
    for (const k of options) {
      const p = data.opposite[k] * 100;
      const div = document.createElement("div");
      div.className = "line";
      div.innerHTML = `<span>${labels[k]}</span><div><i style="width:${2 * p}%"></i></div><b>${p.toFixed(1)}</b>`;
      bars.append(div);
    }
  }

  let pop,
    gen = read("generation", 0, 24, 24),
    kind = options.slice(1).includes(field.get("setting"))
      ? field.get("setting")
      : "eighth";
  let ticket = 0,
    timer = null,
    trace = null,
    branch = null;
  const db = new Map(),
    grids = all("#groups section");
  const past = player($("ancestor"));
  const dialog = $("history");
  const side = (j) => (j === 0 ? "quarter" : kind);
  const trackLine = (tree, seen, t) => {
    const x = (i) => 32 + i * 17.1,
      y = (count) => 68 - count;
    const path = (v, n) =>
      "M" +
      v
        .slice(0, n + 1)
        .map((s, j) => [x(j), y(s)].join(","))
        .join(" L");
    const straight = tree.map((g) => g.counts[3]);
    const chart = (
      v,
      color,
    ) => `<path d="${path(v, t)}" stroke="${color}" fill="none" stroke-linecap="round" stroke-linejoin="round" stroke-width="3"/>
 <circle cx="${x(t)}" cy="${y(v[t])}" r="5" fill="${color}" stroke="#0b3340" stroke-width="1.5"/>`;
    return `<path d="M32 4h410 M32 68h410" stroke="#95c8c459"/>
 <path d="M32 52h410" stroke="#94c8bc90" stroke-dasharray="4 4"/>
 <text x="1" y="10">64</text><text x="1" y="57">16</text>
 <path d="${path(straight, 24)}" stroke="#feeeb14d" fill="none" stroke-width="2.5"/>
 <path d="M${x(t)} 2V68" stroke="#c6f1e6bd" stroke-width="1.5"/>
 ${chart(straight, "#ffda6d")}${
   seen && t >= trace.t
     ? chart(
         seen.map((row) => row.length),
         "#f6fff5",
       )
     : ""
 }
 <text x="32" y="90">Founders</text><text x="442" y="90" text-anchor="end">Generation 24</text>`;
  };
  function updateTrace() {
    $("highlight").hidden = !trace;
    if (!trace) return;
    const start = trace.t;
    let directions = "White rings and line show ";
    if (trace.both) directions += "baby 55’s family.";
    else
      directions +=
        labels[trace.kind].toLowerCase() +
        " #" +
        (trace.i + 1) +
        "’s family from generation " +
        start +
        ".";
    if (gen >= start) {
      const counts = Object.keys(trace.families).map(
        (k) => trace.families[k][gen].length,
      );
      directions += " " + counts.join(" vs ") + " of 64.";
    } else directions += " This baby is born in generation " + start + ".";
    $("highlight").firstElementChild.textContent = directions;
  }
  function familyNote() {
    let note = notes[kind] + " ";
    note +=
      kind === "neutral"
        ? "It uses the same starting groups and mutation rule."
        : "The two groups start with the same 64 shapes and the same set of shores. The children get fresh shores.";
    $("sampling").textContent =
      note +
      " A gold line counts straight bodies. The dotted line marks the 16 founders with that shape.";
  }
  function refresh() {
    if (!pop) return;
    $("generation").value = gen;
    $("clock").querySelector("label").textContent = "Generation " + gen;
    const [play, prev, next] = all("#clock button");
    set(play, timer ? "Pause" : gen === 24 ? "Replay" : "Play");
    next.disabled = gen === 24;
    prev.disabled = !gen;
    $("groupTitle").textContent = labels[kind];
    updateTrace();
    const counts = [];
    for (const [j, section] of grids.entries()) {
      const key = side(j),
        tree = pop.trees[key],
        batch = tree[gen],
        n = batch.counts[3];
      counts.push(n);
      const seen = trace?.families[key],
        group = section.querySelector(".school");
      const row = seen && gen >= trace.t ? new Set(seen[gen]) : null;
      set(section.querySelector(".headcount p"), n + " of 64 straight");
      all("button", group).forEach((btn, i) => {
        const which = batch.angles[i],
          desc =
            labels[key] +
            ", generation " +
            gen +
            ", creature " +
            (i + 1) +
            ", " +
            angle(which) +
            (row?.has(i) ? ", in the family" : "");
        if (btn.dataset.arm !== String(which)) {
          btn.dataset.arm = which;
          btn.innerHTML = icons[which];
        }
        btn.setAttribute("aria-label", desc);
        btn.title = desc;
        btn.className =
          (which === 3 ? "straight " : "") +
          (row ? (row.has(i) ? "member" : "faint") : "");
      });
      const svg = section.querySelector(":scope > svg");
      svg.innerHTML = trackLine(tree, seen, gen);
      svg.setAttribute(
        "aria-label",
        "Straight bodies by generation. " +
          tree.map((g) => g.counts[3]).join(", ") +
          (seen
            ? ". Family members " + seen.map((a) => a.length).join(", ")
            : ""),
      );
    }
    const [left, right] = counts;
    let report;
    if (gen === 0)
      report =
        "Each group begins with the same four shapes. Follow the gold bodies with opposite arms.";
    else if (trace?.both)
      report =
        gen === 1
          ? "The same parent, the same change from 90° to 180°. Baby 55 lives for 48 steps in both groups."
          : "The white line counts everyone descended from baby 55, even after another mutation. The gold line counts straight bodies, whatever their family.";
    else if (trace)
      report =
        "Even a relative with a different shape has a white ring. Pick any creature to see its full ancestry.";
    else if (gen === 24 && kind === "eighth" && pop.id === 1)
      report =
        "Both started with 16 straight bodies. After 24 generations there are 54 on the fast shore and none on the slow one. What if a current brings in fresh food?";
    else if (gen === 24 && kind === "drift" && pop.id === 1)
      report =
        "Moving the food changes the ending. With slow regrowth there were no straight bodies left. With the current, 51 of the 64 have straight arms.";
    else if (kind === "neutral")
      report =
        "On the right, every parent has the same chance to reproduce. Even with no advantage, the count can change by chance.";
    else if (kind === "drift")
      report =
        "The food on the right still grows back slowly. A current keeps carrying it across the old patches.";
    else if (kind === "rooted" || kind === "hidden")
      report =
        notes[kind] + " Watch whether that changes which bodies become common.";
    else
      report =
        left === right
          ? "Both groups have the same number of straight bodies right now."
          : "At this point there are " +
            Math.abs(left - right) +
            " more straight bodies with " +
            (left > right ? "fast" : "slow") +
            " regrowth.";
    set($("outcome"), report);
    set(
      $("current"),
      kind === "drift" ? "Stop the current" : "Let food drift →",
    );
  }
  function stop() {
    clearInterval(timer);
    timer = null;
    set($("evolve"), gen === 24 ? "Replay" : "Play");
  }
  function jump(t) {
    stop();
    gen = Math.min(24, Math.max(0, t));
    refresh();
  }
  function run() {
    if (timer) return stop();
    life.pause();
    if (gen === 24) gen = trace?.t ?? 0;
    timer = setInterval(() => {
      if (document.hidden) return;
      gen++;
      if (gen === 24) stop();
      refresh();
    }, 555);
    refresh();
  }
  function right(k) {
    stop();
    trace = null;
    kind = k;
    $("treatment").value = k;
    familyNote();
    refresh();
  }
  function center() {
    const node = $("fate"),
      r = node.getBoundingClientRect();
    if (r.top < 0 || r.bottom > innerHeight)
      node.scrollIntoView({ block: "start" });
  }
  function follow(k, t, i, both = false, at = null) {
    if (t >= 24) return; // No children after the final census.
    stop();
    if (both) right("drift");
    else if (k !== "quarter" && kind !== k) right(k);
    const families = {};
    for (const name of both ? ["quarter", "drift"] : [k]) {
      families[name] = A.descendants(pop, name, t, i);
    }
    trace = { t, i, kind: k, both, families };
    jump(at ?? (reduced.matches ? 24 : t));
    center();
    if (at === null && !reduced.matches) run();
  }
  async function fetchGroup(n) {
    if (!db.has(n))
      db.set(
        n,
        request("ancestry/" + n + ".json")
          .then(A.population)
          .catch((e) => {
            db.delete(n);
            throw e;
          }),
      );
    return db.get(n);
  }
  async function group(n, cb) {
    stop();
    trace = null;
    const id = ++ticket;
    $("group").value = n;
    $("status").textContent = "Loading group " + n + "…";
    $("status").hidden = false;
    $("census").hidden = true;
    $("permalink").disabled = $("mutation").disabled = true;
    try {
      const next = await fetchGroup(n);
      if (ticket !== id) return;
      pop = next;
      $("status").hidden = true;
      $("census").hidden = false;
      $("permalink").disabled = $("mutation").disabled = false;
      familyNote();
      refresh();
      cb?.();
    } catch (e) {
      if (ticket !== id) return;
      $("status").textContent =
        "Couldn’t load that family tree. Choose another group or reload. " +
        e.message;
    }
  }
  function query(shareBranch = false) {
    const q = new URLSearchParams({
      group: pop.id,
      generation: gen,
      setting: kind,
    });
    if (shareBranch) {
      q.set("tree", branch.kind);
      q.set("born", branch.item.t);
      q.set("member", branch.item.i + 1);
      if (branch.kind !== "neutral") q.set("step", $("past").value);
    } else if (trace) {
      q.set("follow", trace.both ? "both" : trace.kind);
      q.set("born", trace.t);
      q.set("member", trace.i + 1);
    }
    const url = new URL(location.href);
    url.search = q;
    url.hash = "families";
    return url.href;
  }
  async function share(btn, modal = false) {
    stop();
    if (modal) past.pause();
    const href = query(modal);
    try {
      await navigator.clipboard.writeText(href);
      set(btn, "Copied");
      setTimeout(() => set(btn, "Copy link"), 1650);
    } catch {
      const out = modal ? $("message") : $("status");
      out.hidden = false;
      out.textContent = href;
    }
  }
  function initializeGroups() {
    choose($("group"), range(16), (n) => "Group " + n);
    choose($("treatment"), options.slice(1), (k) => labels[k]);
    $("treatment").value = kind;
    $("group").onchange = (e) => group(+e.target.value);
    $("treatment").onchange = (e) => right(e.target.value);
    $("current").onclick = () => right(kind === "drift" ? "eighth" : "drift");
    $("remove").onclick = () => {
      trace = null;
      jump(gen);
    };
    $("permalink").onclick = () => share($("permalink"));
    $("generation").oninput = (e) => jump(+e.target.value);
    const [play, prev, next] = all("#clock button");
    play.onclick = run;
    prev.onclick = () => jump(gen - 1);
    next.onclick = () => jump(gen + 1);
    $("mutation").onclick = mutation;
    $("traceBoth").onclick = () =>
      group(1, () => follow("quarter", 1, 54, true));
    $("first").innerHTML = icons[1] + " → " + icons[3];
    icons.forEach((icon, j) => {
      const label = document.createElement("span");
      label.className = "shape";
      label.innerHTML = icon + angle(j);
      $("keyShapes").append(label);
    });
    for (const [j, s] of grids.entries()) {
      const root = s.querySelector(".school");
      for (let i = 0; i < 64; i++) {
        const btn = document.createElement("button");
        btn.tabIndex = i ? -1 : 0;
        btn.onclick = () => inspect(side(j), gen, i);
        btn.onfocus = () => {
          for (const item of root.children)
            item.tabIndex = btn === item ? 0 : -1;
        };
        btn.onkeydown = (e) => {
          const cols =
            getComputedStyle(root).gridTemplateColumns.split(" ").length;
          const delta = {
            ArrowLeft: -1,
            ArrowRight: 1,
            ArrowUp: -cols,
            ArrowDown: cols,
            Home: -i,
            End: 63 - i,
          }[e.key];
          if (Number.isInteger(delta)) {
            e.preventDefault();
            root.children[i + delta]?.focus();
          }
        };
        root.append(btn);
      }
    }
    group(read("group", 1, 16, 1), () => {
      const person = read("member", 1, 64, 0) - 1,
        t = read("born", 0, 24, gen);
      if (location.hash === "#families" || location.hash === "#evidence")
        $(location.hash.slice(1)).scrollIntoView();
      if (person < 0) return;
      const tree = field.get("tree"),
        watch = field.get("follow");
      if (tree === "quarter" || tree === kind)
        inspect(tree, t, person, read("step", 1, 48, 1) - 1, false);
      else if (
        t < 24 &&
        (watch === "quarter" ||
          watch === kind ||
          (watch === "both" && t === 1 && person === 54 && pop.id === 1))
      ) {
        follow(
          watch === "both" ? "quarter" : watch,
          t,
          person,
          watch === "both",
          field.has("generation") ? gen : null,
        );
      }
    });
  }

  // Keep the selected line while moving up to a parent and back. Choosing
  // a different child starts a different line, with its own clickable trail.
  function inspect(k, t, i, step = 0, play = true) {
    stop();
    life.pause();
    past.pause();
    const line = A.ancestry(pop, k, t, i);
    branch = { kind: k, line, item: line.at(-1) };
    if (!dialog.open) dialog.showModal();
    show(t, step, play);
  }
  function show(t, step = 0, play = true) {
    const { kind: k, line } = branch;
    const a = (branch.item = line[t]),
      count = a.children?.length;
    past.pause();
    $("message").textContent = "";
    $("relative").textContent = "Generation " + t + " · #" + (a.i + 1);
    const inherited =
      t === 0
        ? "One of 64 founders."
        : a.changed
          ? "A mutation changed parent #" +
            (a.parent + 1) +
            "’s " +
            angle(line[t - 1].angle) +
            " angle to " +
            angle(a.angle) +
            "."
          : "Same angle as parent #" + (a.parent + 1) + ".";
    $("relation").textContent =
      labels[k] +
      ", group " +
      pop.id +
      ". " +
      angle(a.angle) +
      " arms. " +
      inherited;
    $("trailLabel").textContent =
      "Family by generation" +
      (line.some((x) => x.changed) ? " · Gold underline marks a mutation" : "");
    const trail = $("trail");
    trail.replaceChildren(
      ...line.map((item) => {
        const b = document.createElement("button");
        b.innerHTML = icons[item.angle] + item.t;
        b.className =
          (item.angle === 3 ? "straight " : "") +
          (item.changed ? "changed" : "");
        b.title =
          "Generation " +
          item.t +
          ", #" +
          (item.i + 1) +
          ", " +
          angle(item.angle) +
          (item.changed ? ", mutation" : "");
        b.setAttribute("aria-label", b.title);
        b.setAttribute("aria-pressed", item.t === t);
        b.onclick = () => {
          show(item.t);
          trail.children[item.t].focus({ preventScroll: true });
        };
        return b;
      }),
    );
    trail.scrollLeft =
      trail.children[t].offsetLeft -
      trail.offsetLeft -
      trail.clientWidth / 2 +
      24;
    $("ancestor").hidden = k === "neutral";
    const focus = t === 24 ? line[t - 1] : a;
    const babies =
      count === 0
        ? "No children."
        : count === 1
          ? "One child."
          : count + " children.";
    if (k === "neutral") {
      $("record").textContent =
        "Here chance alone chose each parent. No lives were simulated." +
        (count === undefined ? " We stopped at this birth." : " " + babies);
    } else {
      const life = A.replay(pop, k, focus.t, focus.i);
      $("who").textContent =
        (t === 24 ? "Parent #" : "#") +
        (focus.i + 1) +
        " · " +
        angle(focus.angle);
      const child = "The study stopped at birth. You’re watching its parent. ";
      $("record").textContent =
        (t === 24 ? child : "") +
        outcome(life.rows) +
        ". " +
        (t === 24 ? "" : babies);
      past.show([life], step);
      if (play && !reduced.matches) past.begin(null, true);
    }
    $("parentLink").hidden = t === 0;
    $("parentLink").textContent = k === "neutral" ? "Parent ↑" : "See parent ↑";
    $("parentLink").onclick = () => show(t - 1);
    $("relatives").hidden = t === 0 && !count;
    const kids = $("children");
    kids.parentElement.hidden = !count;
    if (count) {
      choose(kids, [-1, ...a.children], (n) =>
        n < 0
          ? "Select"
          : "#" + (n + 1) + " · " + angle(pop.trees[k][t + 1].angles[n]),
      );
      kids.onchange = () => {
        if (+kids.value >= 0) inspect(k, t + 1, +kids.value);
      };
    }
    $("inherit").href = build(a.angle);
    const trace = A.descendants(pop, k, t, a.i);
    const last = trace[24],
      same = last.filter((i) => pop.trees[k][24].angles[i] === a.angle).length;
    let ending;
    if (!last.length) {
      const end = trace.findIndex((g, j) => j > t && !g.length);
      ending =
        end === t + 1
          ? "The family line ends here."
          : "No descendants remain in generation " + end + ".";
    } else {
      ending =
        "By generation 24, " +
        last.length +
        " of 64 descend from this creature. " +
        same +
        " share its angle.";
    }
    $("familyTrace").hidden = t === 24;
    $("familyTrace").querySelector("p").textContent = ending;
    $("follow").hidden = !count;
    $("follow").onclick = () => {
      dialog.close();
      follow(k, t, a.i);
    };
    dialog.scrollTop = 0;
  }
  function mutation() {
    // Find an early change with many descendants in the selected group.
    let best = null;
    for (const k of ["quarter", kind]) {
      for (let t = 1; t < 24; t++) {
        const prev = pop.trees[k][t - 1];
        for (let i = 0; i < 64; i++) {
          if (prev.angles[prev.parents[i]] === pop.trees[k][t].angles[i])
            continue;
          const size = A.descendants(pop, k, t, i)[24].length;
          if (!best || size > best.size) best = { k, t, i, size };
        }
      }
    }
    if (best) inspect(best.k, best.t, best.i);
  }
  $("close").onclick = () => dialog.close();
  dialog.onclose = () => {
    past.pause();
    branch = null;
  };
  $("share").onclick = () => share($("share"), true);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      stop();
      life.pause();
      past.pause();
    }
  });
  const visible = new IntersectionObserver((entries) => {
    for (const row of entries)
      if (!row.isIntersecting) {
        if (row.target.id === "meals") life.pause();
        else stop();
      }
  });
  visible.observe($("meals"));
  visible.observe($("fate"));
  Promise.all([request("ancestry/shores.json"), request("feeding-brain.json")])
    .then(([raw, weights]) => {
      data = raw;
      brain = FeedingBrain.compile(weights);
      shore = raw.example;
      setup();
    })
    .catch((e) => {
      $("loading").textContent =
        "The live experiment needs the trained brain and 32 starting places. Reload to try again. " +
        e.message;
    })
    .finally(initializeGroups);
})();
