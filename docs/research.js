"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const rows = Array.from(document.querySelectorAll(".study"), (row) => ({
    row,
    topic: row.querySelector(".topic").textContent,
    text: row.textContent.replace(/\s+/g, " ").toLowerCase(),
  }));
  const query = $("search"),
    topic = $("topic"),
    clear = $("clear");
  const url = new URL(location.href);
  const flocking = "6 18 42 43 44 62 65 70 72 74 75 82";
  const endocrine =
    "8 12 20 23 28 29 34 35 47 53 55 64 77 78 79 80 88 89 92 120";
  const navigation = "21 94 95 96 97 98 99 100 102 104 108 109 110 111";
  const avoidance =
    "9 10 13 20 25 46 53 55 57 59 77 88 89 101 103 105 107 112 113 114 119 120 121 122";
  const terms = {
    flocking,
    flock: flocking,
    fear: avoidance,
    avoidance,
    predator: "6 18 25 42 65 70 72 74 75 82 113 119 120 121 122",
    attention: "4 5 52 58 64 113 121",
    occlusion: "4 5 51 52 113 121",
    moss: "121 122",
    warning: "112 113 119 122",
    checkpoint: "119",
    "training stages": "119",
    schooling: flocking,
    navigation: navigation + " 117 118",
    route: navigation + " 117 118",
    routes: navigation + " 117 118",
    detour: "117 118",
    hazel: "118",
    habit: "117 118",
    beetle: "117 118",
    touch: "117 118",
    obstacles: "117 118",
    wall: "117 118",
    feelers: "117 118",
    homing: navigation,
    odometry: "100 102 104 108 109 110 111",
    hunger:
      "78 79 80 81 83 84 85 86 87 88 89 90 93 107 108 109 110 111 114 115 116",
    nori: "78 79 80 81 115 116",
    feeding: "78 79 80 81 83 84 85 86 87 93 115 116",
    arms: "78 79 80 81 115 116",
    anatomy: "1 2 4 5 80 81 115 116 117 118",
    pebble: "112",
    ancestry: "11 24 37 38 39 84 85 87 91 92 105 106 112 116",
    inheritance: "11 24 37 38 39 84 85 87 91 92 105 106 112 116",
    newborn: "11 24 37 38 39 85 87 91 92 105 106 112 116",
    imitation: "40 41 101 103",
    recognition: "23 24 36 58 77 105 107 114",
    observation: "40 41 101 103",
    tool: "66 67 68 69 73 76",
    tools: "66 67 68 69 73 76",
    npc: "9 36 77 88 107 114",
    player: "107 114",
    firefly: "107 114",
    pip: "88 89 90 93 105 106 107 113 114 119 120 121 122",
    forgetting: "7 8 26 27 28 29 47 48 49 50",
    genes: "5 11 15 16 24 27 29 32 37 38 71 74 84 85 87 91 92 105 106 116",
    encoder: "2 51 52 53 58 88",
    embedding: "2 23 51 52 53 58 88",
    pca: "2",
    endocrine,
    hormones: endocrine,
    hormone: endocrine,
    mimicry: "37 38 39",
    communication: "14 15 16 17 19 22 40 41 101 103",
    rl: "14 26 27 28 29 30 34 35 46 53 67 68",
    vision:
      "2 6 9 13 18 25 36 37 38 39 42 51 52 53 54 55 56 57 58 59 60 61 62 63 64 65 70 72 74 75 77 119 121",
    smell: "14 15 16 17 19 22 58 59 60 61 63 64 117 118",
  };
  const paths = [...document.querySelectorAll("[data-path]")];
  const pathNote = $("path-note");
  const hint = document.querySelector(".instructions span:last-child");
  const initialHint = hint.textContent;
  let path,
    sequence = [];
  function choosePath(next) {
    if (next === path) return;
    path = next;
    sequence = path ? path.dataset.studies.split(" ") : [];
    for (const button of paths)
      button.setAttribute("aria-pressed", String(button === path));
    pathNote.hidden = !path;
    pathNote.textContent = path ? path.dataset.note : "";
    hint.textContent = path ? "Shown in reading order." : initialHint;
    const ordered = path
      ? sequence.map((id) => $("study-" + id))
      : rows.map((entry) => entry.row);
    for (const { row } of rows) row.open = !!path && ordered.includes(row);
    $("studies").append(...ordered);
  }
  function update(resetAnchor = false) {
    const words = query.value.toLowerCase().trim().split(/\s+/).filter(Boolean);
    let count = 0;
    for (const item of rows) {
      const id = item.row.id.slice(6);
      const matched = words.every(
        (word) =>
          (word !== "rl" && item.text.includes(word)) ||
          (Object.hasOwn(terms, word) && terms[word].split(" ").includes(id)),
      );
      item.row.hidden = !(
        matched &&
        (!path || sequence.includes(id)) &&
        (!topic.value || item.topic === topic.value)
      );
      count += Number(!item.row.hidden);
    }
    clear.hidden = !words.length && !topic.value && !path;
    $("count").textContent =
      count === 0
        ? "No matching studies"
        : count + " " + (count === 1 ? "study" : "studies");
    for (const [key, value] of [
      ["topic", topic.value],
      ["q", query.value.trim()],
      ["path", path ? path.dataset.path : ""],
    ]) {
      if (value) url.searchParams.set(key, value);
      else url.searchParams.delete(key);
    }
    url.hash =
      resetAnchor && location.hash.startsWith("#study-")
        ? "#studies"
        : location.hash;
    if (location.protocol !== "file:") history.replaceState(null, "", url);
  }
  topic.value = url.searchParams.get("topic") || "";
  if (topic.selectedIndex < 0) topic.selectedIndex = 0;
  query.value = url.searchParams.get("q") || "";
  if (!query.value && !topic.value)
    choosePath(
      paths.find((b) => b.dataset.path === url.searchParams.get("path")),
    );
  query.oninput = topic.onchange = () => {
    choosePath(undefined);
    update(true);
  };
  $("paths").hidden = false;
  for (const button of paths)
    button.onclick = () => {
      query.value = topic.value = "";
      choosePath(button === path ? undefined : button);
      update(true);
    };
  clear.onclick = () => {
    topic.value = "";
    query.value = "";
    choosePath(undefined);
    update(true);
    query.focus();
  };
  update();
  function reveal() {
    const item = rows.find((item) => "#" + item.row.id === location.hash);
    if (!item) return;
    if (item.row.hidden) {
      topic.value = "";
      query.value = "";
      choosePath(undefined);
      update();
    }
    item.row.open = true;
    item.row.scrollIntoView();
  }
  window.addEventListener("hashchange", reveal);
  reveal();

  const cases = {
    motion: {
      title: $("title").textContent,
      question: $("group-question").textContent,
      panes: ["Moving in step", "Staying close"],
      file: "free-3001.json",
      study: 6,
      label: "Same heading",
      metric: 0,
      frame: 144,
      fps: 15,
      note: $("note").textContent,
      extra: ([, gap], _, bodies) =>
        "Neighbor gap " + (gap / (2 * bodies[0][3])).toFixed(1) + " widths",
      moment(tick) {
        if (tick < 8)
          return [
            "Two matching starts",
            "Each side has 14 swimmers. Watch how far each one travels before turning.",
          ];
        if (tick < 32)
          return [
            "The groups split",
            "The orange swimmers start circling one another. Look at the long trails on the left.",
          ];
        return [
          "Following a direction or a neighbor?",
          "A score of 1 means everyone faces the same way. Compare it with the average distance to the closest neighbor, in body widths.",
        ];
      },
    },
    contact: {
      title: "Does an injury change the next move?",
      question:
        "Both copies meet a gold diamond. It feeds the swimmer on the left and hurts the one on the right. What happens when it comes back?",
      panes: ["After a meal", "After an injury"],
      file: "encounter-contact-503.json",
      study: 9,
      label: "Balance",
      metric: 0,
      frame: 14,
      fps: 3,
      note: "Round creatures are resting. Dots trace the diamond’s path. A meal adds one point to the balance, injury costs one and movement costs a little.",
      extra: ([balance], tick) =>
        tick < 6
          ? "No contact yet"
          : balance > 1.1
            ? "A second meal"
            : balance > 0
              ? "One meal"
              : "One injury",
      moment(tick) {
        if (tick < 6)
          return [
            "One object, two possible effects",
            "Both copies stay still through the first contact. It’s their only clue to what this material does.",
          ];
        if (tick < 14)
          return [
            "Fed or hurt",
            "Both have to wait here until step 14. Then they can move wherever they choose.",
          ];
        if (tick < 18)
          return [
            "The diamond is back",
            "Look for the gap between each swimmer and the returning object. One closes in while the other pulls away.",
          ];
        return [
          "One ate, one escaped",
          "The gold diamond disappeared on the left when the swimmer caught it. On the right the swimmer avoided a second injury.",
        ];
      },
    },
    memory: {
      title: "How much can a baby remember?",
      question:
        "Each baby inherits room for a certain number of memories. Those slots start empty. Watch the average capacity change as new generations arrive.",
      panes: ["Predictable meals", "Unpredictable meals"],
      file: "community-503.json",
      study: 11,
      label: "Slots each",
      metric: 1,
      frame: 300,
      fps: 18,
      note: "Gold diamonds can help or hurt. Only on the left can a swimmer predict the effect from the marking it sees. One small population can change by chance.",
      extra: ([alive, , used]) =>
        alive + " alive · " + used.toFixed(1) + " slots used",
      moment(tick) {
        if (tick < 25)
          return [
            "Nine adults in each world",
            "Both groups start with room for four memories on average. Look for gold rings when babies appear.",
          ];
        if (tick < 250)
          return [
            "Watch for gold rings",
            "Each ring marks a newborn for nine steps. A child can have more or fewer memory slots than its parent.",
          ];
        return [
          "A change of generations",
          "All nine founders have reached their age limit or died earlier. Compare how much their descendants can remember with the starting average of four slots.",
        ];
      },
    },
  };
  const buttons = document.querySelectorAll("[data-trial]"),
    panes = document.querySelectorAll(".pane");
  const frame = $("frame"),
    run = $("run"),
    notice = $("notice");
  let current,
    trial,
    index = 0,
    playing = false,
    startTime = 0,
    first = 0,
    animation = 0,
    request = 0;
  function draw(progress = 0) {
    if (!current) return;
    const tick = current.panels[0].frames[index][0];
    for (const [side, pane] of panes.entries()) {
      const canvas = pane.querySelector("canvas"),
        panel = current.panels[side];
      const { ctx, w, h } = Scene.context(canvas);
      const contact = trial === cases.contact;
      if (w && h) {
        if (contact) {
          ctx.translate(w / 2, h / 2);
          ctx.scale(1.52, 1.52);
          ctx.translate(-w / 2, -h / 2);
        }
        Scene.draw(ctx, Recording.viewport(w, h, current.extent), {
          data: current,
          panel,
          frame: index,
          illustrated: true,
          births: trial === cases.memory,
          visitorColor: "#ffce70",
          singleVisitor: contact,
          progress,
          color: side === 0 ? "#78e3c7" : "#ffb37b",
        });
      }
      const value = panel.frames[index][1][trial.metric].toFixed(2);
      pane.querySelector(".extra").textContent = trial.extra(
        panel.frames[index][1],
        tick,
        panel.frames[index][2],
      );
      pane.querySelector("strong").textContent = value;
      canvas.setAttribute(
        "aria-label",
        panel.title + ", tick " + tick + ". " + trial.label + " " + value,
      );
    }
    const [heading, body] = trial.moment(tick);
    if ($("moment-title").textContent !== heading) {
      $("moment-title").textContent = heading;
      $("moment-detail").textContent = body;
    }
    frame.value = index;
    frame.setAttribute("aria-valuetext", "Tick " + tick);
    $("tick").textContent = "Tick " + tick;
    $("inspect").href = "inspect.html?record=" + trial.file + "&tick=" + tick;
  }
  function play(value) {
    playing = value;
    run.setAttribute(
      "aria-label",
      value ? "Pause recording" : "Play recording",
    );
    run
      .querySelector("path")
      .setAttribute(
        "d",
        value ? "M3 1h4v14H3zm6 0h4v14H9z" : "M3 1l11 7-11 7z",
      );
    cancelAnimationFrame(animation);
    if (!value) {
      draw();
      return;
    }
    if (index === Number(frame.max)) index = 0;
    startTime = performance.now();
    first = index;
    draw();
    const step = (now) => {
      const time = first + (Math.max(0, now - startTime) * trial.fps) / 1000;
      const target = Math.min(Number(frame.max), Math.floor(time));
      if (index !== target || trial !== cases.memory) {
        index = target;
        draw(
          trial === cases.memory || target === Number(frame.max)
            ? 0
            : time - target,
        );
      }
      if (index < Number(frame.max)) animation = requestAnimationFrame(step);
      else play(false);
    };
    animation = requestAnimationFrame(step);
  }
  run.onclick = () => play(!playing);
  $("replay-pair").onclick = () => {
    index = 0;
    play(true);
    if ($("comparison").getBoundingClientRect().bottom > innerHeight)
      $("comparison").scrollIntoView({ block: "center" });
  };
  frame.oninput = () => {
    index = Number(frame.value);
    play(false);
  };
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) play(false);
  });
  window.addEventListener("pagehide", () => play(false));
  new ResizeObserver(() => draw()).observe($("comparison"));
  async function load(key) {
    play(false);
    const token = ++request,
      entry = cases[key];
    run.disabled = frame.disabled = $("replay-pair").disabled = true;
    notice.textContent = "Loading recording…";
    notice.hidden = false;
    try {
      const response = await fetch("records/" + entry.file);
      if (!response.ok) throw Error("Unavailable");
      const data = await response.json();
      Recording.validate(data);
      if (token !== request) return;
      for (const [side, panel] of data.panels.entries()) {
        panel.byId = panel.frames.map(
          (row) => new Map(row[2].map((b) => [b[0], b])),
        );
        const pane = panes[side];
        pane.querySelector("h3").textContent = entry.panes[side];
        pane
          .querySelector(".measurement")
          .replaceChildren(entry.label, document.createElement("strong"));
      }
      for (const button of buttons)
        button.setAttribute(
          "aria-pressed",
          String(button.dataset.trial === key),
        );
      trial = entry;
      current = data;
      index = entry.frame;
      frame.max = data.panels[0].frames.length - 1;
      $("source").textContent =
        "Study " + String(entry.study).padStart(2, "0") + " ↗";
      $("source").href = $("study-" + entry.study).querySelector("a").href;
      $("note").textContent = entry.note;
      $("title").textContent = entry.title;
      $("group-question").textContent = entry.question;
      notice.hidden = true;
      draw();
    } catch {
      if (token !== request) return;
      notice.textContent =
        location.protocol === "file:"
          ? "Serve this directory over HTTP for playback. All study summaries are available below."
          : "The recording could not load. Select a recording to retry or read the study below.";
      notice.hidden = false;
    }
    run.disabled = frame.disabled = $("replay-pair").disabled = !current;
  }
  for (const button of buttons)
    button.onclick = () => load(button.dataset.trial);
  load("motion");
})();
