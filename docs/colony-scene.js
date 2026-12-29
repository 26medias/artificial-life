// Follow a real founder's child in two forks of the original live colony.
// The close-up isolates the newborn and two visitors. All other lives,
// including the parent, continue to affect movement, food and contact.
"use strict";
(() => {
  const { tag, halo, dot, trail, swimmer, bite, ramp, mix, ease, point } =
    Encounter;
  const clips = new Map();
  function film(copy, flip) {
    const frames = [];
    const pose = (a) => [a.x, a.y, a.heading];
    const { result } = ColonyFamily.follow(
      family,
      models,
      { copy, flip },
      (s, child) => {
        // The displayed moment ends at age 34. We still measure 100 steps.
        if (child.age > 34) return;
        const visitor = (id) => s.visitors.find((v) => v.id === id);
        frames.push({
          child: pose(child),
          coral: pose(visitor(22)),
          blue: pose(visitor(23)),
          bites: child.bites,
          food: child.food,
        });
      },
    );
    return { frames, result };
  }
  let pair;
  function renderLife(scene, x0, clip, copy, flip, age) {
    const { c, t, w, h } = scene;
    const width = w / 2;
    c.save();
    c.translate(x0, 0);
    c.beginPath();
    c.rect(0, 0, width, h);
    c.clip();
    const { frames, result } = clip;
    const tick = Math.min(age, result.firstBite ?? 34);
    const idx = Math.floor(tick),
      current = frames[idx],
      next = frames[Math.min(idx + 1, frames.length - 1)];
    const zoom = ease(ramp(age, 9, 33));
    const scale = Math.min(
      width / (1.78 - 0.85 * zoom),
      (h - 114) / (1.83 - 1.11 * zoom),
    );
    const center = mix(1.13, 0.874, zoom),
      centerY = mix(0.94, 0.375, zoom);
    const xy = ([x, y]) => [
      width / 2 + (x - center) * scale,
      h / 2 + (y - centerY) * scale,
    ];
    const pose = (key) => {
      const from = current[key],
        to = next[key],
        turn = to[2] - from[2];
      return [
        ...xy(point(from, to, tick - idx)),
        from[2] + (tick - idx) * Math.atan2(Math.sin(turn), Math.cos(turn)),
      ];
    };
    const [x, y, angle] = pose("child");
    const body = Math.max(14, scale * 0.058);
    const danger = flip ? "blue" : "coral";
    const hurt = current.bites > 0;
    for (const [id, key] of ["coral", "blue", "child"].entries()) {
      const path = frames
        .slice(Math.max(0, idx - 14), idx + 1)
        .map((row) => xy(row[key]));
      path.push(pose(key).slice(0, 2));
      trail(
        c,
        path,
        ["#ff968b95", "#9bcfff91", "#ffedb5e3"][id],
        key === "child" ? 2.8 : 1.95,
        [3, 6],
      );
    }
    for (const key of ["blue", "coral"]) {
      const [vx, vy, a] = pose(key);
      const canHurt = key === danger;
      if (canHurt) {
        halo(c, vx, vy, body * 2.7, "255,147,78", 0.47);
        dot(c, vx, vy, body * 1.48, null, "#ffb287bc", 1.7);
      }
      VisitorView.visitor(
        c,
        vx,
        vy,
        a,
        body * 1.14,
        key === "coral",
        t,
        hurt && canHurt,
      );
      if (age < 8 && canHurt)
        tag(
          c,
          vx,
          vy - body - 31,
          flip ? "Blue" : "Coral",
          flip ? "#d3eaff" : "#ffdad1",
          "#262c33",
          16,
        );
    }
    halo(c, x, y, body * 2.5, hurt ? "255,91,32" : "255,249,170", 0.65);
    swimmer(c, 1, x, y, angle, body, t, {
      hurt,
      effort: 0.62,
      eating: current.food > 0,
    });
    if (hurt) bite(c, x, y, t, body + 10);
    if (age < 8)
      tag(c, x, y + body + 33, "Pebble", "#fff0c9", "#3b311d", 16, false);
    tag(
      c,
      width / 2,
      31,
      copy ? "Coral warning" : "No warning",
      "#fbf8e9",
      "#192e28",
      w < 600 ? 18 : 19,
      false,
    );
    if (age >= 34)
      tag(
        c,
        width / 2,
        h - 36,
        hurt ? "Bitten by " + danger : "No bites",
        hurt ? "#ffd5c4" : "#d8ffc4",
        hurt ? "#84251c" : "#245233",
        19,
        false,
      );
    else
      tag(
        c,
        width / 2,
        h - 30,
        flip ? "Blue can bite" : "Coral can bite",
        "#042c2ee6",
        "#fbf9e5",
        16,
        false,
      );
    c.restore();
  }
  const lesson = Encounter.mount({
    question: "Which visitor can bite now?",
    choices: [
      ["coral", "Keep coral dangerous"],
      ["blue", "Switch danger to blue"],
    ],
    initial: switchAtBirth ? "blue" : "coral",
    steps: [
      [0, "A new life"],
      [3.4, "The chase"],
      [7.2, "Closing in"],
      [9.6, "First 100 steps"],
    ],
    select(mode) {
      const flip = mode === "blue";
      if (!clips.has(mode))
        clips.set(mode, [film(false, flip), film(true, flip)]);
      pair = clips.get(mode);
      // The published replication uses a different set of families.
      const counts = flip ? [109, 160] : [298, 110];
      document.querySelectorAll(".birth-evidence .rate").forEach((el, i) => {
        const pct = (counts[i] * 100) / 1949;
        el.querySelector("strong").textContent = pct.toFixed(2) + "%";
        el.style.setProperty("--rate", (pct / 20) * 100 + "%");
      });
      for (const target of ["copy", "empty"]) {
        $("birth-" + target).href =
          "colony.html?start=" + target + "&danger=" + mode + "#measurements";
      }
      text(
        "birth-branch",
        "Replay from birth · " + (flip ? "blue" : "coral") + " can bite",
      );
    },
    render(scene) {
      const { c, w, h, t, stage, mode } = scene,
        flip = mode === "blue";
      const age = 34 * ramp(t, 0.6, 9.3);
      renderLife(scene, 0, pair[0], false, flip, age);
      renderLife(scene, w / 2, pair[1], true, flip, age);
      trail(
        c,
        [
          [w / 2, 0],
          [w / 2, h],
        ],
        "#fcf9eeaa",
        2,
        [],
      );
      if (stage === 0)
        return [
          "Same baby, two lives.",
          flip
            ? "We’ve switched danger to blue in both colonies. Pebble on the right still has its parent’s warning about coral."
            : "The two newborns start with the same body and movement network. We add one thing on the right, a memory that coral can bite.",
        ];
      if (stage === 1)
        return [
          "Their paths split.",
          "Look at the cream trails. A single extra memory changes which visitor gets attention and how Pebble steers. The other swimmers react too.",
        ];
      if (stage === 2)
        return [
          "Between two visitors.",
          flip
            ? "Blue can bite now. Watch what happens on the right, where Pebble still has the old warning about coral."
            : "Watch coral on the left. Will the extra warning on the right keep that copy of Pebble safe?",
        ];
      const [blank, copy] = pair.map((c) => c.result);
      if (blank.bites && !copy.bites)
        return [
          "The warning helped.",
          "Without the warning, coral bit Pebble on step " +
            blank.firstBite +
            ". With it, Pebble went 100 steps unhurt. Try switching danger to blue.",
        ];
      if (copy.bites && !blank.bites)
        return [
          "The warning backfired.",
          "The copy with the old warning was bitten by blue on step " +
            copy.firstBite +
            ". The one born without it went 100 steps unhurt.",
        ];
      return [
        "Two different paths.",
        "In 100 steps Pebble took " +
          blank.bites +
          " bites without the warning and " +
          copy.bites +
          " with it.",
      ];
    },
    explain:
      '<strong>How typical is Pebble?</strong> Just 12 of 1,949 other newborns showed this exact reversal. We chose Pebble to make it visible. The camera shows the first 34 steps. We count bites over 100. Normally only the movement network and physical traits pass to the child. We copied the warning ourselves. <a href="https://github.com/26medias/artificial-life/blob/main/research/warnings.md">Read the study ↗</a>',
    more: "Follow the family",
  });
  document.querySelector(".ec-notes").insertAdjacentHTML(
    "beforeend",
    `
    <div class="birth-evidence" aria-live="polite">
      <h3>How many got bitten?</h3>
      <p>First 100 steps in 1,949 other families</p>
      <div class="rate"><span>No warning</span><b aria-hidden="true"></b><strong></strong></div>
      <div class="rate"><span>Coral warning</span><b aria-hidden="true"></b><strong></strong></div>
    </div>`,
  );
  lesson.start();
})();
