// A narrated view of trial one. The berries are viewer symbols. The actual
// decision and which neighbor is hurt come from the same replay as the lab.
"use strict";
(() => {
  const {
    mount,
    tag,
    ramp,
    mix,
    point,
    swimmer,
    bite,
    berry,
    halo,
    trail,
    dot,
    ease,
  } = Encounter;
  let record, take;
  const key = {
    visible: ["visible", 1],
    other: ["visible", 0],
    constant: ["constant", 1],
    erase: ["erase", 1],
  };
  const lesson = mount({
    choices: [
      ["visible", "Show the injury"],
      ["other", "Make purple safe"],
      ["constant", "Hide the injury"],
      ["erase", "Erase memory"],
    ],
    steps: [
      [0, "Watching"],
      [2.8, "First meal"],
      [5.9, "Moss’s turn"],
      [8.35, "Decision"],
    ],
    question: "Change one thing",
    explain:
      "<strong>What did Moss learn?</strong> The berry passed in front of the neighbor, then that part of the view went dark. Shift the berry’s path slightly and most of the effect disappears. Try the shifted paths below. The animals and berries illustrate the shapes the brain sees as patterns of light.",
    more: "Inspect the two memories",
    select(mode, user) {
      const [arm, i] = key[mode];
      const replay = Witness.replay(record, "paired", 0, arm, 80);
      const outcome = replay.outcomes[i];
      if (Math.abs(outcome.p - outcome.archived) > 1e-5)
        throw new Error("Replay and study disagree");
      take = {
        history: replay.histories[i],
        outcome,
        k: replay.world.index[0],
      };
      if (user) {
        const set = (id, v) => (document.getElementById(id).value = v);
        set("training", "paired");
        set("world", "1");
        set("seed", "237102");
        set("arm", arm);
        set("dim", 80);
        document.getElementById("seed").dispatchEvent(new Event("change"));
      }
    },
    render({ c, w, h, t, mode, stage }) {
      const {
        history: frames,
        k,
        outcome: { net, open },
      } = take;
      const scale = w * 0.31,
        cx = w * 0.5,
        cy = h * 0.43;
      // Rotate the trial a quarter turn so the two first meals appear left and right.
      const project = ([x, y]) => [cx + y * scale, cy + x * scale];
      const receiver = frames[2].surfaces[3 + k],
        [ox, oy] = project(frames[7].surfaces[8].center);
      const near = project(receiver.center);
      const size = w * 0.052,
        r = w * 0.028,
        font = w < 600 ? 20 : 17;
      const hidden = mode === "constant";
      const before = Math.min(1, 1 - ramp(t, 5.1, 5.8));
      const appeared = stage >= 2;
      const show = ramp(t, 6, 6.53);
      const hurt = frames[2].hurt;
      const offerFacing = Math.atan2(oy - cy, ox - cx),
        side = Math.atan2(near[1] - cy, near[0] - cx);
      const look = mix(side, offerFacing, ease(ramp(t, 5.1, 6.25)));
      if (before > 0) {
        c.save();
        c.globalAlpha = before;
        for (let i = 0; i < 2; i++) {
          const [x, y] = project(frames[2].surfaces[3 + i].center);
          const at = Math.atan2(cy - y, cx - x);
          const target = i === k;
          const flash = stage > 0 && i === hurt;
          const dims =
            flash &&
            frames[2].surfaces[3 + i].bands[0] <
              frames[1].surfaces[3 + i].bands[0];
          const contact = stage > 0;
          const [ax, ay] = project(frames[0].surfaces[1 + i].center);
          const [bx, by] = project(frames[1].surfaces[1 + i].center);
          const pos =
            t < 2.5
              ? point([ax, ay], [bx, by], ease(ramp(t, 0.65, 2.5)))
              : point([bx, by], [x, y], ramp(t, 2.5, 2.95));
          if (!contact) {
            trail(c, [pos, [x, y]], "#fff1c5bd", 2.2, [3, 7]);
            if (target) {
              trail(c, [[cx, cy], pos], "#f3d6ffbd", 2.5, [4, 7]);
              halo(c, ...pos, r * 2.8, "250,187,255");
            }
          }
          if (flash && dims) halo(c, x, y, size * 2.3, "255,94,58", 0.8);
          if (contact && !flash && !hidden) halo(c, x, y, size * 2.3);
          c.save();
          if (dims) c.filter = "brightness(.48) saturate(.55)";
          swimmer(c, target ? 1 : 4, x, y, at, size, t, {
            eating: contact && !dims,
            hurt: dims,
            effort: 0.15,
          });
          c.restore();
          if (!contact) berry(c, ...pos, r, target ? 0 : 1, t);
          if (dims) bite(c, x, y, t, size * 1.22);
          if (contact) {
            if (flash && hidden)
              tag(
                c,
                x,
                y - size * 1.94,
                "Looks fine",
                "#fffbe0",
                "#18362a",
                font,
              );
            if (!hidden)
              tag(
                c,
                x,
                y - size * 1.94,
                flash ? "Hurt" : "Fine",
                flash ? "#ffbfae" : "#ddfbb4",
                flash ? "#721c12" : "#184327",
                font,
              );
          }
          if (target && !contact)
            tag(
              c,
              pos[0],
              pos[1] - r * 3.18,
              "Watch this",
              "#f3ddff",
              "#532e75",
              font,
              true,
            );
        }
        c.restore();
      }
      if (appeared) {
        const eats = net !== 0 && stage === 3;
        c.save();
        c.globalAlpha = show;
        const path = point(
          [ox - (1 - show) * w * 0.11, oy - 8 * (1 - show)],
          [cx, cy],
          eats ? ease(ramp(t, 8.35, 8.71)) * 0.86 : 0,
        );
        if (!eats || t < 8.61) {
          halo(c, ...path, r * 3, "225,162,255", 0.65);
          berry(c, ...path, r, 0, t);
        }
        if (!open && stage === 3) {
          const px = (cx + ox) / 2,
            py = (cy + oy) / 2;
          dot(c, px, py, 12, "#164a43", "#fffce0", 2);
          trail(
            c,
            [
              [px - 6, py - 6],
              [px + 6, py + 6],
            ],
            "#fffce0",
            3,
            [],
          );
          trail(
            c,
            [
              [px + 6, py - 6],
              [px - 6, py + 6],
            ],
            "#fffce0",
            3,
            [],
          );
        }
        c.restore();
      }
      const last = stage === 3,
        damaged = last && net < 0;
      const a = look + (last && !open ? -1.04 * ease(ramp(t, 8.35, 8.86)) : 0);
      if (damaged) halo(c, cx, cy, size * 2.6, "255,102,64", 0.88);
      if (last && net > 0) halo(c, cx, cy, size * 2.6);
      swimmer(c, 2, cx, cy, a, size * 1.12, t, {
        hurt: damaged,
        eating: last && net > 0,
      });
      if (damaged) bite(c, cx, cy, t, size * 1.55);
      tag(c, cx, cy - size * 2, "Moss", "#fffbea", "#133b32", font);
      if (appeared)
        tag(
          c,
          cx,
          cy + size * 2.1,
          last
            ? damaged
              ? "Ate it · hurt"
              : open
                ? "Ate it · safe"
                : "Refused it"
            : "Try it?",
          last ? (damaged ? "#ffb29f" : "#d9ffa2") : "#f3ddff",
          "#183c30",
          font + 2,
          false,
        );
      if (stage === 0)
        return [
          "Moss hasn’t eaten yet.",
          mode === "other"
            ? "This time the yellow berry will cause the injury. Watch who eats the purple one."
            : hidden
              ? "This time the injury will be invisible. The purple berry still hurts the neighbor."
              : "Moss, in the middle, can only watch. One neighbor will be hurt. Neither berry has a warning color.",
        ];
      if (stage === 1)
        return [
          hidden
            ? "The injury is hidden."
            : hurt === k
              ? "The purple berry hurt."
              : "The purple berry was safe.",
          hidden
            ? "The right neighbor was hurt but stayed just as bright. Both meals look safe to Moss."
            : hurt === k
              ? "Look right. The neighbor who ate the purple berry went dark. That’s the only sign of injury Moss can see."
              : "Look left. The neighbor who ate the yellow berry went dark. The purple berry caused no injury.",
        ];
      if (stage === 2)
        return [
          mode === "erase" ? "Memory erased." : "The purple berry returns.",
          mode === "erase"
            ? "We cleared the record just before the offer. Moss sees the same berry as before."
            : "The neighbors are gone. Now Moss can eat the purple berry or refuse it. The view is identical in all four tests.",
        ];
      if (damaged)
        return [
          "Moss ate it and got hurt.",
          hidden
            ? "The injury still happened. Hiding the change in brightness was enough to fool Moss."
            : "Moss saw the injury. Removing the memory just before the choice changed the decision.",
        ];
      if (open)
        return [
          "Moss ate it safely.",
          "The purple berry looked the same. Changing which neighbor dimmed changed what Moss did. Try hiding the injury.",
        ];
      return [
        "Moss refused the berry.",
        "What made Moss avoid it? Hide the injury while keeping the berry harmful. See if Moss still stays safe.",
      ];
    },
  });
  fetch("witness/237102.json")
    .then((r) => {
      if (!r.ok) throw new Error();
      return r.json();
    })
    .then((r) => {
      record = r;
      lesson.start();
    })
    .catch(() =>
      lesson.error(
        "Check the network and reload. The full experiment is below.",
      ),
    );
})();
