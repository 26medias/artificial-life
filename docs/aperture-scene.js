// Two physical scenes produce the same centered light readings. Draw both
// on a common scale, with the path rotated to the right in each row.
"use strict";
(() => {
  const { mount, ramp, mix, ease, trail, dot, halo } = Encounter;
  const { percent, bands, observer, float, text, box, glints, flash, rays } =
    MotionView;
  let model, take;
  const angle = (74 * Math.PI) / 180;
  const story = mount({
    choices: [
      ["auto", "Let Dot choose"],
      ["center", "Keep the eye still"],
      ["other", "Move another way"],
      ["ordinary", "Fewer close calls"],
    ],
    question: "Try a different view",
    steps: [
      [0, "Same first view"],
      [2.5, "One more look"],
      [3.6, "Prediction"],
      [6.45, "Let go"],
      [9.3, "Five steps later"],
    ],
    explain:
      "<strong>Try it yourself.</strong> Hold a finger in front of a distant tree. Move your head sideways. Your finger shifts more than the tree. Here a network learned where to move the eye from scenes that included close calls. The white dot shows where it measures light. The bars show a slice of the 64 directions it can see.",
    more: "Take control of the eye",
    select(key, user) {
      const mode = key === "ordinary" ? "ordinary" : "enriched";
      const manual = key === "center" ? 0 : key === "other" ? 3 : null;
      const scenes = ["small", "large"].map((path) =>
        Eye.scene(model.camera, { path, angle: 74 }),
      );
      const history = Eye.camera(model.camera, scenes[0]);
      const images = history.map(bands);
      const plan = Viewpoint.plan(model, images, mode);
      const action = manual ?? Viewpoint.decide(plan.values, 0.03);
      const sides = scenes.map((objects) => {
        const extra = Viewpoint.read(model, objects, action);
        return {
          object: objects[0],
          extra,
          probability: Viewpoint.predict(
            model,
            images,
            bands(extra),
            action,
            mode,
          ),
          touch: Eye.touch(model.camera, objects),
        };
      });
      take = { history, action, sides, before: plan.probability };
      if (user) {
        document.getElementById("reset").click();
        if (mode === "ordinary")
          document.querySelector('[data-mode="ordinary"]').click();
        if (manual !== null)
          document.querySelector('[data-action="' + manual + '"]').click();
      }
    },
    render({ c, w, h, t, mode, stage }) {
      const { history, action, sides, before } = take;
      const dir = angle - ((action - 1) * Math.PI) / 4;
      const past = mix(-3, 0, ramp(t, 0.25, 2.5));
      const tick = stage < 3 ? past : 5 * ramp(t, 6.45, 9.3);
      const viewIndex = Math.floor(past + 3);
      const s = w * 0.32,
        x = w * 0.128,
        r = s * model.camera.radius,
        dt = action ? ease(ramp(t, 2.65, 3.47)) * model.eye.radius * s : 0;
      const offset = [dt * Math.cos(dir), dt * Math.sin(dir)];
      const size = w < 620 ? 20 : 18,
        shifted = stage >= 2;
      trail(
        c,
        [
          [15, h / 2],
          [w - 15, h / 2],
        ],
        "#bcf2d975",
        1.5,
        [],
      );
      sides.forEach(({ object, extra, probability, touch }, i) => {
        const y = h * (0.266 + 0.5 * i);
        const time = Math.min(tick, touch.time);
        const hit = tick >= touch.time;
        const u = x + s * Math.hypot(...Eye.at(object, time));
        const frame = shifted ? extra : history[viewIndex];
        text(
          c,
          22,
          (h * i) / 2 + 28,
          i ? "Large float, far away" : "Small float, nearby",
          "#fff7df",
          size,
          720,
          "left",
        );
        const start = x + s * Math.hypot(...Eye.at(object, -3));
        trail(
          c,
          [
            [u, y],
            [start, y],
          ],
          "#fffdc694",
          2.6,
          [4, 7],
        );
        if (stage < 3) {
          let seen = frame;
          // Matching colors do not imply matching distances. Trace the rays
          // back to each physical surface, also between the four samples.
          if (stage < 2) {
            const off = offset.map((x) => x / s);
            const origin = [
              off[0] * Math.cos(angle) + off[1] * Math.sin(angle),
              off[0] * Math.sin(angle) - off[1] * Math.cos(angle),
            ];
            seen = Eye.camera(
              { ...model.camera, frames: 1 },
              [{ ...object, p: Eye.at(object, time) }],
              origin,
            )[0];
          }
          const shutter = 1 - ramp(past + 3 - viewIndex, 0, 0.4);
          c.save();
          c.globalAlpha = stage ? 1 : shutter;
          rays(c, x, y, seen, angle, s, offset);
          c.restore();
        }
        observer(c, x, y, r, t, hit);
        float(c, u, y, s * object.r, t);
        if (hit) flash(c, x + r, y, r * 0.55);
        if (stage === 1 || stage === 2) {
          if (dt)
            trail(
              c,
              [
                [x, y],
                [x + offset[0], y + offset[1]],
              ],
              "#ebfcff",
              2,
              [],
            );
          halo(c, x + offset[0], y + offset[1], 19, "192,246,255", 0.81);
          dot(
            c,
            x + offset[0],
            y + offset[1],
            w < 600 ? 6 : 5,
            "#fff",
            "#164b53",
            1.8,
          );
        }
        const bx = w * 0.84,
          bw = w * 0.273,
          by = ((i + 0.5) * h) / 2;
        box(c, bx - bw / 2, by - 72, bw, 144, 16, "#072e2eeb", "#b7e9cd69");
        text(c, bx, by - 47, "Dot’s view", "#d7fbe1", size);
        glints(c, bx, by - 16, bw - 21, 23, frame, 8, 11);
        // Leave the last measured image and prediction on display.
        text(c, bx, by + 16, "Touch by 5?", "#eaf8e6", size - 1, 540);
        text(
          c,
          bx,
          by + 47,
          stage === 0 ? "…" : percent(shifted ? probability : before),
          "#ffea94",
          size + 7,
          750,
        );
        if (stage >= 3) {
          const label =
            stage === 4
              ? i
                ? "Still clear"
                : "Touch!"
              : "Step " + Math.floor(tick) + " of 5";
          text(
            c,
            22,
            ((i + 1) * h) / 2 - 23,
            label,
            "#fff1a2",
            size,
            740,
            "left",
          );
        }
      });
      if (stage === 0)
        return [
          "Same bars, different floats.",
          "The large float is twice as far away and twice as fast. Both take up exactly the same space in all four pictures Dot sees.",
        ];
      if (stage === 1)
        return action
          ? [
              "Watch the white dot.",
              "We pause time. Only the eye moves. A little change of viewpoint can make a nearby float seem to shift more.",
            ]
          : [
              "Dot holds still.",
              mode === "center"
                ? "You kept the eye at the center. Dot gets one more picture from exactly the same spot."
                : "This brain practiced with fewer close calls. It decides another view isn’t worth the effort.",
            ];
      if (stage === 2)
        return mode === "auto"
          ? [
              "The pictures differ!",
              "Compare the orange bars. The near float shifted farther. Dot’s forecast is " +
                percent(sides[0].probability) +
                " for the top float and " +
                percent(sides[1].probability) +
                " for the bottom one.",
            ]
          : [
              "The pictures still match.",
              mode === "other"
                ? "Here the eye moved, but the same bars lit up for both floats. The brain gives both a " +
                  percent(sides[0].probability) +
                  " chance of contact."
                : "The center view offers no new clue. Both forecasts stay at " +
                  percent(sides[0].probability) +
                  ". Which float will reach Dot first?",
            ];
      if (stage === 3)
        return [
          "Both floats keep moving.",
          "Time starts again. Dot’s body stays where it was. We’ll stop after five steps even if the second float is still approaching.",
        ];
      if (mode === "auto")
        return [
          "Only the small one hit.",
          "The small float touched at 4.75 steps. The large one needs 5.28. A single shift of the eye let this brain tell them apart. Try holding the eye still.",
        ];
      if (mode === "other")
        return [
          "A move that told Dot little.",
          "The small one reached Dot within five steps. The other didn’t. In this direction the two measurements were still identical.",
        ];
      return [
        mode === "center"
          ? "One view, two outcomes."
          : "This brain stayed put.",
        "Only the small float touched by step five. Dot gave both the same chance. Choose “Let Dot choose” to see how another view helps.",
      ];
    },
  });
  activeEyeModel
    .then((m) => {
      model = m;
      story.start();
    })
    .catch(() =>
      story.error(
        "Dot’s eye couldn’t load. Check the connection and try again.",
      ),
    );
})();
