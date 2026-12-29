// Travel in a straight line in both the physics and illustration. Rotate the
// observer's bearings together with the path to put the float on the right.
"use strict";
(() => {
  const { mount, ramp, mix, trail, halo, dot } = Encounter;
  const {
    percent,
    bands,
    observer,
    float,
    text,
    box,
    glints,
    flash,
    rays,
    tag,
  } = MotionView;
  let model, take;
  const story = mount({
    choices: [
      ["approach", "Straight at Dot"],
      ["retreat", "Move away"],
      ["miss", "Just miss"],
      ["edge", "Fool the eye"],
    ],
    steps: [
      [0, "Four glimpses"],
      [2.85, "Freeze here"],
      [5.35, "Next five steps"],
      [8.55, "Outcome"],
    ],
    question: "Change the path",
    explain:
      "<strong>Why four pictures?</strong> A single picture gives the same view whether the float is coming or going. Dot’s eye measures light in 64 directions. Those little bars show a piece of the actual view. Two trained networks estimate the chance of a touch. The ring and stripes are for us. Try <strong>Fool the eye</strong> to see a real mistake.",
    more: "Try other angles and speeds",
    select(mode, user) {
      const path = mode === "edge" ? "approach" : mode;
      const settings = {
        path,
        angle: mode === "edge" ? 0 : 42,
        speed: 0.11,
        radius: 0.11,
        delay: 3.5,
        surround: "clear",
      };
      const cfg = model.camera;
      const objects = Eye.scene(cfg, settings),
        frames = Eye.camera(cfg, objects),
        images = frames.map(bands);
      take = {
        cfg,
        frames,
        object: objects[0],
        angle: (settings.angle * Math.PI) / 180,
        touch: Eye.touch(cfg, objects),
        single: 1 - Eye.forecast(model, images, "snapshot")[0],
        multiple: 1 - Eye.forecast(model, images, "history")[0],
      };
      if (user) {
        document.getElementById("parameters").reset();
        document.getElementById("angle").value = settings.angle;
        document.querySelector('[data-path="' + path + '"]').click();
      }
    },
    render({ c, w, h, t, mode, stage }) {
      const { touch, object, angle, frames, cfg, single, multiple } = take;
      const center = Math.round((angle * cfg.rays) / Eye.tau);
      const past = ramp(t, 0.4, 2.85),
        future = ramp(t, 5.35, 8.55);
      const sample = stage ? 3 : Math.floor(3 * past + 0.00001);
      const tick = stage ? Math.min(touch.time, 5 * future) : mix(-3, 0, past);
      const hit = !!touch.port && tick >= touch.time;
      const y = (h - 89) * 0.51 + 6,
        x = w * 0.245,
        s = w * 0.545;
      function at(time) {
        const [u, v] = Eye.at(object, time);
        return [
          x + s * (u * Math.cos(angle) + v * Math.sin(angle)),
          y + s * (u * Math.sin(angle) - v * Math.cos(angle)),
        ];
      }
      const r = cfg.radius * s,
        r2 = object.r * s;
      const [u, v] = at(tick);
      const small = w < 600;
      const fs = small ? 20 : 18;
      // A ripple follows the real path. The eye stops recording at the forecast.
      if (tick > -3) {
        trail(c, [at(-3), at(tick)], "#fffcce81", 2.9, [4, 8]);
        for (const n of [-3, -2, -1, 0])
          if (n < tick - 0.85)
            dot(c, ...at(n), 4.3, "#ffdc77b3", "#fffed680", 1);
      }
      if (stage < 2) {
        // Distances on rays are correct at the sample instant. A small glow
        // marks the shutter closing. Between readings there is only the path.
        const q = tick + 3 - sample;
        const a = stage === 1 ? 1 : 1 - ramp(q, 0.02, 0.36);
        c.save();
        c.globalAlpha = a;
        const view = stage
          ? frames[sample]
          : Eye.camera({ ...cfg, frames: 1 }, [
              { ...object, p: Eye.at(object, tick) },
            ])[0];
        rays(c, x, y, view, angle, s);
        c.restore();
      }
      observer(c, x, y, r, t, hit);
      float(c, u, v, r2, t);
      if (hit) flash(c, x + r, y, r * 0.55);
      const sz = small ? 21 : 18;
      if (stage === 0) {
        tag(c, x, y - r - 32, "Dot", "#c7fbdf", "#114335", sz);
        tag(c, u, v - r2 - 30, "Float", "#ffe7a4", "#4a2c0b", sz);
      } else {
        // Persistent forecasts are from the same instant as the two lab bars.
        const line = [
          ["1 picture", single],
          ["4 pictures", multiple],
        ];
        for (let n = 0; n < 2; n++) {
          const [label, val] = line[n],
            lx = w * (0.255 + 0.49 * n);
          box(c, lx - w * 0.226, 13, w * 0.452, 42, 17, "#062f2ee6", "#33766b");
          text(
            c,
            lx,
            34,
            label + "   " + percent(val),
            n ? "#ffe9a2" : "#ecf7e6",
            fs + 1,
          );
        }
        if (hit || stage === 3) {
          tag(
            c,
            x,
            y - r - 33,
            hit ? "Bump!" : mode === "miss" ? "Just missed" : "Safe",
            "#fff6dd",
            "#193630",
            sz,
          );
        } else if (stage === 1) {
          text(
            c,
            w / 2,
            y + r2 + 38,
            "Chance of a touch in the next 5 steps",
            "#f6ffdd",
            fs,
          );
        }
      }
      const bottom = h - 89;
      box(c, 12, bottom, w - 24, 78, 17, "#052e2eee");
      for (let j = 0; j < 4; j++) {
        const seen = j <= sample;
        const lx = 24 + (w - 48) * (0.125 + j * 0.25),
          yy = bottom + 51;
        const frame = seen ? frames[j] : null;
        if (j === sample)
          box(
            c,
            lx - w * 0.108,
            bottom + 5,
            w * 0.216,
            68,
            14,
            "#f9f9e51c",
            "#ffee97aa",
          );
        text(
          c,
          lx,
          bottom + 22,
          j === 3 ? "Now" : "View " + (j + 1),
          seen ? "#fff6d5" : "#89bab1",
          fs - 1,
        );
        glints(c, lx, yy, w * 0.192, 21, frame, center - 6, 13);
      }
      if (stage === 0)
        return [
          "Watch the orange bars.",
          mode === "edge"
            ? "The float is coming straight at Dot from a slightly different angle. Does the patch of light grow this time?"
            : mode === "retreat"
              ? "The float starts close and moves away. Fewer parts of Dot’s eye catch its light."
              : "Each bar is one direction in Dot’s eye. As the float moves, watch the patch of orange light change from one picture to the next.",
        ];
      if (stage === 1)
        return [
          "Will they touch?",
          "From one picture the forecast is " +
            percent(single) +
            ". With the last four it’s " +
            percent(multiple) +
            ". Dot stays still. Let’s see what happens.",
        ];
      if (stage === 2 && !hit)
        return [
          "The float keeps going.",
          "The eye has finished taking pictures. We follow the actual path for five more steps, stopping if the two touch.",
        ];
      if (mode === "edge")
        return [
          "The eye missed a hit.",
          "Just three bars lit up in every picture. The growing edges fell between the sensors. Even with four pictures the forecast was only " +
            percent(multiple) +
            ".",
        ];
      if (mode === "retreat")
        return [
          "The float moved away.",
          "The last picture is identical to the head-on one. This time the light was shrinking. Four pictures put the chance of touch at " +
            percent(multiple) +
            ".",
        ];
      if (mode === "miss")
        return [
          "It slipped past.",
          "The float got closer, but its image also slid sideways. Four pictures let the network tell that this was probably a miss.",
        ];
      return [
        "The float touched Dot.",
        "That patch grew from two bars to four. The forecast rose from " +
          percent(single) +
          " with one picture to " +
          percent(multiple) +
          " with four. Now try moving the float away.",
      ];
    },
  });
  visionModel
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
