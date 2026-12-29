// Two consecutive approaches straddle the boundary of pairs five and six.
// The chart below is an independent population experiment. These are fresh,
// deterministic examples of how its rules work, with fixed geometry.
"use strict";
(() => {
  const visitors = [1, -1, -1, 1, 1, -1, 1, -1, 1, -1, -1, 1];
  const repeat = 6.6,
    end = repeat + 7;
  const treatments = {
    update: "slot",
    freeze: "frozen",
    doubt: "slot",
    network: "gru",
  };
  let before, first, second;
  const estimate = (visit) => Math.round(100 * visit.risk[0]) + "%";
  const lesson = Encounter.mount({
    question: "What happens after the switch?",
    choices: [
      ["update", "Remember the last bite"],
      ["freeze", "Lock the old memory"],
      ["doubt", "Let the first blue touch be safe"],
      ["network", "Use a trained memory network"],
    ],
    steps: [
      [0, "After the switch"],
      [4.2, "First contact"],
      [repeat, "Blue comes back"],
      [repeat + 3.6, "The chase"],
      [end, "The result"],
    ],
    explain:
      "<strong>Two visits from one life.</strong> Clover has met both colors before. Here we show visits 10 and 11 with the same starting positions. Each chase stops on screen at the first touch or after 32 steps. Only a touch can update memory between visits. The chart below uses many different starting positions and 15 trained brains.",
    more: "Compare all 15 brains",
    select(mode, user) {
      const schedule = visitors.map((hue, i) => ({
        hue,
        danger: i < 8 ? 1 : i === 9 && mode === "doubt" ? 0 : -1,
      }));
      const life = runReversal(
        policies.cost4.seed2,
        contactWeights,
        schedule,
        treatments[mode],
      );
      [before, first, second] = life.slice(8, 11);
      if (user) {
        $("metric").value = "bites";
        $("pair").value = 6;
        $("regime").value = "flip";
        $("model").value = "mean";
        const key = treatments[mode];
        if (hidden.has(key))
          $("keys").children[Object.keys(variants).indexOf(key)].click();
        update();
      }
    },
    render(scene) {
      const { t, stage, mode } = scene;
      const network = mode === "network",
        later = stage >= 2;
      const visit = later ? second : first,
        history = later ? first : before;
      const progress = Encounter.ramp(
        t - (later ? repeat : 0),
        0.6,
        0.6 + VisitorView.holdAt(visit.frames) / 5,
      );
      const status = network
        ? "Blue score " + estimate(history)
        : history.last === 1
          ? "Remembers coral"
          : "Remembers blue";
      VisitorView.draw(
        scene,
        visit.frames,
        progress,
        later ? "Visit 11" : "Visit 10",
        status,
        progress === 1 ? "Escaped!" : "",
      );
      if (stage === 0) {
        return [
          "Blue has always been safe.",
          network
            ? "The trained memory network gives blue a danger score of just " +
              estimate(before) +
              ". Watch what happens after a single bite."
            : "The last bite was coral. Blue is approaching the food, and Clover has no reason to leave yet.",
        ];
      }
      if (stage === 1) {
        if (!first.hit)
          return [
            "A lucky touch.",
            "Even dangerous visitors don’t bite every time. There’s no new bite to remember. What will Clover do when blue comes back?",
          ];
        if (mode === "freeze")
          return [
            "A bite with no new memory.",
            "Clover felt the injury, but we locked the old memory. It will still point to coral at the start of the next visit.",
          ];
        return [
          "Blue bit Clover.",
          network
            ? "The score will jump from " +
              estimate(before) +
              " to " +
              estimate(first) +
              " before the next visit. The network saw just the color of the visitor and whether the touch hurt."
            : "This time the bite came from blue. At the end of this visit, blue replaces coral in Clover’s memory.",
        ];
      }
      if (stage === 2) {
        if (first.hit && mode !== "freeze")
          return [
            "The same blue visitor.",
            network
              ? "Blue now scores " +
                estimate(first) +
                ". We feed that signal to the same brain that moves Clover. Watch the turn near the fruit."
              : "Clover is back at full strength. The fruit and visitor start in the same places. Only the memory has changed.",
          ];
        return [
          "Still watching for coral.",
          "Blue is approaching again. Clover starts with the same warning about coral as before. Will that warning help?",
        ];
      }
      if (stage === 3)
        return visit.hit
          ? [
              "Blue caught up.",
              "Clover stayed by the fruit. Even though blue was close enough to bite on the last visit, the warning still pointed to coral.",
            ]
          : [
              "No touch this time.",
              "Clover left the fruit and the visitor followed. By keeping a gap, Clover also misses a chance to learn from a touch.",
            ];
      if (visit.hit)
        return mode === "freeze"
          ? [
              "Two bites in a row.",
              "Clover met the new danger twice. Blocking new memories left it vulnerable to blue. Try letting it remember the last bite.",
            ]
          : [
              "The first bite comes later.",
              "Blue was dangerous on both visits. The first touch didn’t hurt, so Clover had no new bite to remember until now.",
            ];
      return network
        ? [
            "A score changed the chase.",
            "One touch raised the blue danger score from " +
              estimate(before) +
              " to " +
              estimate(first) +
              ". It worked here. Across many lives this network still let more bites through than the simple rule.",
          ]
        : [
            "Clover learned the switch.",
            "The new memory kept Clover out of reach. Try locking the old memory, then see what happens if the first touch doesn’t hurt.",
          ];
    },
  });
  lesson.start();
})();
