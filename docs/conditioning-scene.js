// A second approach differs only in the chosen intervention. We run both with
// the same movement policy and the first encounter's actual decoded color.
"use strict";
(() => {
  const brain = policies.cost4.seed2,
    first = createTrial(brain, {});
  const options = {
    remember: {},
    forget: { mode: "amnesia" },
    safe: { hue: -1 },
    fast: { speed: 0.078 },
  };
  const repeat = 5.9,
    end = repeat + 7;
  let frames;
  const lesson = Encounter.mount({
    question: "Try the second visit",
    choices: [
      ["remember", "Keep the memory"],
      ["forget", "Block recall"],
      ["safe", "Send a harmless blue visitor"],
      ["fast", "Speed up the coral visitor"],
    ],
    steps: [
      [0, "First visit"],
      [3.6, "The bite"],
      [repeat, "Second visit"],
      [repeat + 3.6, "At the fruit"],
      [end, "The result"],
    ],
    repeatFrom: repeat,
    explain:
      '<strong>What does Clover know?</strong> This early creature senses the food’s direction and the visitor’s color, range and approach speed. The visitor always pursues. A bite stores the color. Training taught Clover how to move. We reset the body for the second visit and keep the memory. <a href="reversal.html">What if danger changes color?</a>',
    more: "Check every step",
    select(mode, user) {
      frames = createTrial(brain, {
        key: first.at(-1).memory,
        ...options[mode],
      });
      if (user) inspectVisit(options[mode]);
    },
    render(scene) {
      const { t, stage, mode } = scene,
        rewatch = stage >= 2,
        path = rewatch ? frames : first;
      const progress = Encounter.ramp(
        t - (rewatch ? repeat : 0),
        0.6,
        0.6 + VisitorView.holdAt(path) / 5,
      );
      const memory = rewatch
        ? mode === "forget"
          ? "Recall blocked"
          : "Remembers coral"
        : stage === 0
          ? "No memory yet"
          : "Stores coral";
      VisitorView.draw(
        scene,
        path,
        progress,
        rewatch ? "Visit 2" : "Visit 1",
        memory,
        progress === 1 ? "Escaped!" : "",
      );
      if (stage === 0)
        return [
          "Lunch within reach.",
          "Clover can sense a visitor nearby. There’s no way to tell whether it will bite. Watch how long Clover stays by the fruit.",
        ];
      if (stage === 1)
        return [
          "That touch hurt.",
          "A bite stores one detail in Clover’s memory. The visitor was coral. Now we’ll put Clover back at the start.",
        ];
      if (stage === 2)
        return {
          remember: [
            "Here it comes again.",
            "The coral color matches the bite memory. Watch for a turn away from the food before the two touch.",
          ],
          forget: [
            "Same memory, no access.",
            "Clover still has a record of the bite. This time we stop the brain from reading it. The visitor starts in the same place.",
          ],
          safe: [
            "Just as close, but blue.",
            "This visitor pursues Clover too. Its color doesn’t match the bite memory. See if Clover gives up the food.",
          ],
          fast: [
            "Can memory keep up?",
            "The coral visitor moves 50% faster. Clover can still recall the bite, but its body has the same speed limit as before.",
          ],
        }[mode];
      if (stage === 3) {
        if (path.at(-1).hit)
          return [
            "A bite on step 15.",
            mode === "fast"
              ? "Clover did leave the food. The faster visitor caught up on the turn."
              : "The visitor reached Clover at the food, just as it did on the first visit.",
          ];
        if (path.some((f) => f.contact))
          return [
            "They touched.",
            "The visitor reached the fruit. The touch didn’t hurt, and Clover didn’t have to leave.",
          ];
        return [
          "Just out of reach.",
          "This is the moment the first visitor caught Clover. Watch how far the chase takes Clover from the fruit this time.",
        ];
      }
      if (path.at(-1).hit)
        return mode === "fast"
          ? [
              "Too fast for Clover.",
              "Clover turned and still got bitten. In 4,096 fresh tests with this brain, speeding up the visitor raised bites from 0.20% to 90.53%.",
            ]
          : [
              "Bitten a second time.",
              "With recall blocked, Clover stayed close to the fruit until the bite. Choose “Keep the memory” to see the same chase with recall restored.",
            ];
      if (path.some((f) => f.contact))
        return [
          "Clover kept eating.",
          "The blue visitor touched Clover without hurting it. Clover got almost twice as much food as it did while dodging the coral visitor.",
        ];
      return [
        "Clover dodged the bite.",
        "Clover left the fruit, looped around the visitor and came back. Was it the memory? Try blocking recall while everything else stays the same.",
      ];
    },
  });
  lesson.start();
})();
