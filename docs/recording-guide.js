// Editorial notes for the bundled recordings. They never modify a recording.
// Each entry links the question to its study and a useful playback start.
"use strict";
const RecordingGuide = (() => {
  const notes = {
    free: [
      6,
      0,
      "Is a tight cluster a flock?",
      "The two groups start in exactly the same places. Their ancestors faced different predators. Follow the trails. Do the closest neighbors actually head the same way?",
    ],
    pursued: [
      6,
      0,
      "What happens when the hunter arrives?",
      "The red diamond pursues both groups. In their ancestors’ world a crowd could stop an attack only on the right. Watch how tightly the swimmers pack together. Here nobody is removed.",
    ],
    scrambled: [
      6,
      0,
      "Can a flock trust what it sees?",
      "The swimmers see their neighbors in the right places, but get scrambled information about how they move. Follow the trails, then try the same recording with normal sight.",
    ],
    transparent: [
      6,
      0,
      "What if the swimmers can’t see one another?",
      "You can see both groups. The swimmers have lost sight of their neighbors. Watch whether any shared direction lasts after they leave their starting positions.",
    ],
    community: [
      11,
      18,
      "How much memory does a baby inherit?",
      "A newborn starts with empty memory slots. Its capacity can differ from its parent’s. Watch for gold rings at births, then choose a body to follow its family. The diamonds can help or hurt.",
    ],
    "priors-independent": [
      10,
      3,
      "Does one injury make a stranger look dangerous?",
      "A first contact helps on the left and hurts on the right. A new material arrives at step 14. In training, one material gave no clue about another. Watch who approaches the second diamond.",
    ],
    "priors-clustered": [
      10,
      3,
      "Can one bite tell you about a whole world?",
      "During training, some worlds contained mostly harmful materials. Others were mostly safe. Watch how each creature responds to a new visitor after a single meal or injury.",
    ],
    "encounter-contact": [
      9,
      3,
      "Will the same visitor get a second chance?",
      "A diamond feeds one creature and hurts the other. Both rest until step 14. Watch the distance to the returning diamond. A disappearing diamond means contact.",
    ],
    "encounter-novel": [
      9,
      3,
      "Does a warning spread to a stranger?",
      "The second diamond looks the same to us. The creatures sense a different material. Watch where they move after step 14.",
    ],
    "encounter-blocked": [
      9,
      3,
      "Can the body react without recalling the first visit?",
      "The first contact still changes the body, but both brains lose access to their contact memories. Watch their paths when the same material returns.",
    ],
    "encounter-latent": [
      9,
      3,
      "Can a brain learn its own internal signals?",
      "We let training decide what the slow signals would mean. One body gets fed, the other hurt. Compare the first turn when the same material returns.",
    ],
    "encounter-recurrent": [
      9,
      3,
      "Can a brain remember without a separate notebook?",
      "This brain passes an internal state from one decision to the next. When the material returns at step 14, watch for a different response after injury.",
    ],
    "motion-fast": [
      13,
      3,
      "Can fast motion become a warning?",
      "The first object is fast. A different one approaches just as fast. In one world that speed means a meal. In the other it means injury. Watch the first turn at step 14.",
    ],
    "motion-slow": [
      13,
      3,
      "What if a slow visitor follows a fast one?",
      "The first object moves fast and the second moves slowly. The effect of contact changes with speed. Follow the second diamond and see which creature approaches.",
    ],
    "motion-scale": [
      13,
      3,
      "How does the brain judge a second fast visitor?",
      "Both visitors move at the same speed, but the second has a different appearance. Compare the fast estimate in the body readings with the direction of travel.",
    ],
    "pursuit-medium": [
      25,
      4,
      "Does a false report change a chase?",
      "Both creatures lose energy. On the right only, the body reports a gain. Follow body 0 until its pursuer can take energy again, and compare the gaps.",
    ],
    "pursuit-fast": [
      25,
      4,
      "Can a warning help against a faster pursuer?",
      "The same attack costs energy on both sides. The right copy senses a gain instead. Watch whether body 0 can get away before the pursuer recovers at step 19.",
    ],
    "motor-reversal": [
      26,
      314,
      "Can the animal learn to steer all over again?",
      "At step 320 the controls reverse on the right. The bright patches hold more food. Follow the paths and watch how much energy each animal keeps.",
    ],
    "motor-retention": [
      26,
      314,
      "When is forgetting useful?",
      "Both sets of controls reverse. On the left the creature retains its old training. On the right the effect of past learning fades a little each move. Compare their energy after the switch.",
    ],
    "motor-regulated": [
      28,
      314,
      "Can a body decide when to forget?",
      "The controls reverse on the right. Watch how much of the old learning each brain keeps after the next movement. A smaller percentage means a faster change.",
    ],
    "exchange-success": [
      33,
      0,
      "Does a successful grab encourage another?",
      "Body 0 tries to take energy from a neighbor. On the right the pump jams just once. Watch how the chance of trying again changes in a separate test situation.",
    ],
    "exchange-sensing": [
      33,
      0,
      "What if the animal can’t feel a gain?",
      "Body 0 takes energy in both worlds. On the right the sense of success is hidden. Compare how willing body 0 is to take again.",
    ],
    "exchange-loss": [
      33,
      0,
      "Can an early loss change a later habit?",
      "Another animal tries to take energy from body 0. A jam saves it on the right. Watch body 0’s own tendency to take energy after that first exchange.",
    ],
    "resemblance-frequent": [
      37,
      24,
      "Can a harmful object look like food?",
      "The third diamond can hurt the creature. On the left its ancestors were selected for making contact. At step 28 choose a surface reading to see how the markings differ.",
    ],
    "resemblance-rare": [
      37,
      24,
      "What if nobody meets the mimic?",
      "There were no successful contacts during selection. Compare the two paths as the third diamond approaches. A failed opportunity to select a trait can leave the two worlds identical.",
    ],
    "optics-short": [
      42,
      43,
      "Does short-range sight help a group escape?",
      "The hunter can see on both sides. On the right the travelers can’t see their peers, though a neighbor can still block the view. Jump to each group’s first loss.",
    ],
    "optics-long": [
      42,
      0,
      "Does a longer view help a group escape?",
      "Pick a traveler to see its line of sight. On the right neighbors leave gaps in that view. Compare how many travelers are still alive when the hunter catches one.",
    ],
    "grazing-transfer": [
      43,
      84,
      "Can a feeding ground bring grazers together?",
      "Fourteen grazers must uncover their food on the left. On the right it’s available from the start. Compare their trails and the average distance to a neighbor.",
    ],
    "succession-mixed": [
      44,
      0,
      "Can two kinds of grazer share a pasture?",
      "One kind can see neighbors. The other senses the ground. When a grazer is full, it wastes the excess on the left and leaves it on the right. Jump between the counts to see whose descendants remain.",
    ],
    "anticipation-cues": [
      46,
      39,
      "Believe the color or believe the speed?",
      "A familiar appearance suggests a meal. Slow movement suggests injury. The same visitor returns to animals with different histories. Compare their forecasts before either makes contact.",
    ],
    "anticipation-swap": [
      46,
      39,
      "Can we change which clue a creature trusts?",
      "One copy gets four numbers from a different history just before the return. Both remember the same contacts. Compare the forecasts and the first turn at step 44.",
    ],
    "escape-conditioning": [
      53,
      12,
      "Can a single injury teach a dodge?",
      "The first visitor feeds one animal and hurts the other. It approaches from a new direction. Watch where they move when both are free at step 17.",
    ],
    "escape-preview": [
      53,
      12,
      "What can three extra pictures tell an eye?",
      "Both animals were hurt. Only one sees the return before it can move. Pause at step 17. Compare how likely their brains think a collision is.",
    ],
    passing: [
      57,
      13,
      "Can a dodge cause a collision?",
      "A diamond passes on opposite sides. It would miss a still body either way. At step 17 the eyes see the same image. Follow the next six decisions.",
    ],
    "nocturnal-dusk": [
      59,
      42,
      "Can a smell bring back a daytime memory?",
      "The lights go out at step 48. An injury left a scent. Only on the left can that scent directly retrieve the corresponding visual memory. Watch the next move in darkness.",
    ],
    "nocturnal-reversal": [
      59,
      42,
      "What if the dangerous smell becomes safe?",
      "At dusk every material switches from helpful to harmful or the reverse. Compare what the two animals recall and what their memories now cost them.",
    ],
    overlays: [
      62,
      85,
      "Are these animals even together?",
      "Each animal lives alone. We laid eight paths on top of one another. On the left they experience the same pattern of food. Watch bodies 5, 6 and 7 around step 88.",
    ],
    "arbitration-injury": [
      64,
      46,
      "Can a tiny chemical change cause an injury?",
      "At dusk we exchange four slow signals in one copy. Compare the chance of moving at step 49, then see who gets hurt five steps later.",
    ],
    "arbitration-gain": [
      64,
      46,
      "How can one small move cost a meal?",
      "At dusk we change four slow signals on the right. Watch for a different movement at step 49. Jump to the next contact to see who misses a meal.",
    ],
    "surface-peers": [
      65,
      0,
      "Do they need to see one another to move together?",
      "All 14 animals have the same steering network. On the right neighbors disappear from the eye. Watch the trails as the animals start moving.",
    ],
    "surface-disk": [
      66,
      5,
      "Can pushing a disk uncover food?",
      "The disk can scrape the ground only on the left. Follow it past step 11 and watch when the animal gets its first extra meal. That takes more than just moving the disk.",
    ],
    "choice-report": [
      68,
      665,
      "Does one meal change the way an animal steers?",
      "One copy gets a different report about a meal at step 672. Jump to step 704. Which body switches to the style of steering it learned with a rough disk?",
    ],
    "mixed-travel": [
      70,
      34,
      "Can one founder change a whole group?",
      "Pink swimmers use a different brain. The purple hunter can kill only on the left. Compare births and surviving families after the first contact.",
    ],
    recall: [
      77,
      12,
      "Would a different memory change the escape?",
      "Both copies were hurt. One receives a memory of being fed instead. Look for a different turn when the same visitor returns.",
    ],
    roaming: [
      80,
      0,
      "Can a good memory lead to starvation?",
      "A rooted animal feeds through four tips. Both copies get their first meal from tip 4. Only the left remembers it. Each step costs two food units. Can that patch grow back fast enough?",
    ],
    risk: [
      88,
      7,
      "When is another bite worth the risk?",
      "The approaching meal can hurt. One copy is starving and the other has little health left. Compare their movements from step 11 and see who takes the meal.",
    ],
  };
  function get(file) {
    const key = file.replace(/(-\d+)?\.json$/, "");
    if (!Object.hasOwn(notes, key)) return null;
    const [study, start, title, watch] = notes[key];
    return { key, study, start, title, watch };
  }
  // Interpret only the fields defined for this family. In particular, a
  // signed approach score or forecast is not a probability.
  function read(story, row) {
    const [tick, [a, b, c, d], bodies] = row;
    const pct = (n) => Math.round(100 * n) + "%";
    const val = (n) => n.toFixed(2);
    const direction = (x) =>
      x > 0.04 ? "Toward" : x < -0.04 ? "Away" : "No clear preference";
    const memory = (x) =>
      x > 0.04
        ? "Recalls a gain"
        : x < -0.04
          ? "Recalls injury"
          : "No strong recall";
    switch (story.study) {
      case 6:
        return [
          a > 0.8
            ? "Moving in step"
            : a > 0.5
              ? "Some shared direction"
              : "Mixed headings",
          "Nearest neighbor about " +
            (b / (bodies[0][3] * 2)).toFixed(1) +
            " body widths away",
        ];
      case 9:
      case 10:
      case 13:
        if (tick < 6)
          return ["Waiting for contact", "Both bodies are held still"];
        if (tick < 14)
          return [
            a > 0 ? "First meal" : "First injury",
            "The next visitor appears at step 14",
          ];
        if (!row[3].length)
          return [
            "Second contact",
            a > 0 ? "The balance is positive" : "The balance is negative",
          ];
        return [
          direction(b),
          c
            ? "What the brain favors right now"
            : "The visitor is outside the eye",
        ];
      case 11:
        return [
          a + " alive",
          b.toFixed(1) + " slots each on average, " + c.toFixed(1) + " in use",
        ];
      case 25:
        return [
          val(b) + " apart",
          d > 0
            ? "Pursuer recovers in " + d + " steps"
            : "The pursuer can draw energy",
        ];
      case 26:
      case 28:
        return [
          val(b) + " energy",
          (story.study === 28 ? a : c).toFixed(2) +
            "% of past learning retained",
        ];
      case 33:
        return [
          a.toFixed(1) + "% chance of taking",
          "Body 0 in the same test situation",
        ];
      case 37:
        return [
          a + " meals, " + b + " injuries",
          direction(d) + " on the next choice",
        ];
      case 42:
        return [
          a + " travelers remain",
          "Nearest to the pursuer is " + val(c) + " away",
        ];
      case 43:
      case 65:
        return [
          a > 0.8
            ? "Moving in step"
            : a > 0.5
              ? "Some shared direction"
              : "Mixed headings",
          "Mean gap to nearest neighbor " + val(b),
        ];
      case 44:
        return [
          c + " families remain",
          a + " with sight, " + b + " sensing ground only",
        ];
      case 46:
        return [
          a > 0.04
            ? "Expects a gain"
            : a < -0.04
              ? "Expects injury"
              : "Uncertain forecast",
          c + " contacts so far",
        ];
      case 53:
      case 57:
      case 77:
        return [pct(a) + " contact forecast", memory(b)];
      case 59:
        return [memory(a), pct(c) + " chance of moving"];
      case 62:
        return [a + " moving", b + " in pairs, " + c + " in trios"];
      case 64:
        return [
          pct(b) + " chance of moving",
          "Weight on the linked senses " + (a * 100).toFixed(1) + "%",
        ];
      case 66:
        return [
          val(a) + " food collected",
          val(b) + " on that route without the disk scraping",
        ];
      case 68:
        return [
          b ? "Steering for a rough disk" : "Steering for a smooth disk",
          val(d) + " food since the switch",
        ];
      case 70:
        return [
          c + " families remain",
          a + " ordinary and " + b + " adapted swimmers",
        ];
      case 80:
        return [
          bodies.length
            ? bodies[0][5]
              ? "Opens tip " + bodies[0][5]
              : "Waits"
            : "No living body",
          bodies.length
            ? val(c) + " food, " + val(a) + " energy before feeding"
            : "The patch was too slow to refill",
        ];
      case 88:
        return [
          a + " energy, " + b + " health",
          d && c
            ? "Gained food and took damage"
            : d
              ? "Injured"
              : c
                ? "Ate a meal"
                : "Watch the gap to the diamond",
        ];
    }
  }
  function appearance(story) {
    if (!story) return {};
    const motion = story.study === 6;
    return {
      illustrated: story.study !== 80,
      births: story.study === 11,
      visitorColor: motion || story.study === 80 ? null : "#ffce70",
      singleVisitor: [9, 10, 13].includes(story.study),
    };
  }
  return { get, read, appearance };
})();
if (typeof module !== "undefined") module.exports = RecordingGuide;
