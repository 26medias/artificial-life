# Can a useful body shape become a trap for its descendants?

[Research log](README.md#116--can-a-useful-body-shape-become-a-trap-for-its-descendants) · [Body editor](../BODY_PLAN.md) · [What extra arms do](arms.md) · [Glossary](../GLOSSARY.md)

Imagine a creature with two arms pointing in opposite directions. Opening one arm pulls the animal to a meal. Opening the other takes it straight back. It can visit two harmless patches again and again. Will families with this shape become rarer if food grows back too slowly?

## A reason to suspect the shape matters

Every step costs two energy. An emptied patch holds five food units when full. Replacing a quarter of what’s missing each step gives **2.1875 units after two steps**. Replace one eighth instead and it has only **1.171875**. The same two-step trip can cover its costs in one place and leave the animal hungry in another. The creature cannot see how much food remains.

In a pilot, we gave the first trained brain (187101) fixed pairs of arms on 512 shores from seed 337001. We tried angles of 45°, 90°, 135° and 180°, with regrowth fractions of one eighth, one quarter and one. We also tested rooted bodies and walking with recall blocked. With normal movement and memory, animals with opposite arms lived 32.87 steps at quarter regrowth and 21.91 at eighth regrowth. The other three angles averaged about 31 to 32 steps in both settings. The [body editor](https://26medias.github.io/artificial-life/build.html?arms=10001000&walk=1) used the second trained brain (187102).

Those fixed bodies tell us little about competition between lineages. The experiment below measures the descendants of a mixed population. We will keep both development networks separate from the six follow-ups.

## What the descendants inherit

One inherited value sets the separation of the arms. The two feeding tips sit 1.2 patch widths from the center. In the body’s coordinates the first points right. The second points clockwise by 45°, 90°, 135° or 180°. Each animal starts with a random orientation and keeps it throughout life. All have two receptors and two feeding choices plus waiting. Adding a new way to eat could [change action probabilities on its own](arms.md).

Within a population every animal has the same frozen [trained brain](hunger.md). Newborns start with empty memories and fresh bodily reserves. The network receives noisy local readings from its two tips, feedback about the last meal, and its own reserves. It receives no angle, map, supply level, family identity or instruction to return. Movement, health, energy, injury and food follow [the spatial feeding experiment](roaming-design.md#exchange-the-world-and-the-motor). We match noise by receptor number across angles.

## How selection works

- Start 16 independent populations of 64. Each begins with 16 of each shape, shuffled within population using seed 337099.
- Each individual lives on its own fresh shore for up to 48 decisions. Its reproductive weight equals the number of decisions begun alive. A creature that dies on its very first decision still gets weight one.
- Draw 64 parents with replacement, within population, in proportion to those weights. Copy the angle. Each child independently has a 4% chance of switching to one of the three other angles with equal probability.
- Repeat for 24 reproductive transitions. Generation 0 contains the founders. Generation 24 is a census of their descendants. Use seeds 337101 through 337124 for batches of 1,024 lives. Use seed 337199 with separate streams per generation for parent draws and mutations. Match the initial populations, worlds and chance streams across settings and networks.
- For a **neutral comparison**, draw parents uniformly, with identical inheritance, mutation and random numbers. Neutral parents ignore lifetime, so we can compute that genealogy once without simulating its meals.

This is selection imposed by the experimenter on how long an organism lives. The animals do not meet, mate, share patches or pass on experiences. Angles can change by mutation. Neither brain weights nor the selection law can evolve here.

## Five settings

| Name | Movement and environment | Why try it? |
| --- | --- | --- |
| Quarter | Walk to each meal. Refill one quarter. | Returning every other step can pay for itself. |
| Eighth | Walk to each meal. Refill one eighth. | A repeating two-step trip loses energy. |
| Drifting food | Like Eighth, then shift food one patch to the right after every refill. Materials stay in place. | A return to the same surface need not be a return to depleted food. |
| Rooted | Like Eighth, but opening an arm does not move the animal. | Can the orientation of the sensors alone explain the change? |
| Recall hidden | Like Eighth, but hide the contact lookup during each decision. | Does the pressure require reading back an earlier meal? |

All use the same periodic eight-by-eight field. Food carried away by drift wraps around at the edge. The four shapes have the same cost. Only the first two settings enter the primary comparison.

## What would count?

The **primary test** is the final percentage of opposite-arm descendants in Quarter minus that percentage in Eighth. We predict a positive difference. Average all 16 populations for each network. Show each paired training run, then give each of the six follow-ups (187103 through 187108) equal weight. Use a descriptive 95% interval from 32,768 resamples of whole follow-up networks, with replacement, NumPy seed 116095. Keep populations and treatments together within each draw. Report both development brains separately.

Show the frequency of all four angles over time and the final composition of every population, including the common neutral genealogy. Compare Eighth with neutral reproduction and with the three additional settings. Record actual family trees. Attribute a change to the specified selection procedure only.

Separately, try every shape on the **same 2,048 new shores** in each of the five settings per network using seed 337201. Measure mean steps alive, final survival, starvation and injury. On meals from the third onward, record how often the animal feeds from the same grid cell as two meals earlier. Report this as a fraction of all eligible meals, including repeats with a wait in between. This comparison tests what the inherited shapes do. It avoids comparing whichever individuals happen to remain after selection.

A drift effect can implicate local depletion, but moving food also changes later decisions. Returning to a cell does not demonstrate a mental map. A trend across generations here would not establish that an arbitrary animal evolves symmetry, or that new body parts or goals emerge spontaneously.
