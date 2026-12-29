# Can the timing of change select for forgetting?

[Artificial Life](../README.md) · [Plan 50 in the research log](README.md#50--can-a-changing-world-favor-offspring-that-forget-faster) · [Glossary of evolution](../GLOSSARY.md#evolution) · [Read the results](seasons.md)

> In a stable world it can pay to keep old lessons. When useful materials become harmful at regular intervals, newer experience might matter more. Here children inherit how much weight old evidence carries and start with no experiences of their own.

A freely moving body can make [different predictions](revision.md) depending on how much of its experience persists. In the earlier movement tests, objects were released toward the body. Here they drift independently, each can be taken only once, and other organisms can get there first. Do lineages carrying long memories leave more descendants in a stable environment? Can changes within a lifetime shift selection toward shorter memories?

## Test bed

Use the [shared community](capacity-design.md) with no cost for remembering, 40 surface slots, four materials, nine founders and 18 places. Each eye sees the whole scene through 32 occluding rays. A neighbor can obscure a surface. All residents share a visible coating. The nerve inputs contain no information about kinship, the season, a surface's effect or which cue matters. The eye and skin share the [previous calibration](motion-design.md) of speed. The skin averages simultaneous readings. Incoming energy and damage still account for every surface.

Each of eight groups of simulations uses one adaptive movement controller from [study 46](anticipation-design.md), including its frozen sensory projection, internal signals, recurrent state and individual plasticity. Change only the persistence of private records and scores. Both factors can now vary among contemporaries. No learning rule or set of weights changes across generations. Newborns have empty records, equal confidence, fresh plastic weights and zero concentrations.

In each world independently choose material or speed with equal probability. Two randomly chosen materials benefit all bodies and two cause injury under the material law. Under the speed law a randomly chosen side of .105 is beneficial. All surfaces initially move at a constant speed sampled uniformly between .075 and .135 in a random direction. Evaluate three schedules on the same initial worlds.

- **Stable.** Keep the starting law throughout.
- **Reverse.** Every 128 ticks reverse all signs, including for surfaces already present. Which sensory property matters stays the same.
- **Switch.** Every 128 ticks change to the other sensory property and its assigned signs. On returning to a property, reuse its original assignment.

These schedules are supplied. Birth and death continue through a change. A body may be born at any point in the cycle. A successful contact adds one energy unit or causes one unit of damage. A living body can recover .026 health per tick up to 5.5 and store six energy units. It pays .008 per tick and .004 per active move. Reaching zero health or energy or age 250 removes it. A surviving body aged at least 25 with at least four energy units can transfer two to an offspring when a slot is available. The initial founders have two units each. First contact with a surface wins it. No individual is rewarded for choosing any particular retention rate or for a pattern of movement.

## Variation and a neutral control

Give each founder three numbers. Draw an independent permutation of the nine values 0, .125, .25, …, 1 for each trait in each world. The first two specify retention of older contact weights and accumulated scores as in [study 47](revision-design.md). The third is an invisible neutral marker. Keep an additional immutable founder ID for census purposes only. At each successful birth, each of the three numbers independently steps up with probability .1, down with probability .1 or remains the same. Clamp steps to the boundaries. Compare normal inheritance with the same three traits inherited and mutated while every body expresses .5 for both retentions. Do this under each schedule. None of the other neural inputs change.

A 12-world CPU pilot using seed 158001 and actor 154011 lasted 768 ticks. All worlds were still occupied at the end. Mean record retention was .568, .547 and .413 under the three schedules in order. The neutral marker also moved, ending at .476, .600 and .548. This motivates larger tests with the expression control and checks for drift. Report the previously inspected actor separately.

## What to measure

Use 128 independent worlds per fitted controller with seeds 158031 through 158038 in actor order. Pair initial placements, trait permutations, surface proposals, action noise, birth lottery and mutation draws by tick, world and slot. After paths diverge the same slot might hold a different organism. Follow all populations for 2,048 ticks. Use censuses at 128, 256, 512, 1,024, 1,536 and 2,048. Record outcomes and the mean traits of residents in the last occupied state, including the final state if occupied. Include extinctions and report persistence separately. Track how many founder families remain and the contributions of births, deaths and transmission to changes in the living mean. Check energy balance, census continuity, newborn memory, sensor access and agreement of the trait accounting with the observed means.

For each trait and change, take the final mean in the stable world minus that in the changing world. Subtract the corresponding difference in the expression control. **The two primary contrasts** are record retention under reversal and score retention when the predictive property switches. Report all contrasts including those for the neutral trait, and the unsubtracted differences. A positive contrast suggests greater persistence was favored under the stable schedule. A change in a heritable trait alone could reflect drift, the bounds on mutation or competition with lineages carrying other traits.

Average over worlds per actor. Use the seven previously unexamined actors as the resampling units, 32,768 paired draws with seed 158073 and descriptive 95% intervals. The actors share a training distribution and all four material spectra can be learned in a short life. Selection among these bodies would be evidence about this ecology and the allowed variation. It cannot explain the origin of the neural circuitry or establish how useful memory is in general.
