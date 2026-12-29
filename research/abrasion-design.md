# Will selection for feeding favor moving a loose object?

[Artificial Life](../README.md) · [Plan 66 in the research log](README.md#66--can-an-animal-discover-a-use-for-a-loose-object) · [Glossary of worlds and bodies](../GLOSSARY.md#worlds-and-bodies) · [Read the results](abrasion.md)

> A loose disk can scrape food out of the ground. The creature can only turn as it moves forward. If it starts steering into the disk, replaying the same paths without scraping lets us count how much of its diet depended on that push.

A moving object can expose a patch of stock. The patch closes gradually. Can steering selected only for intake exploit this effect? This tests a physical prerequisite for tool use. Simple attraction to any bright object may be sufficient. Success would leave open whether an organism can recognize a useful object, change strategies in its lifetime or anticipate a consequence.

## Make contact and feeding separate events

Use a continuous periodic square of side 3.2. The organism starts at a uniform position and heading. Place a stationary disk at an independent uniform bearing and a distance drawn uniformly from .50 to 1.25. The organism has radius .08, mass 1 and a single turn command bounded by .40 radians. Add independent normal motor noise of standard deviation .04. It attempts .055 forward travel each tick. The disk has radius .14 and mass 2. It retains 45% of its velocity before each step. At first contact, exchange momentum along the line joining the centers until both normal velocities agree. Tangential velocities persist for the rest of the step. Only the organism renews its propulsion.

A 24 × 24 [surface](../alife/spatial/cover.py) starts uniformly full and covered. Each tick refill .004 of the missing stock and close .08 of the opening at each cell. At each body's final cell add .09 opening per unit of work, capped at full access. Work is path length this tick divided by .055, multiplied by 1 for the organism and by either 5 (rough) or 0 (smooth) for the disk. Neither can work by sitting still. At its final cell the organism takes .15 times accessibility, limited by remaining stock. The diagonal of a cell is shorter than the sum of the radii. The organism has to visit a cell **later** to benefit from work by the disk.

The organism senses a panorama with 24 directions, optical range 1.30 and local stock and accessibility sampled on a ring of radius .20. The disk has reflectance .60 regardless of roughness. The [steering network](../alife/neural/steering.py) uses proximity, reflectance, bearing, relative motion and the two scalar samples. Its five hidden units share 50 weights across directions and respect reflection symmetry. It receives no position, object identity, roughness, reward, force or direction to a target. The controller has no internal memory in this test. The environment can retain marks.

## Select only on intake

For each seed 176101–176108 run two independent parameter searches with matched initial random draws, one with a rough disk and the other with a smooth disk. Use the [same search procedure](../alife/experiments/selection.py) for both. Start with independent zero-mean normal weights at standard deviation .55. Draw 64 candidates per generation. Score by mean total food taken over six new worlds of 160 ticks each. All candidates share placements and motor disturbances within a generation. Move each mean and standard deviation .35 toward the statistics of the best ten candidates, with a .09 floor on standard deviations. Use the last center after 48 generations. The selective advantage can only come through intake. There is no reward for contact, object motion or persistence. This is an offline search with no births or deaths.

A separate pilot with seed 176051 tested the initial 64 candidates on six worlds. Rough and smooth objects gave means of 5.12 and 3.39 units, respectively. Some unselected networks moved the object substantially. The pilot informed feasibility and supplies no weights or trials to the main comparison.

## Isolate the physical effect

Use 256 new worlds per search seed, seeds 176201–176208, for 160 ticks. Share starts and disturbances across interventions within each seed. Run the two selected controllers with the **same rough disk**. At every tick also settle a second surface with the same organism path, work and demand. Remove only the work from the disk. Let both surfaces refill and deplete separately. Only the original surface provides sensory input.

The primary measurement is total intake minus intake on that second surface. Compare this difference for the rough-trained controller with that for the smooth-trained controller, paired within search seed. This isolates how much food disk motion made available along a realized path. It does not measure willingness to push, and it includes later effects on depletion. Also measure the change in actual intake when the disk becomes smooth and the controller can respond to the altered surface. Record disk travel, organism travel, ticks with a positive impulse, longest consecutive run, and how often the organism visits ground previously worked by the disk.

Compare the following conditions.

- Test both selected controllers with rough and smooth disks.
- For the rough-trained controller separately hide the disk optically, blank the ground measurements to their initial values, or fix the disk in place. Leave the remaining sensing and physics intact.
- With a rough disk also test straight steering, the first unselected candidate and the final center of a search with random ranks.
- Test both selected controllers on two transfers separately. Increase the rough disk to radius .18 and mass 4. Alternatively give the organism radius .065, speed .072 and maximum turn .31 with the original disk.

Report every paired seed and pointwise descriptive 95% intervals from 32,768 paired resamples of the eight search seeds with seed 176301. The search is the unit of replication. Include the first candidate and random ranks to check how much the network and geometry supply before any fitness selection. A benefit under the fixed path comparison alone cannot establish flexible choice or planning.
