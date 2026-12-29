# When a creature eats again, does it return to the same place?

[Artificial Life](../README.md) · [Plan 102 in the research log](README.md#102--did-the-animal-go-back-to-the-same-meal) · [Glossary of experiments](../GLOSSARY.md#experiments) · [Read the results](tiles.md)

> Picture an orchard repeated in all directions. Finding an apple tree again might mean you found the way back, or simply passed the next tree. We can mark the physical source of each meal without showing those marks to the animal.

[An exploratory heading check](odometry-design.md#exploratory-analysis-after-the-first-four-follow-ups) gave a puzzle. In the development run an individual typically steered back toward its last meal of the nutrient in shorter supply. In the first four follow-ups on the disturbed plane, the average direction was **away** from that endpoint. Some individuals still fed regularly. These worlds wrap around. Moving away from a place can lead back to it.

A periodic world can also be described as an infinite landscape of identical copies. A body walks in a straight line across each edge. It can meet a new copy of a source it has already used. Does the policy rely on this repetition? We specify the following test before running it. All policies come from the [movement study](odometry-design.md). These new worlds test transfer of those policies. We have already seen some of their behavior.

## One past, three futures

Use the disturbed square and cube with the original random orientations, movement error, noisy motion readings, local chemical mixtures and private displacement records. The body never senses an address, a boundary, whether the field repeats, the position of a source or the distance to it. Every copy has the same chemical field and two sources, one of each nutrient. Let the individual move 384 times. Preserve the whole history and all current state at that point.

Make three branches and follow them for 96 further movements.

1. **Repeated.** All copies of both sources still supply the body.
2. **Nearest.** Keep only the nearest copy of each source as of the fork. Each retained source stays in place. In an exact tie use the centered interval that includes its negative endpoint for the vector from source to organism.
3. **Last.** Keep only the copy of each source that most recently supplied this individual. In the absence of any prior intake of that nutrient, use the nearest copy at the fork.

Keep the sensory field periodic, the space open to movement and all source radii and contact rules unchanged. No reset or marker tells the organism which branch it is in. A retained source can feed the individual repeatedly, provided it leaves and enters again. There are no walls. In particular, reaching a removed source gives zero intake and the body can leave the two retained sources far behind.

The experimenter counts tile crossings separately in each dimension. That information is available only to the habitat and the observer. Check all positions, entry events and stores by integrating physical movements in unwrapped coordinates. Verify that all actions match through the first changed intake, including the command that caused it. Verify that a uniformly acting control follows exactly the same path in all three branches even after intake changes.

## Comparisons

Use the intact trained controller, erase or reverse its directional inputs, or use uniform movement. Apply the controller condition from birth. Match physical starts, command wiring, action draws, sensor noise and disturbance draws between conditions by moment. Earlier paths can differ between controllers. **Only the three branches of a single controller have exactly the same past.**

The primary measurement is the lower store on the disturbed plane with the intact controller, repeated minus nearest, averaged over movements 417–480. This omits the first 32 movements after the fork, more than enough time to exhaust both starting stores without another meal. Include every world and keep zeroes.

Report all three 32-move intervals after the fork, the proportion ever missing an intake relative to the repeated world, the proportion of actions changed, first encounters with both nutrients since the fork, and the fraction of steps with both stores positive. Among post-fork meals on the repeated terrain with previous experience of the same nutrient, measure how often the supplying copy differs from the previous one. Count meals of each nutrient separately. Report missing fractions when no meal qualifies. Include paths with uniform movements to estimate how much any policy can lose simply from having fewer sources. Contrast the loss under the intact controller with that under erased directions. The comparison cannot equate their states at the fork.

Use 96 new worlds per space and fitted controller. Take the training seed plus 620,000 for the plane and plus 630,000 for the volume. Use blocks of 32 future draws. Keep development fit 227101 separate. Give equal weight to individuals within a fit except for the conditional meal analysis, which weights eligible meals equally. Give the eleven follow-up fits 227102–227112 equal weight. Resample whole fits in matched sets 32,768 times using seed 847201 for pointwise 95% intervals. The other comparisons are exploratory.

A large difference could arise from dependence on resource density, movement patterns, the repeated landscape or interactions among them. Returning to the same physical source can also happen accidentally. This test can establish which source contacts were necessary for a given history and how much continued supply mattered. It cannot show that the body represents a repeating landscape.
