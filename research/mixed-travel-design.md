# Does an inherited way of traveling spread when other bodies can compete?

[Artificial Life](../README.md) · [Plan 70 in the research log](README.md#70--can-one-founder-introduce-a-way-of-traveling-into-a-population) · [Glossary of evolution](../GLOSSARY.md#evolution) · [Read the results](mixed-travel.md)

> To see whether a way of traveling could spread, we put one family among rivals with different steering. Each child inherits its parent’s network. We can change how common a family is at the start and count the time its members live.

In the first five [paired searches](pressures-design.md), selection for time alive under pursuit and hunger sometimes produced close, aligned travel. Blocking the view of nearby bodies could reduce survival. Separately selected groups with that restriction could also live a long time. A population of identical controllers cannot tell us which of two families will persist when they share the surface.

We specify this test before running any mixed competitions. We have inspected movement and survival for the first five search pairs. The final three pairs have yet to complete evaluation. Keep their results visible separately.

## Combine the life cycle and the two risks

Use the short-range neural pursuer, movement and covered ground from the two-risk experiment, with eight collision correction passes. Add the [life cycle](succession-design.md) with 14 founders and room for 24 small bodies. A small body starts with 1.6 units and pays .045 after feeding. A surviving individual at least 32 ticks old can transfer 1.28 units to an offspring if its reserve reaches 2.65. Newborns start near their parent with an independent heading and life span. Life spans are uniform integers from 480 through 960 ticks. Competition for birth slots and transfer of energy follow the existing settlement rules. Count captured individuals before starvation and check aging among survivors. All can feed on their last movement. Excess above capacity is discarded.

Each small body samples 24 rays and 24 local patches of ground. All bodies cast shadows and displace one another. Each offspring inherits its parent's steering weights, optical sensitivity and family tag. There is no mutation, learning or reward for group geometry. The tag is used only for analysis. The hunter has its own sensor and controller and does not reproduce.

- **Ordinary** descendants inherit the controller selected under both risks and ordinary vision.
- **Adapted** descendants use the controller independently selected under both risks with peer images blocked. After casting, any ray ending on another small body returns blank. The hunter can still be seen when unobstructed. Ground readings are unchanged.
- **Masked** descendants use the ordinary weights with the same optical restriction as the adapted descendants. This is a sensory intervention on an existing policy.

## Matched competitors

For each of the eight matched searches, generate 128 new worlds with seeds 179101–179108 in order. Reuse founder positions, directions, life spans, initial family assignments and streams of disturbances across conditions. Outcomes, descendants and subsequent experiences can differ. Carry every world for 768 ticks, including after extinction.

1. **Primary.** Start with seven ordinary and seven adapted founders. Repeat with types exchanged at every founder position.
2. Repeat with seven ordinary and seven masked founders, then exchange types.
3. Give the ordinary type one of fourteen founder positions, with the other thirteen adapted. Exchange the types to start with thirteen ordinary and one adapted.
4. Run homogeneous worlds of each of the first two types on the same starts. This distinguishes performance in separate groups from competitive success.
5. Repeat all eight assignments with harmless pursuit. The hunter still moves, makes contact and enters recovery. Only capture mortality is disabled. The small bodies still need to eat.

## What counts as success?

For each world, divide the sum of living decisions of the ordinary type by the sum across both types through tick 768. Count the individual alive at the start of the decision, including its last tick. Use both founding assignments and average over worlds within search pair. **Primary outcome** is that share against adapted controllers under lethal pursuit, minus 50%. Report the comparison with the masked controller, the change when capture becomes harmless and the rare-start shares relative to their starting frequency. Also report censuses at ticks 96, 192 and 384. Population collapse can produce similar shares with very different amounts of time lived.

Track births, deaths by cause, living families, total time, intake and movement separately. For a diagnostic of local motion in a changing population, count a living decision as close when the nearest living peer is within .35, and as close and aligned when the cosine between the two headings also exceeds .90. Use the scene at the start of the decision and include solitary bodies in the denominator. This two-body statistic differs from the sustained group travel test with fixed membership. Neither quantity enters selection, reproduction or sensing.

Report each search pair. Show the development pair separately. Describe the other seven using 32,768 matched resamples of whole pairs (seed 179201) for pointwise 95% intervals and give the average of the last three separately. The competition tests selection on existing alternatives. A lineage can gain from many features of its steering and sensing. Its success alone cannot isolate a causal benefit of flocking or demonstrate how a population initially acquired those weights.
