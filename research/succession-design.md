# Can a successful group leave a lasting population?

[Artificial Life](../README.md) · [Plan 44 in the research log](README.md#44--can-two-kinds-of-grazer-live-together) · [Glossary of evolution](../GLOSSARY.md#evolution) · [Read the results](succession.md)

> A grazer can open the ground for others, then leave the spot depleted. Its children will have to make a living on the same ground. We follow families with different senses through repeated births and deaths.

The [ground searches](grazing-design.md) evaluate the same number of founders over short trials. Here individuals can pay for offspring, reach an age limit and disappear. Their descendants share a surface with other families. Can lineages persist together, and does consuming material when already full affect persistence?

## What prompted the test

We tried the first pair of fitted controllers on CPU in 16 worlds with seed 151003. We started 14 bodies with the usual two senses, 14 bodies trained using only ground readings, or seven of each. By tick 384, all of the first group of worlds, 14 of the second and all of the mixed worlds had filled 24 slots. At tick 1,536, every single-type world was empty. Three mixed populations lasted through tick 2,304 with only descendants of sighted founders remaining. This small pilot suggested the question. The first fit also informed the choice of the second intervention below. Keep its new results separate from the seven other fits.

## A finite budget and two lineages

Use the [covered square](grazing-design.md#two-local-measurements-and-a-panoramic-eye) with its existing wear, recovery, refill, cost and eight contact corrections. Start 14 bodies in arbitrary locations with 1.6 energy each. Every life independently receives a maximum age drawn uniformly from 480 through 960 ticks at birth. After motion and feeding, a body pays .045. Reaching zero kills it. The upper limit on reserves is 3.2. An age death removes the remaining energy after this settlement.

When a surviving body is at least 32 ticks old and has at least 2.65 energy left, it requests one birth. Match parents to free slots by the [runtime lottery](../alife/core/runtime.py), including slots freed this tick. Capacity is 24. Charge only successful parents. A child receives 1.28 units from its parent. Place it 2.1 body radii away in a uniformly random direction with its own random heading. It can first act next tick. Birth may overlap another body. Ordinary overlap correction resumes on the next move.

An offspring inherits neural parameters, optical sensitivity and the family marker of its parent exactly. It starts at age zero. There is no mutation or private learning in this test. A body without optical sensitivity receives the same ground readings as a sighted body at that position and heading. Both types have the same appearance. No policy can sense a marker or an individual's type, age, energy, rank, population count or kinship.

## Six treatments in each world

Randomly tag seven founders and preserve their tags through reproduction. The other seven have the complementary tag. Each world starts as one of three compositions.

- **Vision and ground.** Every body uses the policy selected for survival with both sensors.
- **Ground alone.** Every body uses the policy selected for survival without peer readings.
- **Mixed.** Tagged families inherit the first policy and its functioning eye. The remainder inherit the second policy without peer readings. In the two single-type treatments the tags are neutral.

First apply the original rule where a body removes its full share and discards any amount above its reserve capacity after costs. Then repeat all three treatments with a physical limit on intake. Leave the unused excess at the contact cell for subsequent ticks. Keep pressure, opening, shares offered to other occupants this tick, the metabolic cost and the body's current energy calculation unchanged. Neither rule costs extra. The change can affect future measurements, motion and resource availability. It is supplied by the experiment, so it cannot demonstrate the evolution of restraint.

## Measurement

Use 128 new worlds for each of the eight paired fits, keyed by 151031 plus fit index starting at zero. Match initial positions, tags, initial ages, noise and the vacancy lottery by world, tick and slot across conditions. Once populations diverge, the same slot can hold different individuals. Follow each world for 2,304 ticks even if all bodies die. No immigration or reseeding. At 192, 384, 768, 1,536 and 2,304 report numbers alive, births, deaths, founders with living descendants, age deaths, energy budgets, resource remaining and occupancy of all available slots. Separate the two founder tags. Count a living founder among its own descendants.

For the primary contrast measure the number of post-step ticks with any body still alive, up to 2,304. Compare the mixed population to the mean of the two single-type populations under the original intake rule. The second planned contrast measures the effect of leaving excess material in place on this duration, averaging equally over the three starting compositions. Report outcomes at the end separately, including how often the two types still coexist. A long-lived population could have lost all but one family.

Average over all worlds including extinctions, then use 32,768 paired bootstrap draws over the seven unexamined training pairs with seed 151073 for descriptive 95% intervals. Show the first fit separately. Check mass balance, census continuity by tag, inheritance and the absence of revival after extinction. The comparisons are conditional on the available space, seed distribution, birth rule, sensor design and previously selected strategies. They cannot establish a general advantage of diversity or cooperation.
