# What makes a body's own sensory experience useful?

[Artificial Life](../README.md) · [Plan 61 in the research log](README.md#61--can-a-moving-animal-teach-itself-to-recognize-smells) · [Glossary of learning](../GLOSSARY.md#learning) · [Read the results](twilight.md)

> The animal has one short day to learn which sights go with which smells. It can move, so it chooses some of the examples it learns from. We can copy it at dusk and switch off just the connections it formed that day.

This follow-up was specified after the [moving-body study](twilight.md). On entirely new materials, another individual's sensory map transferred well once the experimenter corrected the wiring. On its own path, the recipient did better with its own weights. Does that difference depend on the materials, the particular history of encounters or how the body moved?

## Separate material signatures from the path

Use the [same 96-tick physical and neural model](twilight-design.md), 48 daylight decisions, rate .1 and four frames. For each recipient choose the preceding life in the batch as donor, with wraparound. Both use the same motor. Each world has four physical signatures. The schedule chooses which of the four appears, where it comes from and how it moves.

Record the movements of both individuals. Replay each sequence twice. Once keep its own four signatures. Once substitute the four signatures from the other world, preserving the material index at every release, visual noise, effect assignments, launch parameters and every action. The optical and chemical measurements must be regenerated from the new physical signatures. Check identical body positions, contact times and outcomes during each replay. Recover the original private map exactly when no signatures change.

At nightfall in the recipient's original life, replace only the 54 sensory synapses. Keep its position, past contacts, partial sensory histories, next movement draws and world. Transfer all donated maps with chemical inputs corrected by the observer. There are four combinations.

| Daylight history used to form the map | Recipient's signatures | Donor's signatures |
|---|---|---|
| Recipient's locations, releases, material sequence and contacts | Own map | Change signatures only |
| Donor's locations, releases, material sequence and contacts | Change history only | Donor map |

**Primary comparison.** Net over the 48 dark ticks with the own map minus net with the donor history under the recipient's four signatures. Also estimate the contribution of changing signatures with either history, the history contrast with foreign signatures and the difference between the two history contrasts. Include a zero map as a reference.

An advantage for matching the history could arise because the same materials occur in the same order as the experiences in episodic memory. This comparison bundles the order, geometry, motion and contacts. It cannot isolate a need for voluntary exploration.

## Change the body's movement within a world

Keep the original four signatures and the same exogenous schedule. Generate additional maps by changing the daylight actions. Again transfer only the map to the original body at nightfall.

- Draw new action uniforms for the same policy.
- Rotate the original action sequence by 24 ticks. This preserves the exact counts of movement in every direction and rest.
- Force rest throughout daylight.
- Hide the gain and injury readings from the motor while keeping contacts physical. The body can still see and smell. No feedback enters the private sensory update in any arm.

Report daylight contacts and activity for these alternative paths as well as subsequent net in the common recipient. The launches depend on the body's position. A change of action can affect the next release position and the contacts that follow. Do not charge the alternative histories' movement against the recipient's dark return. These interventions test which evidence can produce a useful map, independently of the value of a complete policy.

## Estimation

Use 2,048 new lives per motor with seeds 170031–170038 in the [published order](nocturnal.md#every-fit). Retain all lives including those with no contact. Keep motor 167011 separate, as in the original study. Average within each motor before computing means and 95% pointwise percentile intervals from 32,768 paired resamples across the seven follow-up motors with seed 170151. Donor pairs stay together.

The physical substitution and matched wiring are experimental interventions. A body has neither access to another's brain nor knowledge of material indices.
