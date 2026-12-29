# Can one population's experience shape another's appearance?

[Artificial Life](../README.md) · [Plan 37 in the research log](README.md#37--can-a-harmful-organism-evolve-to-look-inviting) · [Glossary of evolution](../GLOSSARY.md#evolution) · [Read the results](resemblance.md)

> A creature approaches a familiar marking because it previously led to a gain. A second kind of creature can profit from those encounters. Here its descendants can inherit changes to how they look.

In a [moving crowd](markings.md), a trained navigator used memories of surface markings to approach particular bodies. If physical contact enables another population to reproduce, can that learned response select for resemblance to a beneficial surface? No parent choice in this experiment will use visual similarity, motor commands or the navigator's internal state.

## Selection

Use the existing [planar encounter habitat](../alife/habitats/encounters.py) with one moving surface at a time. In each 42-tick life a navigator with empty memory encounters three surfaces, released 14 ticks apart. The first two have the same physical marking. The third is a member of an evolving population. It has an inherited marking. All three follow the ordinary encounter mechanics, including randomized bearing, lateral offset, speed and optical noise. An approaching surface disappears if touched. Contact with the third surface harms the navigator. It has no further chance to reach the same navigator.

Every surface is a six-dimensional unit vector at touch. A ray measures a noisy version. None of the three releases is forced to touch. Each evolving individual gets its own independently placed navigator, bearing and trajectory. Only the appearance of the last surface is heritable. The moving surfaces have programmed kinematics, no controller and no memory. The navigators use five [previously fitted hybrid networks](../results/navigation/policies/), fixed throughout selection. A fresh navigator develops for each test.

Each population starts with 32 randomly marked individuals. Each also has an independent, invisible unit-vector marker. Sample 32 parents with replacement within each population. An individual has reproductive weight .1 plus one for physical contact during its encounter. This is an imposed reproductive opportunity. No competition for metabolic stock is modeled here. Inherit both vectors from the sampled parent. Add independent Gaussian noise with standard deviation .045 to each component, then return each vector to unit length. The mutation law has no reference to the appearance of another surface.

For each of the five navigation fits use 32 independent populations and 128 generations. Assign each population a random reference marking. Use seed 137003 and the fit index to key the streams. Pair initial marks, parent quantiles, mutations, motion and sensory noise across the following conditions.

- **Stable.** The first two surfaces bear the population's reference marking in every generation. Both are beneficial.
- **Changing.** The first two are beneficial and look alike, but each population draws another random marking every generation.
- **Reset.** Use stable beneficial surfaces. When the third surface appears, erase all private neural state and the pending tactile and feedback channels of the navigator. Keep its physical position, velocity, fatigue and the launch geometry.
- **Harmful.** Both initial surfaces bear the reference marking and cause injury.
- **Neutral.** Sample parents uniformly with the same inheritance and mutation draws. No physical rollout is needed.

After selection use the newly born generation 128 before further contact. The primary measure is mean cosine similarity of its outward markings to the persistent reference, stable minus changing. Compute the mean over individuals, then populations, then five fits. Compare with the invisible marker and with reset, harmful and neutral control runs. Publish approach, contact, gain and injury measurements separately wherever the physical assay supplies them. Similarity could use a different metric in the navigator's learned representation.

## Transfer and interpretation

A novel surface can be physically similar to an earlier one yet distinguishable to the learner. Test the functional consequence on new lives. Put stable descendants and neutral descendants separately in the final encounter. Compare the chance of contact after two beneficial releases of the original reference and of a reference from the next population. Rotate the reference alone. Use the same fresh worlds for every origin. Also test erasure before the final encounter, a new navigator trained with another seed (next fit in ascending order, with wraparound) and a change to the speed of the approaching surfaces. Use four fresh lives per descendant for each condition and evaluation key 137021.

The primary functional prediction is a larger stable-minus-neutral contact advantage at the original marking than at the exchanged marking. Report each fit and descriptive 95% percentile intervals over 32,768 paired resamples of the five fit indices with seed 137039. Treat transfer as a test of these particular populations. It reuses the five observers, and the rotated observer comparison makes those rows interdependent.

Implementation detail recorded after selection started and before transfer. For the speed test, draw all three surface speeds uniformly from .110 to .145 per tick in place of .075 to .135. Measure expected approach at the first decision of the third release, along the initial bearing. The final contact measurement covers all 14 ticks.

This study can illustrate selection on observable traits mediated by another individual's private experience. The movement and reproductive rules are supplied. The navigator is trained offline and changes during life. Only the approaching population evolves, under whole-generation replacement. The test cannot establish an intent to deceive, mutual adaptation of both populations or persistence in a freely reproducing community.
