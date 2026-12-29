# Can smell retrieve a memory formed through sight?

[Artificial Life](../README.md) · [Plan 58 in the research log](README.md#58--can-a-smell-bring-back-a-visual-memory) · [Glossary of senses](../GLOSSARY.md#senses) · [Read the results](coincidence.md)

> Light and odor can come from the same material. A creature stores a meal or injury under what the material looked like. Can a blend of smells point it to the right experience when it can no longer see?

A stationary organism first sees two materials. One gives a gain on contact, the other an injury. Later the surroundings change. Can the body predict the outcome from smell alone? During earlier training the two senses shared a clock. No teacher identified corresponding objects or supplied the outcome of any contact.

[Physical scene](../alife/habitats/trails.py) · [Encoders](../alife/neural/coincidence.py) · [Training](../alife/experiments/coincidence.py) · [Private recall](../alife/experiments/evaluate_coincidence.py)

## A common physical cause

Use five independently moving surfaces in a periodic square of side eight. Use the [optical scene](looming-design.md) with four images, 64 bearings, radius .085 and six bands per bearing. A surface has a random unit vector in six dimensions. The light it reflects has independent noise of standard deviation .035 per band. Every surface also releases one unit per tick of a mixture of nine compounds. Project the physical vector onto the first six nonconstant orthonormal cosine modes over nine channels. Multiply by 2.5 and apply softmax. The resulting nonnegative proportions sum to one. The encoders have no direct access to this relation.

At each of eight points on the rim, read the mixture of all releases aged one to eight ticks. A release stays behind as the source moves. Use [isotropic Gaussian pulses](../alife/spatial/transport.py) with diffusivity .025, exponential loss rate .28 and a cutoff of four standard deviations. Exclude surfaces whose paths already hit the body during the history. Ambient flow is zero in training. The response is `log(1 + 8 × concentration)` for each compound. No object list, pose, contact, outcome or absolute time enters the encoders.

## Train before any association

Each encoder maps the four frames at each receptor to 16 features. A decoder reconstructs that receptor's history. A learned scalar per site gives attention weights by softmax. A separate projection maps the weighted average to a unit vector with 12 components. All sites of one sense share parameters. The pooling discards the absolute direction of a response. The two encoders have separate parameters and different input widths.

Use batches of 128 independent scenes. Match a key from one sense to the other sense's key from the same scene by cosine score with temperature .1. Average cross entropy in the two directions. Add .5 times the sum of each sense's mean squared reconstruction error divided by the mean square of its input. In the control, shift one set of keys by one row in the batch for matching, keeping every measurement, initialization and reconstruction target unchanged. The control may learn to return almost constant keys.

Train 1,600 updates with Adam at .002 and gradient norm limit 2. Use the final update for each of eight pairs with seeds 166011, 166017, 166029, 166037, 166049, 166061, 166071 and 166079. New scenes arrive every update. Do not update the encoders during private recall.

## Two private contacts

Use 4,096 new individuals per fit, in 32 batches of 128 from seed 166031. Each receives two new material signatures. Give one a positive effect and the other a negative effect by a fair independent coin per individual. In two independent encounters one surface of radius .115 approaches on a random bearing at a speed chosen uniformly from .075 to .125. It will touch the resting body halfway through the next tick. The rest of the surfaces can occlude or emit but cannot hit first. Each encounter starts with its own recent emissions. Only the two stored memories persist between encounters.

At contact store the preceding four-frame visual key and the experienced effect in [two episodic slots](../alife/neural/memory.py). The other sense is unavailable to that writer. For each material separately branch the same memory into a probe. Present a fresh approach that would hit halfway through the third tick. The probes of the two materials have exactly the same geometry, background, sensory noise and timing. They differ in one material. Pass only the chemical array to the reader. No feedback follows either probe.

The fixed reader gives each record a weight `exp(8 × (cosine − 1))`. Sum the weighted effects and divide by .1 plus the sum of weights. A blank memory returns zero. The prediction is the sign of this value. Score zero as half correct. Also measure the mean output multiplied by the actual sign, the sum of weights divided by the same denominator, and the product of the two correctness scores for each individual. This last measure tests whether both responses change appropriately when the material changes within a fixed scene.

**Primary comparison.** Difference in accuracy between synchronized and shuffled training for a memory written from light and read from odor. Report the actual levels, signed evidence and all training pairs. Estimate descriptive 95% intervals by 32,768 paired resamples of the eight training seeds with seed 166151. The sensory scenes are shared across fits.

## Other tests

- Exchange the writing and reading senses. Test each sense alone throughout.
- Leave only the returning surface, or increase the scene to ten candidate surfaces. In another test apply a current of speed .09 in a random direction.
- Probe a half tick before contact or four and a half ticks before it.
- Keep the two memories but change the receiving body to radius .05, 32 rays and three chemical sites.
- Replace both returning materials with independent new signatures. Also remove the returning surface completely while keeping the paired background. Identical probes of the same memory with opposite correct signs must average exactly 50%.

This is a test of using co-occurrence to align two senses under a stable material law. The body receives an explicit store, paired experience and a fixed recall computation. It has no action policy in this test. Recall accuracy alone cannot show that movement, survival or the ability to infer the law inside a single lifetime improves.

## Pilot

A CPU execution check used four updates of 12 scenes, seed 166000. A separate pilot used seed 166001 for 500 updates and 512 test individuals at 166003. Memory from light read by odor was correct 71.58% of the time, versus 47.17% with shuffled training. Removing other surfaces during the return gave 89.36% for the synchronized encoders. Replacing both returning signatures with unrelated materials gave 48.14%. The pilot used the same test structure and different weights and scenes. It is excluded from the estimates.

## Follow-up controls after seeing the main results

The synchronized light-to-odor result was 72.8%. The shuffled control scored 44.7%, below the 50% expected from a fair guess, and gave a signed output close to zero. A one-row shift puts the actual corresponding scene among the negative candidates. This could make the control actively misleading. Measure two other comparisons on fresh individuals from seed 166043 and report them separately.

1. Retrain from the same seeds with each entire batch of odors from an independent set of worlds. No alternative in the matching loss then belongs to the same physical scene as the light. Keep the matched model from the main run as the comparison.
2. In the matched model independently give each of the 12 odor key components a random sign with equal probability per individual. Keep those signs fixed for writing and reading. This preserves every odor-to-odor inner product and all light keys. Verify equality of the two single-sense results. It changes the relationship between the senses while retaining a trained code for each.

Use the original test structure. Report uncertainty over fitted pairs and separately check variation from sampling a fresh set of sensory scenes. These are exploratory controls motivated by the first comparison.
