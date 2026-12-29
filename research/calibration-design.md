# Can an individual learn the link between its own senses?

[Artificial Life](../README.md) · [Plan 60 in the research log](README.md#60--can-each-animal-learn-how-its-own-nose-is-wired) · [Glossary of learning](../GLOSSARY.md#learning) · [Read the results](rewiring.md)

> Imagine every newborn’s nose wired in a different order. The only hint about what an odor belongs to is which sights and smells arrive together. Each individual has to learn its own connections.

[Private learning rule](../alife/neural/pairing.py) · [Example](../FRAMEWORK.md#learn-a-sensory-association-inside-one-life) · [Scene geometry](coincidence-design.md)

The earlier [sensory encoders](coincidence.md) learned a correspondence across thousands of scenes before the organism began its life. Now give each body a different random order of the nine chemical receptor channels. Can it learn a useful correspondence from its own observations? Does it have to recalibrate if those connections change?

## Experience without consequences

Start with 54 zero synapses linking nine odor readings to six visual readings. The [stationary observer](../alife/habitats/trails.py) samples a sequence of independent four-frame scenes. All five surface slots contribute to the physical scene, subject to the same occlusion, trajectory exclusions and concentration limits as before. Every scene has fresh materials. The two arrays measure the same place and time. The body gets no effect, identity, position, order key or reward. No optimization across lives takes place.

Pool the measurements within each array over all sites and frames. Subtract the mean across the nine pooled chemical channels to remove their common level. Normalize each vector to unit length with a floor of .000001. These summaries and the linear prediction rule are designed. The mapping is acquired.

Let `y` denote the odor vector and `x` the light vector. Using row vectors, update `W` by adding `rate × outer(y, x − yW)` once per scene. Skip a pair if either vector is zero. Compare rates .1 and .5. The prediction for a new smell is the normalized vector `yW`. The order of the chemical channels is constant for the first 64 scenes.

## A test that cannot teach the association

At each measurement, fork the private weights and give the test copy two new visual experiences. For one contact the body gains a unit, for the other it loses a unit, in random order. Write each visual vector and the effect to a fresh two-entry episodic memory. Test both materials three ticks before contact in fresh surroundings using only smell. Read the two stored effects at the predicted visual key. Use cosine similarity with scale eight and no recency penalty, as in the earlier [paired probes](coincidence-design.md). Each query starts with the same records and cannot alter them. None of these experiences reach the next update.

Use the same test pair and external probes at every checkpoint of a life. Score the fraction of correct effect signs with ties worth half, the mean recalled effect multiplied by its true sign, match strength and the product of the two sign scores. A blank projection gives a tie. Also measure direct visual recall.

## Comparisons

1. **Primary** — Compare paired learning at rate .1 after 64 scenes against the same update with the two odor vectors in each consecutive pair of scenes exchanged. Every complete pair uses the same observations in both conditions. Also measure learning after 0, 2, 4, 8, 16 and 32 scenes. Repeat at rate .5.
2. **Rewiring** — After scene 64, draw a new chemical channel order per individual. Apply it to observations and probes. Measure immediately, then after another 2, 4, 8, 16, 32 and 64 paired scenes. Use the same starting map and physical scenes with the original wiring as a control. Compare both rates. There is no notification or reset.
3. **Transplant** — After 64 scenes at rate .1, give the test copy another body's projection from the preceding row in its batch, wrapping once. Repeat after the experimenter reorders the rows of the donor matrix to match the recipient's wiring. This second control has privileged access to wiring and cannot represent an unaided learner.
4. **Transfer** — Test paired and time-swapped projections after 64 scenes at rate .1 with the [earlier variations](../alife/experiments/evaluate_coincidence.py) in body size, surface count, flow and distance. Include unrelated return materials and a missing surface as controls.

Use 8,192 lives in 64 batches of 128 with seed 168031. Resample whole batches 32,768 times using seed 168151, preserving the matched arms, tests, checkpoints and donor pairs. Give descriptive pointwise 95% intervals. There are no shared fitted parameters. The emission law remains fixed, all bodies get the same pooling convention and the scenes are independent episodes. The study tests private association and recalibration. It cannot establish the emergence of a sensory organ, learning in continuous motion or fitness consequences.

## Pilot

A preliminary CPU sample of 512 bodies with seed 168001 compared a simple sum of outer products and update rates .01, .1, .5 and 1. After 64 scenes the .1 rule gave 67.8% correct against 49.7% with the consecutive odors swapped. The .5 rule gave 68.3%. Direct visual recall was 80.5%. The pilot used a single channel order per individual throughout. It is excluded from the main experiment.
