# Can a body foresee contact from images alone?

[Artificial Life](../README.md) · [Plan 51 in the research log](README.md#51--is-that-shape-coming-toward-me) · [Glossary of senses](../GLOSSARY.md#senses) · [Read the results](looming.md)

> Stand still and look at a shape. Is it approaching, retreating or about to pass? This eye measures light in a ring around the creature. We know the true paths and can compare scenes with exactly the same final view.

The [original hybrid](approach.md) could withdraw even when a harmful surface was moving away. A [later body](motion.md) could use a direct measurement of speed. Here the only observations before the forecast are panoramic images. Can the body tell when a surface is about to touch it? Can it predict where it will feel that contact and recognize the surface?

## What counts as experience

Put a stationary body of radius .085 at the origin. Draw five surfaces with independent uniform bearings, center distances from .28 to 1.55, radii from .075 to .15, headings across the full circle and speeds from .035 to .17. These are values at the last frame. The previous three frames are one tick apart with constant velocities. Leave out trajectories that already touched the skin during this interval. Surfaces can overlap and move independently. Each has a random six-band tactile signature with unit norm. Its appearance has independent Gaussian noise of standard deviation .035 per band, fixed within a clip.

Cast 64 rays around the whole circle with range 2.2 at each instant. The nearest visible surface supplies six measurements per bearing. Empty space reads zero. There are no boxes, segments, velocity or range channels, and no indication of which surface will make contact. Derive a seventh channel by taking the norm of the six readings in each pixel. No object index enters the network.

After the observation, keep the body still for five ticks. The first physical contact, if any, produces a reading of its tactile signature, which of the next five ticks it arrived in and the nearest of 64 skin ports to its bearing. These future measurements are the targets. Use a joint distribution over no contact or one of 320 time and port pairs. The experiment assigns no threat status. The model never receives a desired action or cue identity.

## Matched training

Use an encoder with circular convolutions over the panorama. All four frames enter as channels. The first three layers have 32 units per bearing. The fourth compresses to 16, with a decoder to reconstruct the four input images at that bearing. A linear head at each bearing forecasts future skin signals. Another predicts a tactile signature. Average those predicted signatures with weights given by the predicted bearing conditional on some contact. Each angle uses the same parameters.

Compare ordered images with a body receiving four copies of the final image during both training and testing. The latter reconstructs those copies. Use the same weight initialization, clips and optimization in each pair. Minimize joint negative log probability plus the mean squared Euclidean error of the predicted signature among actual contacts and half the mean squared reconstruction error per channel of the six-band images. Use Adam with 2,000 updates of 128 fresh clips. Start at .003, multiply by .3 after updates 1,250 and 1,750, and clip the gradient norm at two. Use the final weights of eight CPU fits, seeds 159011, 159017, 159029, 159037, 159049, 159061, 159071 and 159079.

Pilot seed 159001 used 500 updates without the intensity channel. Binary log loss on seed 159002 was .372 with the history and .459 with the last image. A direct approach in isolation at speed .10 with four ticks to contact yielded about .20 probability in the history model on seed 159003. Increasing to 2,000 updates gave .309 binary loss. Including the band norm as well gave .292. We used these pilots and inspections on seed 159004 to choose the longer schedule, intensity and timing of the paired probes. Exclude these seeds from the test.

## Tests

- **Independent clips.** Use 8,192 new examples in 32 batches of 256 from seed 159101. The primary outcome is binary log loss for any contact within five ticks. Subtract history loss from snapshot loss. Also measure joint loss, Brier score, hit fraction, predicted frequency, timing and direction errors conditional on a real hit, and tactile error. Inspect calibration by forecast decile. Repeat the history fit with copies of the last image or with the first three images reversed. Repeat both models at 96 rays and with a body of radius .125, changing one feature at a time. Neither model is retrained.
- **Same final image.** Use 4,096 triples with seed 159113. Each has the same background, excluding objects that will touch the body. Place one surface at contact distance plus speed times a delay of 3.25 to 4.85 ticks, drawing speeds uniformly from .055 to .15. It approaches head on, moves away or travels on a straight path that misses the body by .045 on a random side. The rays can be occluded. The other primary outcome is predicted probability on approach minus retreat for the history model, including occluded scenes. Check the difference is zero with the snapshot. Compare separately with near misses. Repeat in isolation, leaving all but this one surface out.
- **Identical histories.** Use 1,024 single surfaces from seed 159127. Compare radius .075, center distance .54 and inward speed .08 with the same scene scaled by two around an unchanged observer. The small surface touches after 4.75 ticks and the larger one after 5.28125. The first touch falls within the horizon only for the first. Both must produce identical image sequences and forecasts. This is a check on the limits of passive sensing.

Aggregate within each fit, then use 32,768 paired bootstrap draws over the eight training indices with seed 159151 for descriptive 95% intervals. Report all fits. This test concerns learning a sensor prediction across many clips. Steering, injury conditioning, internal regulation and learning within one life remain separate questions.
