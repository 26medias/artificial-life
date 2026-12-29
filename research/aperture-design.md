# Can an organism learn when and where to take a second look?

[Artificial Life](../README.md) · [Plan 52 in the research log](README.md#52--can-an-eye-learn-where-to-take-a-second-look) · [Glossary of senses](../GLOSSARY.md#senses) · [Read the results](aperture.md)

> Hold a finger in front of a distant tree and move your head sideways. The finger appears to shift more. The simulated eye can choose a new viewpoint to help tell which of two similar-looking approaches will end in a collision.

[Four images](looming.md) can predict many contacts. The scale experiment showed that a small surface arriving just before the deadline and a larger one arriving just after it can still produce identical images. Moving one receptor may help. Does the body learn which view to buy when it pays for moving that receptor?

## What the body can do

Keep the previous stationary body, radius .085, panoramic eye with 64 rays and four frames, and skin with five future ticks of readings. Immediately after its fourth image the organism can use that image again for free or take one more image from inside the skin at distance .08 along one of eight evenly spaced bearings. The world does not advance during the measurement. The fixed body and the upcoming contacts are identical under all nine choices. This is a model of a movable receptor. There is no locomotion in this study.

The sensor reports six bands and their norm. Two extra channels per bearing measure the radial and tangential projections of receptor displacement in units of .08. They read zero at the center. There is no location, depth, velocity, object index or indicator of what the other views could have revealed. Compare the same forecast network before and after sampling. It sees the newly measured pixels only after the decision.

## Two distributions of experience

Train one network entirely on the [ordinary distribution](looming-design.md#what-counts-as-experience). Train another on two thirds ordinary scenes and one third close calls, taking the latter every third update starting with update zero. Half of these close-call updates have four background surfaces that cannot touch the body over the horizon, alternating with no background, starting with the former.

In a close call, choose a uniform bearing, a radius `r` between .052 and .080, distance `d` between .35 and .61, and clearance `c` between .55 and .95 times the observer radius. Use a direct inward speed of `(d − r − c) / 5`. With probability one half multiply radius, distance and speed by two. All six-band textures and optical noise follow the ordinary law. The smaller surface touches within five ticks and the larger one arrives later. Training uses actual subsequent contact in every case. It never receives the scale, a label for this class of scene or an instruction to look sideways. This distribution is deliberately enriched with situations where viewpoint can matter.

Two exploratory runs used seeds 160001 and 160004. On 1,024 ordinary clips with seed 160002, the first eye gave binary losses .272 with no shift and .259 with a fixed shift. The enriched eye gave .304 and .279. On the original identical histories with fresh bearings and colors from seed 160003, a fixed shift gave the smaller surface a higher probability on 49% and 64% of pairs. An investigator placing the aperture closest to perpendicular to the actual surface bearing gave 72% and 90%. These checks motivated the two distributions, the test of direction, the decision cost and the comparison on unrelated scenes. The pilot used true surface positions for this particular diagnostic. None of these seeds enters the main test.

## Training the two modules

Use seeds 160011, 160017, 160029, 160037, 160049, 160061, 160071 and 160079. For each seed both distributions start from identical weights and share ordinary scenes where they coincide.

1. Train the [temporal encoder](../alife/neural/looming.py) with five images of nine channels, six skin channels and the same convolution widths, head, loss and decoder as before. The decoder reconstructs all nine channels. On each sample choose the center with probability one third and each displacement with probability one twelfth. Use Adam for 3,000 updates of 128 clips, rate .003 times .3 after 1,850 and 2,650 updates and gradient norm limit two.
2. Freeze this eye. Use 2,000 new batches of 128 scenes with the corresponding distribution. On every scene record the binary log loss for the center forecast and for one uniformly sampled displacement. The target for the sampled action is the decrease in log loss. Use squared error. A small shared network can inspect only the pre-movement latent image, the current contact logits and the geometry of its possible actions. Fit with Adam at .003 times .3 after 1,300 and 1,800 updates with gradient norm limit two. No visual forecast is recomputed using a different learned eye. The controller learns across clips. No learning occurs on the evaluation scenes.

Use the final weights. At decision time estimate the improvement of each of eight moves, subtract the price from each and maximize against a value of zero for staying at the center. Charge .03 units of log loss per displacement. This criterion pays directly for prediction. It does not establish curiosity, the value of sight for escaping injury, or self-directed exploration without a prediction objective.

## Holdout comparisons

- **Ordinary scenes.** Use 8,192 clips with seed 160101. Test the same decisions with and without an additional view. Report binary loss, movement frequency, expected loss plus price, calibration in the mean, and Brier score.
- **Close calls.** Use 4,096 new scale pairs without backgrounds with seed 160113. Verify that all four central images and both pre-movement decisions are identical within each pair. Check both physical outcomes. Measure how often the extra views differ, how often the probability is higher on the surface that touches, and the difference in forecasts. Repeat with the same backgrounds enabled. Occlusion can then break the identity at the center. Also test transfer to the [fixed pair](looming-design.md#tests) with 2,048 new samples from seed 160127.
- **Decision quality.** Use a fixed mixture of two thirds ordinary and one sixth of each type of close call, with equal weight on the two scales. Compare the learned action against staying at center, always moving to a uniformly random bearing, and applying the same batch of choices to different scenes. The latter control uses a permutation of actions within each 256-scene batch, keeping the price exactly equal. Also keep each decision to move fixed but randomize the direction. Compute the uniform controls by averaging all eight displacements after the networks are frozen. Include an intervention reversing the sign of reported displacement while holding the chosen images fixed.
- **Cost.** Recompute decisions at prices 0, .01, .06 and .12 without retraining. Compare the learned rule against both fixed options at every price.

The primary comparisons for the enriched network are reduction in priced loss relative to each fixed option on the stated mixture and improvement in strict ranking on clear pairs relative to a random displacement. Report both networks and all fits. Use 32,768 paired resamples of the eight training indices with seed 160151 and descriptive 95% intervals. Treat repeated views and worlds as measurements within a fit. A failure on the ordinary distribution remains relevant even if the enriched mixture favors the trained action.
