# Can a learned dodge turn a near miss into an injury?

[Artificial Life](../README.md) · [Plan 57 in the research log](README.md#57--can-a-good-dodge-put-an-animal-in-harms-way) · [Glossary of experiments](../GLOSSARY.md#experiments) · [Read the results](passing.md)

> A dodge that works against a direct hit might steer an animal into the path of something that would have missed. We use the same familiar object and shift the line of approach a little to the left or right.

An organism that always moves to the same side can look skilled on a direct approach. On one passing path this habit helps, on its mirror the same movement may create a collision. The [earlier near miss](escape-design.md#matched-returns) used only one side of the approach line. Here we test both sides without changing the trained organism.

## What led to this test

In the first six sets of results for the earlier test, two four-image controllers avoided every return on a direct approach after injury. One of these, 161037, made contact on 97.66% of the one-sided near misses. The other, 161061, made contact on none. We tried the reflected trajectory with 128 new matched pairs and seed 165001. Both avoided all direct approaches. The first controller made contact on 126 of 128 passes on the original side and none on the reflected side. The second made contact on none and 128 respectively. Their initial mean transverse efforts on direct approach were +.811 and −.796.

Both fits were chosen because of their earlier results. Report them separately. Show all eight controller pairs, with the other six as a check on how far the effect extends. The previously viewed results and shared weights make this exploratory even with new test cases.

## Geometry and measurements

Use the same matched gain and injury histories as in the [moving eye experiment](escape-design.md), including the three previous images at forced rest and 14 free decisions. The incoming surface is at distance `d` in direction `u` at the first free decision. Rotate `u` counterclockwise by 90° to obtain `n`. Let velocity be `v (−sqrt(1 − (b/d)²) u + (b/d) n)`. The closest distance to the stationary center is `|b|`. The body and surface together span .20. The side is the sign of `b`. Neither the side nor the closest distance enters the neural controller.

Use speeds .075, .12 and .18 and set `d = .20 + 4v`, giving four ticks to direct interception at rest. For each speed use the direct path and both signs of .08, .14, .18, .22, .245, .26 and .32. At every offset verify the stationary physical outcome under swept contact and check that no contact could occur during the preview. Within a speed the current retinal image must be identical for all paths. Use independent angular orientations, tactile signatures and optical noise across 512 history pairs drawn with seed 165031. Keep these cases, angles and action draws shared across paths, controllers and training runs.

Measure contact after gain, after injury and the signed transverse component of the **expected first command** along `n`, in units of one propulsion step. Also save the first radial component and rest probability. A body can change its later actions while the surface is visible. The first command measures orientation at the moment that all current images match.

## Which side is dangerous?

Use 512 separate orientation pairs from seed 165019 to identify each fit's mean first transverse effort after injury on direct approach at .12. The sign predicts the side that will cause more injuries. Assign an exact zero to the positive side and report the continuous value for each fit. Fix this prediction across speeds.

**Main measurements** for the four-image actor at speed .12 and offset .245 after injury are the average contact rate across sides and the contact rate on the predicted side minus the rate on the opposite side. Report both for each training fit. Also report contact on direct approaches, the difference in first effort across mirrored paths, results from single-image actors with working memory and variation with speed and clearance. A successful stationary counterfactual makes each contact outside radius .20 a movement-induced collision. Weighting distances equally makes a diagnostic plot. It does not estimate the incidence of accidents in a natural population.

## What if the preview shows the other path?

At speed .12 and each signed nonzero offset, repeat the approach with the three initial frames taken from the opposite path. Both paths meet at the same position. At the first free decision and from then on the real path and subsequent sensory feedback apply. Only the pre-decision trajectory changes. Repeat with blank preview and with both private association pathways muted throughout the return. Compare contact, turning and the corresponding gain histories on the same cases. An effective response to perceived passing side should change when that evidence changes. The preview intervention also tests an abrupt change of velocity.

Report descriptive 95% intervals over the eight fits and the six excluding the two pilot actors, using 32,768 paired resamples with seed 165151. A persistent preference in one fit would not establish a species-wide preference or optimal evasion. Each fit has its own learned motor weights, image encoder and early experiences.

## Inspect the two opposite responses

[Actor 161037](https://26medias.github.io/artificial-life/inspect.html?record=passing-161037.json) · [Actor 161061](https://26medias.github.io/artificial-life/inspect.html?record=passing-161061.json) · [Recording script](../examples/record_passing.py)

The recordings show the first of eight matched pairs at a separate seed, 165173. Each fit saw the same training geometry for its first contact. The return is one of the .245 passes at speed .12. The two panels reflect the passing direction while sharing all motor draws and sensory noise. The first contact hurt the body in both panels.

1. Start at tick 14. Follow the moving surface for three ticks before the body can act.
2. Pause at tick 17. Compare a spectral band at bearing 59. All six bands match at all 64 bearings in the two panels. The predicted touch readings can differ because the previous images differ.
3. Advance to tick 23. The body with actor 161037 takes another injury on the positive path. Actor 161061 takes one on the negative path. The opposite branch of each trial avoids contact. In every branch staying still would have cleared the surface by .045 units.

Run `python -m examples.record_passing` to recreate both comparisons in `runs/passing-view/`. The two selected actors illustrate the failure that motivated the test.
