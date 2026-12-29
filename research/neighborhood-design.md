# Can an observer connect events on different parts of its eye?

[Artificial Life](../README.md) · [Plan 103 in the research log](README.md#103--can-an-eye-connect-a-meal-with-an-injury-a-little-to-the-side) · [Glossary of senses](../GLOSSARY.md#senses) · [Read the results](neighborhood.md)

> A neighbor and the meal it swallows might fall on adjacent parts of a watching creature’s eye. The watcher would have to connect something it saw in one direction with a change in appearance it saw in another.

The [first observer](witness-design.md) could associate a material with the body it later saw on the same bearing. In eleven follow-up fits with matched training, the difference in opening probability was 93.80 percentage points. Shifting the path by .18 units reduced the difference to 7.50. What if the material **never covers any part of the other body** in the observer's images? Can a small receptive field help?

## Separate the images while keeping physical contact

Keep the stationary circular eye, passive feeders, random coatings, new materials, unrelated surfaces and noisy six-band readings. Shift each incoming disc perpendicularly to its direction of travel by .22 units. Choose each sign independently. The disc still enters the feeder during the second movement. At the end of that movement the centers would be .234 units apart, within the summed radii of .245.

At a radial position `r`, the gap between the two apparent centers is `atan(.22/r)`. Their angular half-widths are `asin(.14/1.15)` and `asin(.105/sqrt(r² + .22²))`. Even at `r = .87` the gap exceeds the sum. Check both observed positions before fitting. No single bearing can see the incoming material and then the damaged coating it preceded. Each feeder is visible before and after contact. The observer still has no direct measurements of other bodies or their integrity.

## One change at the writer

Train two networks with exactly the same trainable parameters, initialization, paired histories, motor draws and objective. A small neural network proposes a value and a write strength from an earlier optical code and a current one. A decaying private matrix is queried by the current appearance before the next write. It starts empty.

- **Point.** Use the current code on that same bearing, as in the first study.
- **Neighborhood.** Use the mean of current codes from that bearing and its four immediate neighbors on each side, wrapping around the ring of 64 rays. Keep the earlier key, reconstruction, memory readout and motor on individual bearings. The field spans about 45 degrees between its outermost bearings. No input specifies a direction in which to find the relevant change.

The point writer processes every bearing separately and aggregates writes without reference to their order. The neighborhood supplies a notion of spatial proximity. It cannot select an object by identity. It can blur the very contrast the body needs. We want to measure the effect of this particular operation, including its effect on learning.

Use 247101 for development. Train with the offset fixed at .22 and randomized signs. Each of 1,500 batches has 128 fresh scenes and their counterparts with reversed physical consequence, for 256 individuals. Use the [same optimizer and loss](../alife/learning/witness.py) on each chosen action and resulting personal outcome as before. The network can see only one life at a time. The pairing is supplied at training. A result here would leave open whether similar behavior develops under independent sampling.

## Tests before replication

On fresh scenes show the same offer to copies of each individual, varying which material hurt its recipient. The primary measure is the **difference between writers** in the gap between the two opening probabilities. Use the .22 separation and 64 rays. Keep 2,048 new pairs per fit in eight batches and show all outcomes, including any controller that always opens or always refuses. Provide tests that distinguish a learned dependence on local geometry from a response to the overall change in brightness.

- Feed exactly the same image sequence to both memories with the order of the bearings changed. At receptor `i` present the reading of `13i mod 64` at every step. This permutation preserves the entire history at each original bearing, but distributes most neighboring readings around the circle. The point computation should be invariant apart from floating-point arithmetic.
- Hide, invert or rotate the visible response. Change only the earlier materials. Erase or exchange the private matrix before the probe.
- Vary the delay and the resolution of the eye. With a different number of rays, preserve the same approximate angular span. Separately test a .18 shift and the original aligned arrangement, with no further training.

Document the development result and fix the remaining comparisons before starting eleven fresh pairs. The observer can exploit the way materials and coatings are arranged. This task tests a relation in space and time. It does not require understanding what another organism feels.

## Development

In [2,048 pairs of new scenes](../results/neighborhood/evaluation/247101.json.gz) the [point writer](../results/neighborhood/policies/point/247101.json.gz) opened with a probability near 50% in both conditions. The mean absolute difference within a pair was .00000024. With the [neighborhood](../results/neighborhood/policies/local/247101.json.gz) it opened with probability **83.68%** after an intact recipient and **31.47%** after a damaged one. That gives a difference of 52.21 percentage points and a sampled net gain of .2615 per offer. Training used paired outcomes in both cases.

Scrambling the bearings reduced the gap for the neighborhood to **−9.48 points**. The largest change in an individual point writer probability was about .00000006. Hiding the change or clearing the matrix removed discrimination for both. The neighborhood retained a gap of 49.16 points with the approach paths aligned. One success cannot establish how often this happens. We have already seen other systems where development was unusually favorable.

## Fixed follow-up

Train both writers from each of 247102–247112 without changing the settings. Exclude development from the estimates. Keep every fit. For each controller first average the intact minus damaged probability over the 2,048 fresh pairs. The primary measure is **neighborhood minus point** on that score at .22 separation, averaged equally over the eleven matched starts. Give descriptive pointwise 95% intervals from 32,768 resamples of whole starts using seed 248201.

Keep all interventions above as secondary measurements. Report opening rates, sampled net gain, how often the direction holds across starts, the change in the gap when bearings are scrambled and the largest absolute change in a point writer prediction. Use the same eyes and motor draws for the two controllers. Keep all conclusions conditional on matched training and this scene. The experiment does not test transfer to arbitrary spatial layouts or spontaneous learning in an independently sampled population.

[Training](../alife/experiments/neighborhood.py) · [Optical memory](../alife/neural/transitions.py) · [Tests](../alife/experiments/evaluate_neighborhood.py)

## An exploratory check after the eleven follow-ups

Scrambling the eye reversed the average gap in every follow-up. We chose this check after seeing that result. The scramble preserves the history of each individual ray, but it is not a random arrangement. In the order `13i mod 64`, four neighbors on either side correspond to offsets ±12, ±13, ±25 and ±26 in the original ring. Some of these bearings can see the **other** recipient. A structured change could be more misleading than losing a cue altogether.

Keep all original results. With the eleven fitted neighborhood controllers, include development separately as before. Use the same 2,048 pairs and motor draws per fit and the ordinary 64-ray optical input. Rotate only the region from which each earlier code receives current context. Keep queries, encoder, motor, sensor order and all weights fixed. Supply the mean of the same nine consecutive current codes at offsets 0, ±4, ±8, ±12, ±16, ±20, ±24, ±28 and 32 rays around the eye. A displacement of 16 rays is a quarter turn and 32 rays a half turn. This tests a change of connections inside the brain. The locations, aperture and physical consequences stay fixed.

Require that offset zero exactly reproduces the earlier visible predictions. Use the ordered differences for both signs before averaging the gap over equal magnitudes. If the body associates the incoming material with the response that follows near the sampled location, the gap should shrink near a quarter turn. At a half turn a field can link it to the other recipient and the sign may reverse. Use pointwise intervals over the same eleven fitted blocks with seed 248202. This is a test of geometry in the fitted computation. It does not by itself diagnose how a particular shuffled example failed.
