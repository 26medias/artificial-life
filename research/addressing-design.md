# Can memory take over when internal regulation is unavailable?

[Artificial Life](../README.md) · [Plan 23 in the research log](README.md#23--why-might-a-creature-mistake-a-stranger-for-a-familiar-visitor) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory) · [Read the results](addressing.md)

> Two unfamiliar surfaces may leave similar patterns in a creature’s brain. A memory meant for one can overwrite a lesson about the other. Here we can follow exactly which record each encounter changes.

In a [pilot for the internal signal experiment](appraisal-design.md), a controller with constant concentrations still tended to refuse an unfamiliar material after an injury. The four-entry associative store is its only path from the past to action. Its retrieval strength averaged about .53 on novel images after one experience, compared with .005 in a pilot that could adjust its concentrations. A store meant to distinguish contacts might provide a second way to estimate the general prospects of an encounter.

One of the main training seeds (108007) has since been inspected in the [spatial transfer](foraging-design.md). Its fixed controller performed poorly there relative to the regulated versions. The regularity of physical sites might make it costly to treat unrelated marks alike. Use that seed for implementation checks and report its results separately. Use the seven other prespecified appraisal seeds for the main comparisons. No additional fits or exclusions.

## Change the address of a memory

The intake controller embeds each six-dimensional local reading in ten dimensions. It uses the embedding to score the site and, after opening, to regulate later concentrations. It also uses its direction as a key for storing and retrieving the consequence.

Allow the memory to use a separate sensory transformation. Keep **the original embedding for every other direct path**. The memory still changes the action, and the familiarity of the chosen site still reaches the regulator on the next tick. Keep these downstream effects. Every transformation receives only the original receptor measurements.

Use three hosts per seed, fixed, grounded and latent. Use each host's original encoder and transplant the memory encoder from each of the other two matched controllers. This gives a 3 × 3 table. Also try subtracting the encoding of zero input before normalization in the host's own memory, and using the six unmodified readings padded by four zeros. Use a copy of the host's encoder as a control. Verify that it reproduces the ordinary decisions and all the measured signals. Changing the stored and query keys in the same way preserves an exact match when an identical nonzero cue returns.

## Predicted effects

1. A fixed controller's embedding will yield greater retrieval strength on an independent new surface than a grounded controller's embedding. Measure this after one forced contact. Also report the probability that the second key is similar enough to overwrite the first, using the actual .88 cosine threshold.
2. Giving a fixed host the matched grounded controller's memory encoder will reduce its difference in opening probability after benefit versus injury on a truly new mark. It should preserve that difference for the exact same mark. The controller must have no effect of contact history without retrieval.
3. In the fixed host, using its own encoder instead of a grounded encoder will improve net benefit per decision for a stream of new marks whose consequences depend on a persistent hidden regime. An apparent advantage should diminish when the regime is redrawn independently each tick. Report the difference between those two effects.

Use 4,096 paired probes with one site. After a forced contact, compare an exact repeat, a second noisy reading of the same surface, and an independent surface. Each probe has paired benefit and injury histories. Use probe seed 112007. Draw signals uniformly on [−1, 1] and add independent Gaussian noise of standard deviation .025 except for the exact repeat, which copies the complete first reading. Include a blocked-retrieval test. Test whether any difference in action is caused by the assigned memory keys, without changing the presentation of the first site or the policy weights.

For voluntary intake, use 2,048 new lives per condition, 32 decisions with the usual policy draws. Use a single fresh site and a hidden regime that switches with probability .075 per step. Compare with switch probability .5 on the same random stream (seed 112019). Include the original two-site stream, replacement probability .60, and a permanent two-site stream on matching draws (seed 112039). Keep all signs and choices. Show the cost of suppressing recall. For a transfer diagnostic, run the nine host and donor combinations on the ordinary 2D walker with 256 new worlds (112043) and its usual limited renewal. The walking brain can reacquire past surfaces and move. It receives no cell identities or position inputs.

Report each of the seven paired differences, means, and descriptive 95% percentile intervals from 32,768 resamples of paired training seeds (112057). The unit is the training seed. The same test worlds occur under every network. A transplant addresses the function of already trained encodings. It does not identify which training gradients created them or whether a network could adapt to the transplant with retraining.
