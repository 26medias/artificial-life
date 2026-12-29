# Can a change in supply teach a preference?

[Artificial Life](../README.md) · [Plan 40 in the research log](README.md#40--can-you-learn-what-to-eat-before-your-first-meal) · [Glossary of learning](../GLOSSARY.md#learning) · [Read the results](observation.md)

> Imagine watching a stranger empty several bowls. You can see how much is left but have never tasted the food. What do you try first when the bowls have all been refilled and rearranged?

Two individuals share a local array of materials. One can eat first. The other senses the array but cannot sample it until the first has stopped. Can the second acquire a useful preference in the absence of any personal feedback? A successful observation could happen indirectly through changes in supply. The first consumer has no action for sending a message.

## What can either individual sense?

In each world, draw four independent six-channel surface markings with values uniform on [−1, 1]. Choose two to help and two to hurt at random. Hold these consequences fixed within a world. Randomly permute the ports independently on every tick for each body. Add independent Gaussian noise of standard deviation .05 to each spectral channel. Both bodies sense all sites and the outcome of their own last intake. Only the second body has a receptor for the amount of material remaining at each site. Neither sees identities, outcomes of another's choices, the clock, the other body's intake requests or the assignment of effects.

Each material starts with one unit. The habitat renews 40% of the shortfall before executing a request and successful intake removes .25 from the chosen site. Both positive and negative contacts remove exactly the same amount. There is always enough stock. The first body can eat on ticks 0 to 7. On tick 8 both bodies can observe and neither can eat. Supply returns to one everywhere before tick 9. The second body then gets four consecutive opportunities. Individuals request a site every tick. A closed intake gives no feedback and changes no stock. The externally specified opening times and common array are experimental assumptions.

## What could change within a life?

The first consumer uses the previously [trained hybrid](adaptation.md) with fit 401. It has never been trained to influence a second body. It learns privately which markings to sample. All its parameters are fixed during this experiment.

Train three second consumers on their own signed intake. Use an actor and critic, entropy regularization and a prediction loss on their own sampled effects. Include no reward for copying, choice agreement, observation or the first body's success. All controllers consume the same measurements.

1. **Field memory.** A local encoder and decoder learn the appearance of each site. A finite private matrix can associate that appearance with a learned vector. The same network decides how much to write from every site. Retrieval occurs before the current writes and augments the inputs to the hybrid policy. Include an auxiliary reconstruction loss on the sensory measurements.
2. **Hybrid.** The existing recurrent site policy has working memory, associations and plasticity from its own requests, plus a neural regulator with separate decay.
3. **Recurrent.** Use an ordinary recurrent policy close in trainable parameter count to the hybrid. Report private state and trainable parameters separately.

Use pilot seed 143003 to check learning and execution. Exclude it from the estimates. Use seeds 143011, 143021, 143039, 143053, 143069 and 143081, with the same schedule and sampling draws across methods. Report the final weights. Record any changes to the fitting plan before the main runs.

## Main test and alternatives

The primary outcome is the probability the field memory policy assigns to beneficial material on **the second body's first actual intake**. At that decision, stock is full, the positions are freshly randomized and the body has never received any intake feedback. Average across worlds before contrasting policies. Compare with an otherwise identical run in which the second body sees full stock on every observation before the first opportunity. Its actual stock channel works normally from the first opportunity onward. Chance is 50%. Use fit-specific held-out worlds, 4,096 per fit, and descriptive 95% percentile intervals from 32,768 paired resamples of the six fits with seed 143137.

Report sampled success, subsequent choices and first consumer performance. Reverse the consequences for the first consumer only. Keep the same markings, opening times, sensory noise and the second body's consequences. Test a consumer making random requests and a consumer trained separately with a different seed. Show how much information is present in only the last visible stock pattern. Clear all private state before the first opportunity. For the field memory policy, exchange the private matrix and the rest of the state separately between worlds with the two opposite histories.

Test six materials and a longer wait with full stock. Loss of a preference here would limit transfer. Even a positive result establishes only that a trained policy used an indirect consequence of another body’s activity. It cannot show that a body identified an individual, intended to teach, inferred another's mental state or sustained a tradition across generations.

## Fitting plan after the pilot

The engineering run with seed 143003 used 900 updates on batches of 512 fresh lives. Mean first-meal probabilities in the last 100 training batches were 99.85%, 99.33% and 98.35% for field, hybrid and recurrent policies respectively. The first consumer also became highly predictable by its third meal. Keep the same training budget for the main comparison and avoid attributing high performance to a particular architecture solely on this task.

Use Adam with learning rate .003, gradient norm limit 1, discount .97, trace .90, critic weight .25 and entropy weight .008. The personal forecast loss has weight .3 and the field reconstruction term .08. The first consumer uses sampled actions. Score each visitor with a fresh set of 4,096 worlds keyed by 143101 plus the fit index. Use fit 409 as the alternate resident, and 16 extra ticks for the longer wait.

Add one simple, **programmed** comparison after the pilot. On the last frame with a depleted store, record the observed spectrum at the site with the least supply. On the visitor's first meal choose the closest spectrum by squared distance. This tests whether the final visible trace alone can suffice. Compare the fitted observers with only that last supply frame available, and with the supply receptor intact until that frame but blanked on that frame. Keep sensory noise, order and stock matched across policies.

## Exploratory follow-up after the main measurements

The field memory fits lost nearly all of their advantage across 16 extra observations and corrected misleading preferences more slowly than the two comparison models. Test two explanations using the same held-out worlds and parameters.

1. Does information disappear through passive decay, further writes or changes elsewhere? Reuse the long wait and intervene **after** the final depleted image. At 0, 1, 2, 4, 8 and 16 extra ticks query the same first-meal image from a copy of the current state. Compare normal updates, decay without new writes, a held matrix and restoring just the original matrix after normal updates. Measure the norm and direction of the matrix separately.
2. Is the field matrix still needed for the persistent wrong choices? Allow the first decision to happen unchanged under both ordinary and reversed histories. After that meal, zero the field matrix once, or before every remaining choice. Both branches keep the initial choice and its bodily consequences. Separately suppress just the visitor's own feedback from then on. Record all four actual choices.

These are interventions chosen after seeing the main results. Reproduce the original probabilities and first choices against the archives as a condition for interpreting the comparisons. A channel replacement can create combinations outside the training distribution.
