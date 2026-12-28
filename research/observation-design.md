# Can a change in supply teach a preference?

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
