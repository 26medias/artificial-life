# Can a preference outlast the only individual that received feedback?

[Artificial Life](../README.md) · [Plan 41 in the research log](README.md#41--how-far-can-a-food-preference-travel) · [Glossary of learning](../GLOSSARY.md#learning) · [Read the results](chains.md)

> One animal chooses what to eat while another watches the supplies change. The observer then takes its place and a new observer arrives. Only the very first animal feels the effects of the meals. How could we tell whether a preference still carries useful information?

An [observer can acquire a useful preference](observation.md) through the visible depletion of a shared store. What information can reach another individual after **16 transfers** if taste is no longer informative?

## Make two histories of each world

Use four materials with fresh random six-channel signatures. Draw two to help an initial consumer. Make a paired world where only its consequences reverse. This consumer uses the same earlier [private learning policy](adaptation.md), fit 401. Hold the appearances, independent sensory noise, permutations of sites and action sampling quantiles equal across the two worlds.

The founder eats eight meals. During these eight ticks and one last tick with both intakes closed, a new individual observes all four stores. It has no personal feedback. After this last observation, renew every store to full and remove the founder. The individual that was watching can now consume for eight ticks while a **new** observer watches, and so on. Every new observer starts with empty private state. A continuing individual retains its own complete state when its intake opens. There is no reproduction, parameter change or transfer of private state from an older individual to a new one.

Every meal after the founder removes exactly the same amount of material as before but has **zero** effect on its consumer's own benefit and injury receptors. There is no reward, score or correction supplied to these individuals. They keep seeing the changing supply, including depletion caused by their own earlier intake. No individual can observe requests, see hidden effects or sense a name. The only shared measurement that can differ between the paired worlds is how much of each material remains. The geometry, renewal, private requests and opening times follow the [previous arrangement](observation-design.md).

## Test information passing between individuals

For the primary comparison, every individual after the founder uses the same frozen field memory policy, which has never trained on chains. Test all six fits, each in 2,048 pairs of new worlds keyed by 145019 plus the fit index. Report the probability that the individual at transfer 16 chooses a material that helped its **own founder**, on its first meal. Average over paired worlds and both founders within each fit. Compare with the result after breaking transfer five as described below. Use descriptive 95% percentile intervals from 32,768 paired bootstrap samples of the six fits with seed 145043. The materials have no consequences for later bodies. A score here measures transmission, never health or fitness.

Two outcomes answer different questions.

- **Preference.** Does the first choice still favor the two materials that helped the founder? The outcomes for the opposite founders are complementary for any single choice, so a history-independent policy has a paired expectation of exactly 50%.
- **Dependence.** Did the two individuals take different sequences of materials in the eight opportunities? The initial experience could still affect later activity even if preference had disappeared. Once a pair produces identical sequences, all later observers must have identical histories and make identical choices under the paired random draws. Verify this property for every pair.

Record agreement between the current first and the predecessor's last choice as a description of local behavior. It could be high even after information about the founder is lost.

## Controls and transfer

1. **Broken chain.** Only the fifth new observer sees every store as full before its intake opens. The other individual in that block continues consuming with all its readings intact. The first four transfers must remain unchanged. From the fifth onward, paired actions must coincide and the preference score must be 50%.
2. **Own depletion hidden.** Leave the passive observation period intact for every new individual. Once its intake opens, show full stores throughout its own consumption. The next individual can still see every physical change. The founder is unchanged. This tests whether a person's own environmental feedback helps maintain a preference for long enough to transmit it.
3. **Different policies.** Repeat the three conditions with the original hybrid and the ordinary recurrent policies trained in the previous study. Separately use independently trained controllers in sequence, cycling through field memory, hybrid and recurrent models. Change the fit index by one at each transfer, wrapping after six. These mixed chains reuse the same fits. Treat them as a descriptive transfer check.

The schedule forces a succession of pairs and supplies a stable marking system. Even a long-lived signal here would leave open whether it could spread spontaneously in a shared habitat with overlapping visits, physical competition or changing appearances.
