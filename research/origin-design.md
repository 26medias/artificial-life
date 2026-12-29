# Can useful chemical cues arise without training a convention?

[Artificial Life](../README.md) · [Plan 16 in the research log](README.md#16--can-a-useful-scent-evolve-without-a-lesson-in-signaling) · [Glossary of evolution](../GLOSSARY.md#evolution) · [Read the results](origin.md)

> Imagine two neighbors with no common language. One has tasted something and can release chemicals. The other can smell them. Here their descendants inherit slightly different brains, and an individual’s own energy determines its chance to leave offspring.

In the [persistence experiment](signal-maintenance-design.md), disabling the actuator leaves intact a controller that was trained with shared returns. That comparison starts after a convention has formed. Here **all neural weights start random**. We supply bodies, local sensors, two diffusing tracers, motor symmetry, mutation, growth and a parent lottery. Can offspring inherit a circuit that makes one organism's experience useful to another?

## Engineering pilots and predictions

An excluded pilot used 8 populations of 256 individuals for 2,000 generations with seed 111211. In the last 100 generations, neighbors with no direct exposure chose the beneficial site in 74.5% of trials when both members of every pair had the same parent. Under independent sampling of parents the corresponding number was 67.1%. Some populations remained close to 50% in both cases. That pushed us to test whether one body could benefit from the other's attempt to use a trace as its own external memory. An informative secretion is insufficient evidence that the emitter was selected to communicate.

Use 64 populations per condition, each with 256 bodies. Four blocks of 16 use independent seeds 101009, 101021, 101027 and 101051. Keep all final individuals and every population. Train no weights by gradient descent. Observe 3,000 generations on CPU. Compare the probability of a beneficial intake by the previously unexposed neighbor, especially the difference between sibling placement and independent parent draws. Predict higher performance under sibling placement. The two pilots informed this prediction. Also test whether the behavior requires the trace to cross between bodies and whether it depends on which outcome occurred.

## Inherited circuit

Use the same physical [surface and chemical readings](signaling-design.md) as in the actor-critic experiment. The two roots occupy cells one step apart. Each learns the outcome of its own contact through its own sensors. The body has two ports, a silent option and two secretion actuators. The seven-tick world starts with a clean field. One passive contact at tick zero gives its consequence at tick one. Sites fill at tick six. The identity of the initially exposed body, the material it encounters, the assignment of consequences and the orientation at each pair of ports are independent draws.

Each body has eight private units. On a tick, concatenate the eight current physical readings and the eight previous activations. Apply an inherited affine transformation followed by tanh. Add .3 of that result to .7 of the previous activity. A second inherited affine transformation of the new activity yields three values. One drives the two intake sites by multiplication with their signed measurement. The other two compete with zero, the score for silence. Resolve by the maximum in fixed index order. There is no explicit record of the other body, time, a chemical's meaning or the correct action.

All 163 synaptic and bias values are initially independent mean-zero normal draws of standard deviation .55, clipped to [−4, 4]. Each inherited value has probability 1/163 of an additive normal perturbation with standard deviation .18 and the same bounds. A sibling pair can receive independent mutations. No activation or other private state crosses generations. A sensitivity or memory strategy can be inherited. The particular consequence has to be experienced again in each new environment.

## Competition

Each pair inhabits an independent patch for its entire life. The available energy starts at 3. Add both actual contact effects and subtract .008 per emitted unit. This is always positive. Draw parents with replacement with probability proportional to each individual's final balance in its population. This intentionally grants more offspring to individuals with higher remaining energy. It avoids selecting whole groups by their performance. After 3,000 rounds of replacement, evaluate the resulting newborns.

| Condition | Probability of forcing the same parent for the second child | Other changes |
|---|---:|---|
| Mixed | 0 | None |
| Intermediate | .1 | None |
| Siblings | 1 | None |
| Isolation | 1 | Only own trace reaches the receptor |
| Drift | 1 | All parents have equal reproductive weight |
| Standing variation | 1 | Disable mutation after founding |

Independently drawn parents may coincide. In a population of 256 with asexual inheritance even unrelated draws can have recent common ancestry. There is no kin recognition and no protection against genetic drift. Founders, environments, parent quantiles and mutation draws match across conditions within each block. Track the fraction of pairs with one actual parent, diversity among founding lines and the amount of physical release. The cohorts are deliberately non-overlapping. This is selection under a particular reproductive model.

## Tests after evolution

Freeze all final genomes and reset their activity and environment. Test each pair over the full factorial of five binary choices (32 worlds). These are which member was exposed, the initial material, the sign assignment, and two port orientations. Pair worlds across the sign for causal interventions. These test all combinations from a small training distribution. They cannot demonstrate transfer to arbitrary new materials.

1. Allow normal chemistry and compare with cross-transmission blocked. Under isolation the neighbor should score exactly .5 across the two assignments. For the populations evolved in isolation report both the home performance and behavior when a link is opened.
2. Replay only external deposits from the opposite assignment. Leave own production and responses active. Verify that replaying the actual history recovers every choice. Measure the change in the receiver's beneficial intake. A perfect receiver that follows the donor should approach zero under this intervention.
3. Remove one source of scent at a time. Prevent all emissions from the exposed body or from the neighbor. Separately suppress access to one's own scent while externally replaying the partner's unaltered trace. Test for a change in the exposed body's intake. These interventions help separate a direct contribution to memory, reciprocal effects and a byproduct that a neighbor can exploit. They do not identify the historic targets of selection.
4. Replace partners within the evolved population, then across independently evolved populations. In the first test rotate second partners by one pair. In the second rotate them by one population within the block. Keep exposure, signs and port placement balanced. Also test increased separation and earlier intake. Keep the body and receptor transduction fixed.
5. Preserve a representative genome sample from **every** population and the full final arrays. Compare the initial generation with the final one. For descriptive counts require neighbor accuracy at least .90 and a decline of at least .75 under opposite replay. All continuous measurements and failed runs remain visible.

Use the population as the unit of analysis. Match treatments by block and population index. Report the 64 differences for sibling versus independent placement. Bootstrap the matched population indices for an interval conditional on these settings. Inter-population partner swaps induce dependence, so treat those results as diagnostics. No claim about natural kinship, language or deliberate messaging follows from this environment.

As in the [paired replay check](signaling-design.md#a-dependence-between-diagnostics), intervention and intact neighbor success are complements across the matched signs. The replay criterion for the descriptive count therefore adds no independent evidence. Preserve the stated threshold and check the per-pair identity. The additional interventions test questions the complementary scores cannot answer.
