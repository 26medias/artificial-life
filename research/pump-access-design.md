# Does access to a learned transfer mechanism spread?

[Artificial Life](../README.md) · [Plan 32 in the research log](README.md#32--can-a-useful-trait-leave-the-whole-population-worse-off) · [Glossary of evolution](../GLOSSARY.md#evolution) · [Read the results](pump-access.md)

> A newborn here may inherit a pump that lets it exchange energy at a touch. Owning it has a price. We can compare which families spread inside a population with how well the whole population fares.

In the [private interaction study](exchange.md), using a pump was better for a mature learner than switching it off. Simultaneously closing all pumps saved energy for the whole population. That result was measured in well-funded lives after 1,024 opportunities to learn. Newborns in a population may have to survive the cost of exploration long before their pump choices become useful.

## Prior information

A pilot used 64 populations, seed 127003, for 1,152 ticks, starting with four of eight bodies able to pump. At maintenance costs .010, .013 and .016 the final mean number of pump carriers minus noncarriers was −1.42, −.73 and −.66 when a command cost .006. At cost .002 the differences were +1.50, +1.80 and +1.48. We used these results to choose the price and maintenance comparisons. The pilot used only one founder assignment. Its populations are excluded from the study.

## Population

Use the same bodies, passive uptake, sensory arrays, action distributions, transfer efficiency and private learning rule as the private interaction study. Change the following.

- All eight slots start occupied. Each body starts with 1.8 energy and can store four. A body aged at least 48 with reserve at least 3.6 can reproduce into a vacancy. Every accepted newborn receives 1.8 from its parent. The parent senses this as part of its change in reserve. Draw lifespans independently and uniformly from 384 to 640 ticks inclusive. A body dies if it runs out of energy.
- A single inherited binary trait gives its carrier a working pump. A noncarrier's pump commands have no effect and incur no operating expense. It can still receive an offer or lose energy to another body. A carrier incurs the ordinary cost for every nonzero command even on a miss. The organ carries no maintenance cost. Neither the optical surface nor the tracer changes with this trait. The controller receives no reading of its own or another body's trait.
- Newborns inherit the trait without mutation. Their private weights, predictions and traces start at zero. All bodies keep learning. A parent supplies neither directions nor learned preferences. This tests selection on a physical capability that is supplied at the start.
- Use activation costs .002, .004 and .006 and maintenance costs .013 and .016. Within each setting, use 256 matched worlds, seed 127043, for 2,048 ticks. All treatments reuse the initial fields and decision streams.

## Comparisons

In each physical setting place carriers in a random half of the initial positions and repeat with the allocation reversed. Score final carrier count minus noncarrier count, averaged over assignments within a world. A collapsed world contributes zero. Record births, deaths, final sizes, lost or fixed lineages and the contribution of birth and death to frequency change. Track payments, withdrawals and movement by age and capability to help interpret the result. Age groups are observational and may differ in which bodies survived.

Also run pure populations of each type. Compare occupancy, final size and births. Start one carrier among seven noncarriers and one noncarrier among seven carriers in reciprocal positions. Measure whether any descendants of the rare founder remain, the expected number of such bodies including extinction, and the probability that only that type is left. The two rare founders have different competitors. These measurements cover a finite horizon.

For another reciprocal half-and-half comparison, remove all pump choice features from learning in every body. Its requests are still drawn uniformly from idle, give and take. Learning of movement continues. This also removes competition for the actor norm from pump weights. As a physical null test at each maintenance level, disconnect every pump without charging any cost, retain the trait labels and verify exact cancellation under reversed allocation.

Primary predictions at maintenance .013 are a positive margin at price .002, a negative margin at .006 and higher mean occupancy without pumps than with pumps at .006. Compare the price effect and the change in competitive margin with pump learning disabled. The middle price, higher maintenance, age groups and rare-founder outcomes are diagnostic. Estimate 95% descriptive percentile intervals from 32,768 paired resamples of whole world sets with seed 127063. Show unfavorable results and avoid assigning an effect to conscious payment, intention or stable social types.
