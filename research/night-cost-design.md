# Why can an acquired association cost a lineage time alive?

[Artificial Life](../README.md) · [Plan 63 in the research log](README.md#63--does-learning-to-connect-sight-and-smell-help-a-family-survive) · [Glossary of evolution](../GLOSSARY.md#evolution) · [Read the results](daylight.md)

> Imagine learning to recognize a meal by smell during the day and relying on that skill at night. In a crowd, a mix of different odors can be misleading. Families with and without this ability compete over several days.

In [day and night populations](daylight-design.md) the lineage able to link sight and smell made about 173 more movements per 1,000 decisions after dark. Its share of time lived was 46.5%. We designed this experiment after seeing those results. The question is whether the disadvantage depends on movement price and how much comes from the decision to move.

## Price after dark

Compare the same two inherited types in new populations. The first can associate simultaneous visual and chemical signals. The second has zero learning rate for this connection. Keep the daylight price at .016 units per move. Set the night price to either .016 or zero for both types. Basal expenditure, health, physical motions and other consequences are unchanged. The controller receives no direct price signal.

The primary contrast is the change in normalized advantage of the learning lineage, free minus ordinary night movement. A positive change supports a role for movement cost. Making movement free can also change competitors' lives, resource availability and subsequent births. The contrast measures a population response to the price change.

## Separate whether to move from where to go

Each trained motor issues a distribution over rest and eight equal-length steps. This defines both a probability of moving and a distribution of headings conditional on moving. For two additional tests use the ordinary price. For each body run two private controllers on its actual life. One has the sensory link and the other has it disabled. Each maintains its own full memory, working state and regulatory concentrations following the observations caused by actual movements. Neither has access to the other's internal state.

| First lineage | Probability of moving | Direction if moving |
|---|---|---|
| Full | With link | With link |
| Activity only | With link | Without link |
| Direction only | Without link | With link |
| Second lineage in every test | Without link | Without link |

The experimenter combines the two distributions before drawing a single motor command. This is an artificial intervention. Each controller continues to respond to the same actual body and surroundings. Crossed action probabilities can change future histories, even in daylight. The two contrasts need not add to the full effect. Compare each first lineage with the unchanged second lineage and with the original full contrast.

## Runs

Keep the original design of eight founders, sixteen slots, 48 ticks of light and 48 of darkness, seven releases and eight complete cycles. For each of the eight actors start 128 new worlds with seeds 173301 through 173308 in order. Repeat each condition with the founder assignment exchanged. Verify identical lineage counts at the end of the first day up to the exchange.

At tick 768 divide the difference in time lived by the total within a world. Average over both assignments and worlds within each actor before comparing treatments. Include extinct populations. Show the development motor separately. Use matched resamples of seven whole follow-up actors, 32,768 replicates with seed 173351 for pointwise 95% intervals. Report early censuses and contact and movement rates separately.
