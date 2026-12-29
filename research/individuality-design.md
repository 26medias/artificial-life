# Do acquired differences survive a change of neighbors?

[Artificial Life](../README.md) · [Plan 31 in the research log](README.md#31--can-an-animal-keep-a-habit-when-it-meets-strangers) · [Glossary of learning](../GLOSSARY.md#learning) · [Read the results](individuality.md)

> Some animals often try to draw energy from neighbors, others rarely do. Copy an individual and send its copies to different crowds. If their habits still match, we can examine what traveled with them.

The [contact experiment](exchange.md) found a wide range of responses to identical scenes after private reinforcement learning. Movement and pump choices were associated across individuals. Three questions follow. Do we see the association again in independent worlds? Does an individual's movement work especially well with its own pump choices? When learning continues with new neighbors, does its recent history still predict its behavior?

## Replicate first

Use the same [physical world, body, learning rule and ample reserves](exchange-design.md) as before. Give six initially identical organisms 1,024 decisions of joint experience. They learn from their own energy change only. Preserve the actor and critic after incorporating the last outcome. Replicate with 256 independent source worlds, seed 125017. Train two independent sets of partner populations in the same way, using 125029 and 125039. Apply the same staged probe at four distances.

Use the source actors in the scene with separation .33. Calculate the within-world covariance between withdrawal probability and mean command along the bearing, dividing by six. Predict a positive mean across worlds. Also report the sign and magnitude of the aggregate correlation and the distribution of withdrawal probability at contact. The first study already suggested this effect, so the original observations do not enter the replication.

## A factorial test of the two skills

In fresh fields, place one source individual with five strangers, using slots one to five from a separately trained partner population. Each source world has two independent test contexts, with the two partner sets above, new stock, new positions and new draws (seeds 125053 and 125063). A context gives all six source individuals the same five partners. Compare each motor with all six sets of pump weights from its own source world. Hold every weight fixed for these tests. No original cohabitant is physically present. We never combine weights from different source worlds.

Run all 36 combinations for 256 ticks per context. For a given source motor and context, hold all positions, decision draws and other actors fixed across pump assignments. Check the motor choices, paths, contacts, energy intake from the stock and the other bodies' commands for equality. Every body has enough reserve to sustain any transfer. This lets us isolate what is gained by pairing a body with its own learned pump weights instead of the five alternatives. No mismatch changes the total number of times a particular motor or pump is represented in the comparison. Calculate net energy per tick for the focal individual, contact, pump attempts, successful withdrawals, injury, stock intake and the group energy balance. Compare the diagonal against the off-diagonal mean for each source world after averaging the two contexts.

Expect greater focal gain from the original pairing. Estimate whether it has a cost to the group and whether the change comes from transfer or motor effort. Because the movement is fixed, contact, injury and stock differences would signal a problem with the experiment.

## Behavior under continued learning

In each of the same two contexts, let each intact source actor live with the five unfamiliar partners for another 512 decisions. Transfer their own actor and critic weights to all six bodies, clearing traces, previous predictions and other state. Let all six continue learning. Fresh reserves, fields and velocities remove the immediate physical effects of the past. Include an otherwise identical branch in which just the source individual's private weights start over at zero. Keep the random streams paired across these branches. Draws vary across focal individuals and contexts, and are fixed across different pump assignments within an individual and context.

In each context and 128-tick window, measure how often each focal individual attempts withdrawal, gives energy and makes contact. Also measure successful withdrawals, energy and food. Center each quantity across the six focal donors of the same source world. Multiply the centered outcomes from the two contexts and average over the six donors. This covariance measures whether an individual's deviation from its source group mean tends to recur with different partners. Also report a correlation obtained by dividing the mean covariance by the geometric mean of the two mean within-world variances.

The main persistence test is the final 128 decisions. Expect a higher cross-context covariance of withdrawal frequency when private weights carry over than after erasure. Report earlier windows, contact and other outcomes as diagnostics. Repeatability of fixed readouts alone is weak evidence for lasting differences under ongoing learning. Neither comparison establishes a stable social role or a heritable personality.

## Units and audit

Use 32,768 paired percentile resamples of the 256 source world indices, seed 125083. Every paired unit contains one independent source group, two independent sets of partners and the corresponding contexts. Each interval describes variation among world sets under these conditions. Release all trained weights, physical scene probes, per-combination test outcomes and per-window outcomes of continued learning, with identity and ledger checks. Record any departure from this plan before interpreting the outcomes.
