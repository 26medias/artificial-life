# Where does recall break down after a day in a crowd?

[Artificial Life](../README.md) · [Plan 63 in the research log](README.md#63--does-learning-to-connect-sight-and-smell-help-a-family-survive) · [Glossary of evolution](../GLOSSARY.md#evolution) · [Read the results](daylight.md)

> Imagine learning to recognize a meal by smell during the day and relying on that skill at night. In a crowd, a mix of different odors can be misleading. Families with and without this ability compete over several days.

The [population test](daylight-design.md) asks if a lineage benefits from an acquired link. Early runs suggested the link changed decisions even when the lineage lost ground. This follow-up uses new worlds and was specified after observing those early runs.

Start all eight controllers in 128 new worlds each with the standard seven releases. Use seeds 173201 through 173208. All residents can learn. Stop the population at the first dusk, after 48 daylight ticks. Copy the state of every living body, including newborns and individuals without contacts.

## Single-material test

Present each copy with each of its world's four materials in turn. Each probe starts from the same recorded life. Replace the local chemical scene with a single source moving toward the body along the positive x axis at speed .12. Its center is .29 from the body and the combined radii are .20. A stationary body will be touched during the coming step. Some of the eight possible movements avert contact.

Render four odor frames with the observer held still, using the same compounds, pulse decay, receptor sites and individual wiring. Supply the first three frames as the chemical history and the last as the present odor. Keep the individual's true previous motor state, feedback, working memory and endocrine state. These probes deliberately combine an artificial sensory history with a real internal state. No new outcome is written back to a living body.

## Change one component at a time

The visual records normally come from contact during the first day, including any pending association due at dusk. The predicted visual query normally comes from the body's own learned synapses.

| Intervention | Visual query from smell | Visual records |
|---|---|---|
| Own | Acquired map | Own |
| Absent | Zero | Own |
| Scrambled | Cycle the predicted coordinates by one | Own |
| Ideal query | Exact visual texture of the source | Own |
| Ideal records | Acquired map | Exact texture and effect for all four materials |
| Both ideal | Exact visual texture of the source | Exact texture and effect for all four materials |

The last three interventions give the observer privileged knowledge. They test possible bottlenecks and are excluded from competitive trials. A body with ideal records has no pending write that could displace a supplied entry. It still receives its real feedback through the other pathways.

Measure which of the four true spectra is closest to the acquired prediction by cosine. Split ties equally. For each intervention, score the sign of the recalled effect with half credit for ties. Also measure the expected probability of contact for helpful and harmful surfaces and their mean net value after movement cost. Use the exact categorical action probabilities and swept contact geometry.

The primary comparisons are the changes in sign accuracy when supplying the correct visual query alone or the correct records alone. Report both together, controls and motor consequences separately. Average materials within each body and bodies within an actor, keeping the development actor separate. Use 32,768 matched resamples of seven starting actors with seed 173251 for descriptive pointwise 95% intervals.

This is a test of recognition and of one decision in isolation. It cannot establish that fixing a particular component will improve survival in a crowd.

## Follow-up on the same lives

The first probes gave 53.9% recall accuracy with the body's own records and 65.1% with a perfect library. A complete library changes both the quality of a record and whether an individual can consult outcomes it never experienced. We specified this diagnostic after seeing that difference.

Replay the same daylight lives. Track the actual contacts of each current occupant, dropping history on a birth. Compare four memory conditions at dusk.

1. Replay the body's original record of the preceding visual scene and the contact outcome. Require exact agreement with the real store after any pending write.
2. Keep the same write times and outcomes, substituting the normalized texture measured at contact for the pooled visual scene. The body receives the mixture at its skin when it touches more than one surface. This is an idealized tactile signal with a designed correspondence to vision.
3. Supply one exact record for each distinct material the body actually contacted. This removes mixing, missed writes, duplicates and forgetting. The observer resolves the materials and uses their real effects.
4. Supply all four exact records. The only difference from the preceding condition is inclusion of unexperienced materials.

Score recall with the learned query and with the ideal query. Also report how many of the four materials each body contacted and accuracy on contacted versus uncontacted materials. Keep the same actors, weights, worlds and probe geometry. This retrospective comparison tests possible limits of the original memory. It does not add a new sense to the live population.
