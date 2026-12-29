# Does an organism gather the evidence its memory needs?

[Artificial Life](../README.md) · [Plan 49 in the research log](README.md#49--which-animal-learns-more-from-the-same-experience) · [Glossary of experiments](../GLOSSARY.md#experiments) · [Read the results](sampling.md)

> Two animals with different memories will choose different paths. We can replay the experiences each collected to the other animal. That separates being good at finding evidence from being good at learning from it.

In the first fit of [the movement test](relearning-design.md), the actor with immediate internal updates had fewer injuries after a change than the one with gradual accumulation. It also obtained fewer gains. Its memory produced worse forecasts on common queries despite doing better on the supplied encounters in [the earlier test](revision-design.md). Does one individual collect evidence from which **both** memories learn more?

## Separate collection from interpretation

Use the leaky and direct regulators and the best constant retention pair from the corresponding calibration for each fit. Test all eight assembled actors per type on 1,024 fresh worlds from seed 157137. Keep the same two starting rules, three futures, 384 ticks, 48-tick blocks and sixteen independent queries per world as in study 48. No memory or action is trained. Keep the first fitted set that prompted this test separate from the other seven.

Collect the exact **skin and feedback readings** each mobile body receives. An individual choosing a different route can visit different surfaces or avoid them. A contact at the end of a tick reaches the sensors on the next tick. Preserve this timing at query points and at the change. Simultaneous contacts give one blended reading. Use the same clock as the memory. Between feedback events nothing in this memory changes.

Replay each of the three histories through all three memory variants, giving nine combinations per set of worlds. Each recipient starts with no records or scores. It accepts every measurement from its assigned history and has no motor influence. Keep every reading paired to the same world's queries. Check that replaying a body's own history reproduces the loss measured while it was moving at every checkpoint, including the first one after the change.

## How to tell the explanations apart

Use mean negative log probability over the four checkpoints after the boundary, averaged equally over the four changed conditions. Write `L(gatherer, reader)` for this loss. For each fitted set take the following two contrasts.

- **Collection.** Subtract loss on the leaky body's history from loss on the direct body's history for each reader. Average over leaky and direct readers. A positive effect favors collection by the leaky body.
- **Interpretation.** Subtract loss with the leaky reader from loss with the direct reader for each history. Average over leaky and direct gatherers. A positive effect favors interpretation by the leaky memory.

These differences sum to `L(direct, direct) − L(leaky, leaky)`. Report the interaction, the full three-by-three comparison including the constant control, and the unchanged conditions. Include contact counts and brief descriptions of the post-change evidence. Count newly sensed gains, injuries, distinct clean tactile spectra and whether both halves of the speed range were experienced. Count mixed contacts separately and exclude them from these two measures of cue coverage. The analysis has access to the speed boundary. The memory receives only continuous readings.

Use 32,768 paired resamples of the seven follow-up training indices with seed 157151 for descriptive 95% intervals. Store per-world counts and forecast losses to the same precision as in study 48. Test the decomposition algebraically. This comparison holds exposure fixed while varying interpretation and vice versa. An advantage of collecting certain experiences would say nothing about whether the animal deliberately seeks information. A recipient given another body's contact sequence cannot reveal how that recipient would have moved.
