# Does a lineage benefit from training with the same optics it will use?

[Artificial Life](../README.md) · [Plan 56 in the research log](README.md#56--does-training-with-visible-neighbors-help-in-a-crowd) · [Glossary of evolution](../GLOSSARY.md#evolution) · [Read the results](residents.md)

> Neighbors can be moving shapes or dark gaps that block the view. We can train brains in either kind of crowd and then let families compete. An advantage could come from being used to the view at test.

The [original population experiment](residents-design.md) compared training with other bodies visible or dark, then gave every competing resident ordinary eyes. Of seven follow-up pairs of controllers, four favored visible training and three favored dark training. The mean normalized advantage was +.045 (95% interval −.010 to +.104). Both groups had experienced occlusion. Only one encountered familiar optics in competition.

This extension was specified **after** measuring the original eight pairs. Keep all original results separate. Repeat population training and compare the same lineages under both conditions.

## Training

For each of the [eight starting actors](../results/escape/policies/), run three new, independent training histories. For each history train two copies of that actor in the same initial worlds with the same streams of random draws. In the visible condition each body can reflect light. In the dark condition it still blocks the ray, with all six bands set to zero. Use the same optimizer, credit assignment, 500 updates, 12 worlds, 96 ticks and last checkpoint as before.

Use seeds 171101 through 171124 in three rounds over the original eight actors in order. These are 48 newly trained controllers with eight distinct pretrained starting points. Only training histories vary within a starting point. No policies or training histories are selected by performance.

## Cross the test conditions

For each trained pair, start 128 new worlds, with four founders of each kind in randomized positions. Repeat with the assignments exchanged. For both assignments repeat the same worlds once with all residents visible and once with all residents dark. Each world has a single common optical condition, independent of which controller the body inherits. All other physical parameters and costs match the original competition. Use seeds 171201 through 171224 in training order.

For each world after 1,000 ticks compute the difference in ticks lived by the two lineages, visible training minus dark training, divided by their sum. Average across assignments, worlds and then the three training histories within each starting actor.

**Primary contrast.** Subtract this advantage under dark testing from the advantage under visible testing. Positive values predict a relative benefit for matching the optics experienced during training. Also report both advantages separately and their average. A positive difference can appear even if one actor wins under both conditions. Report early measurements at 125, 250 and 500 ticks as secondary outcomes.

Show each starting actor and every new training pair. Keep the first starting actor separate because it was used to develop the original experiment. Use descriptive 95% pointwise intervals from 32,768 paired resamples of the remaining seven starting actors with seed 171151. Do not count repeated histories as independent starting actors. Report the number of positive contrasts among all 21 follow-up pairs as a description of variability.

The design tests sensitivity to visual conditions. An advantage could reflect occlusion, contrast or habits acquired under particular measurements. It cannot establish that the residents identify neighbors or coordinate deliberately.
