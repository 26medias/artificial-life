# Does a family gain more from seeing peers when other families can see them too?

[Artificial Life](../README.md) · [Plan 72 in the research log](README.md#72--does-seeing-others-help-most-when-they-can-see-you-too) · [Glossary of evolution](../GLOSSARY.md#evolution) · [Read the results](companions.md)

> Seeing a neighbor may be worth more if the neighbor can react to you. We can change the view for one family and for the rest separately. Extra time alive for everyone need not give any one family a bigger share.

In the first six [competitions on shared ground](mixed-travel-design.md), the lineage with ordinary eyes sometimes did well in an even mixture but seldom gained share when it began with one of 14 founders. A rare lineage faces a different environment. Changing its fraction simultaneously changes the number of founders with its controller and the visual responses of the surrounding bodies.

Here we change the eyes of **one founding family**, holding the other 13 fixed, then repeat with those other families changed. The [earlier focal survival test](dispersal.md) followed one individual through an attack. This test follows a family through local births, depletion of food, pursuit and death. We have seen the results of the first six mixed competitions. This is a follow-up on the same eight pairs of policies, with new worlds.

## A change at a single founder position

Use the [same controls and life cycle](mixed-travel-design.md) with lethal capture, the short-range pursuer, room for 24 small bodies and a horizon of 768 decisions. Run 512 new worlds for each matched search pair with seeds 181101 through 181108. Choose one of the 14 founder positions at random in each world, mark it for the census and carry the mark to its descendants. The marker has no effect on optics, movement, reproduction or who is caught.

Give the marked family one of three combinations. Independently give the other 13 families one of the same three combinations. Test all nine cases in every world with matched starts and random streams.

- **Ordinary.** Peer rays available, steering selected with peer rays.
- **Masked.** Peer rays blank, the same steering as ordinary.
- **Adapted.** Peer rays blank, steering separately selected under that restriction.

Every body still occludes objects behind it. Each life sees the local ground and can still see the hunter if unobstructed. No body can inspect who it is related to. Descendants inherit their parent's combination unchanged. Use the original matched pair for each search, with no further training.

## Count time for the family, including worlds where it dies out

The outcome is the sum of living decisions by the marked founder and all its descendants. Include every individual's final decision. Use the average over all worlds, including those with no births or survivors. Count the family's share of all time lived separately. A longer-lived population can raise absolute family time even when the family loses share.

**Primary contrast.** With ordinary companions, subtract the masked family's time from the ordinary family's time. Do the same with masked companions. Subtract the second difference from the first. These four conditions all use exactly the same steering network. A positive contrast predicts a larger family benefit of being able to see peers when the other families have the same ability.

Also calculate the contrast replacing masked with adapted on both sides. Report the nine cell means, percentage of worlds with a surviving member of the marked family, share of time, births, energy acquired, causes of death and local motion. Include earlier observations at 96, 192 and 384 decisions. Check whether the three identical-phenotype worlds put the marked family's share near one fourteenth on average. The mark is assigned independently in those controls.

Keep search 175101 separate because its hunter was used in development. For the other seven, use 32,768 paired resamples of whole searches with seed 181201 for descriptive pointwise 95% intervals. Show each search and report the last two separately. A change in visual input can alter group density, competition for food and the hunter's path. The contrast alone cannot distinguish those mechanisms or establish deliberate cooperation.
