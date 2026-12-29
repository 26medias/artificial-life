# Can selection tune how long a learned movement lasts?

[Artificial Life](../README.md) · [Plan 27 in the research log](README.md#27--can-animals-inherit-how-quickly-they-forget) · [Glossary of evolution](../GLOSSARY.md#evolution) · [Read the results](learning-ecology.md)

> Parents here pass on how fast changes in their movement habits fade. Their children start without those habits. We can raise families in worlds with reliable or unreliable controls and then put them on the same ground.

The [single-body experiment](motor-learning-design.md) showed a tradeoff. Retaining all acquired motor weights helped when a motor stayed stable. A learner with some decay adapted much better to a half-turn of its motor after extensive practice. Here **only a predisposition to keep those weights can evolve**. Neither parent nor offspring has a known good movement at birth. Can a difference survive competition, and can the resulting lineages invade each other's habitats?

## Population and inheritance

Use the same 4.8 by 4.8 enclosure, replenishment, aperture, hidden motor mounting, ring of concentration receptors, work cost and private actor and critic. Share each depleted cell proportionally among all requests. Start with twelve bodies in twelve available slots, 1.65 units of reserve, capacity 4, basal cost .020 and speed .13. All bodies can encounter one another. They pass through each other without exchanging energy. Their controller uses the immediate concentration array and their own reserve. Access to a cell depends on past consumption by other bodies. No external score or parent lottery based on learned skill enters reproduction.

A surviving parent aged at least 36 with reserve at least 3.4 can attempt to reproduce. When bids exceed available slots the runtime draws among bids uniformly. Each successful parent pays 1.65 and its offspring starts with 1.65. Newborn positions have independent Gaussian displacements of scale .28 per axis. Each new lifespan limit is a uniformly sampled integer from 288 through 480. A body dies on reaching that age or exhausting its reserve after settling costs. An independent per-tick hazard rotates a survivor's motor 180 degrees **after** movement. The risk and actual accident are hidden. They affect neither private memory directly nor a newborn's independently sampled mounting.

Inherit two scalar genes by independent Gaussian mutation of standard deviation .001, clipped to [.98, 1]. The first controls the fraction of both weight vectors retained before each subsequent update. The second has no effect on any decision, yet it is linked to the first by asexual descent. Each begins at the midpoints of twelve equal intervals in a separate random permutation per world. Other learning constants are fixed. All private weights, traces and readings start empty in every newborn.

## Pilots excluded from inference

With one common age limit of 384 there could be no births while the population was full. All remaining founders then died together. Spread individual age limits as above to allow overlap. In sixteen pilot worlds at seed 117007, all sixteen stable populations at .020 survived to tick 1,536 and averaged 40.75 births. With hazard 1/128 fifteen persisted. Mean retention across living bodies was .99396 and .99075 respectively. We also saw considerable extinction at higher expenditure or hazard. These pilots informed the comparisons.

## Preselected comparisons

Use 256 paired independent worlds per condition (seed 117041), 4,608 ticks. Record counts every 192 ticks and the last occupied cohort even after extinction. Hold initial field, bodies, genes and draws fixed across corresponding settings. A common draw does not guarantee a common experience after choices diverge.

- At cost .020 use hazards 0, 1/256, 1/128 and 1/64. At .025 repeat 0 and 1/128. Include both costs at 0 and 1/128 with expression disabled. Silent individuals all use .99. Keep both genes and their mutation.
- In the primary condition, the large loss of reserve for a birth enters the next update like any other expenditure. A successful transfer alone amounts to −33 learning units. Repeat the two main hazards at .020 with a receptor reporting only the allocation to offspring during the previous step. Add that amount back when computing the change for learning. All actual payments, senses and birth rules stay in place. This intervention gives information about the body's own activity. It does not supply the change in motor angle.

The primary contrast is **retention at 1/128 minus retention at zero** at .020 with expression on and ordinary energy sensing, averaged within each last occupied population and then across populations. Expect a negative difference. Also estimate its difference from the silent contrast. Show the unused marker, separate birth, death and transmission contributions, living cohorts, timing of extinction, generation, body counts and birth counts. For the last occupied mean the change on a transition to zero bodies is undefined. End the decomposition at the previous step. An archive of extinct populations can expose the selection process before collapse, but describes neither surviving populations alone nor their future composition.

## Direct competition in fresh worlds

Sample six genomes with replacement from each of these two main last occupied cohorts within each matched world. Sample occupied slots uniformly with independent draws by origin at seed 117073. Assemble twelve fresh bodies without parents' weights, age, mounting or reserve. Attach a neutral heritable origin tag. Turn mutation off. Run both assignments of origins to the first and second six slots, using the same draws within each assignment and world. Test in new worlds with seed 117089 under both hazards 0 and 1/128 at .020 for 1,536 ticks. Preserve the ordinary feedback at birth. Repeat with expression silenced. Swapping origins should then reverse the sign of the count difference exactly, including under extinction.

The score for each assignment is (number of living bodies of changing origin − number of stable origin) / 12. Use zero after extinction. Average both assignments per world. The second primary contrast is this score in a changing test minus the score in a stable test. Predict a positive difference if the former habitat favors the corresponding retention shifts. Require opposite signs of the two scores before describing a home advantage in both environments. Report absolute scores and persistence, and repeat the contrasts among pairs where both sources persisted.

Use 32,768 paired bootstrap resamples of the 256 world indices (seed 117101) for descriptive 95% percentile intervals. Keep pairing through the source and test environments. Interpret hazards, costs and the allocation intervention beyond the two main contrasts as diagnostics. An advantage here would concern these actuator changes, constraints on learning and one reproductive regime. It would leave open whether a learner could adjust retention in response to its own experience.
