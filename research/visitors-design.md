# When two visitors return, which one does a creature approach?

[Artificial Life](../README.md) · [Plan 107 in the research log](README.md#107--does-a-creature-recognize-who-fed-it) · [Glossary of senses](../GLOSSARY.md#senses) · [Read the results](visitors.md)

> Two visitors return to a simulated animal. One fed it. The other hurt it. We can exchange what the visitors look like while preserving who moves where and what each one does on contact. That gives recognition a test a single pursuit cannot provide.

Can experiences with two different visitors make the same creature approach opposite people in the same scene? A game host can draw and move both. The creature receives light, a previous touch and its own bodily signals. There is no input for a player, visitor identity, allegiance or intention.

This extends the [single returning material](risk.md) in two ways. Visitors can steer in response to the creature. One can injure it **without** giving it food. In the original training world every injurious contact also supplied energy. We will test transfer with the original eight buffered [visual controllers](../results/risk/policies/). Use fit 197011 in development and reserve the other seven for follow-up. Freeze all weights. Start each creature with no experience or inherited optical bias.

## Two encounters before the test

Give two moving discs different six-band appearances. Sample two orthogonal unit vectors from a random frame. Add independent Gaussian optical errors of standard deviation .035 on each encounter. Touch carries the clean spectrum. Body radius .085, visitor radius .115, optical range 2.2, motor step .065. Use the full 64-bearing eye and the same four-frame encoder, contact associations, regulatory network and motion readout as in training.

1. On steps 1 and 9 let the creature hold still while one disc at a time touches it. Start .25 away at a random bearing and move inward by .13. Randomize which disc arrives first. Allow seven steps of rest in empty surroundings after each contact. Let one visitor give one meal and the other inflict one injury without a meal. Repeat with their roles exchanged. Their images, timing and motion stay the same across histories.
2. Give both copies full reserves immediately after each contact, then charge ordinary maintenance during the wait. The actual contact pulses still reach the brain. The last four images contain no visitor at test onset. Set energy and integrity to 24 and 6 for the vulnerable test or 8 and 28 for the hungry test. Either way both copies start the return with the same reserves.
3. Launch both visitors from opposite bearings .9 away, with an independent uniformly sampled angle for the pair. Both advance by .13 per step. In the main test they continue straight toward the starting point. In a second test each corrects its heading at every step toward the creature's current position. Both follow the same rule, using only positions from before the movement. The creature sees their surfaces before it acts. Its controller receives no coordinates and no direct reading of velocity.

Stop scoring at first contact, including the eighth choice. Compute contact over the continuous movement of both discs and the creature, taking the earliest. An exact tie or no contact scores zero. No consequences after the first test contact can affect this score. One unit of the signed score means contact with the visitor that originally fed the creature. Minus one means contact with the visitor that originally injured it. This measures which visitor reaches it first. Steering away from one can bring the other closer.

## Test alternatives

- Return in the same appearance, exchange appearances, or use two new orthogonal appearances perpendicular to the original pair. Optical error on return stays with the physical visitor. Also change each appearance toward a separate unfamiliar direction, retaining .95 or .80 cosine similarity to its original spectrum.
- Disable both routes from contact recall on return, leaving other state intact. Separately exchange just the two remembered outcomes before the visitors return, leaving order, keys, motion history, regulation and reserves intact.
- As a reference, let the earlier injury also supply a meal, as it did during training.
- In a control give each visitor the **same** appearance on both encounters and return. The second record can overwrite the first. This tests whether encounter order or geometry alone can sustain a preference for a particular visitor.
- In a separate check exchange the host identifiers without changing any surface. Require identical commands. No identity information should enter this system.

Use all interventions for both needs and trajectories. Draw 1,024 independent situations per controller on CPU with seed 100,500 above its fit seed. Share random draws across branches, including the command quantiles at each step. Count every trial, including misses and ties. Save the commands and first contacts for a separate geometry audit.

## Evidence and limits

The primary measure is the signed score for unchanged appearances under straight motion in vulnerable individuals. Average the two opposed assignments per situation, then average over situations within each fit. Report all fits and average the seven follow-ups equally. Report pointwise descriptive 95% intervals using 32,768 paired resamples of whole fits with seed 259201. Treat all other tests as secondary, including the difference from blocking recall, the effect of exchanged appearances and the fraction of situations in which a copy changes which visitor reaches it first.

A result that follows the appearance after a swap would indicate a response to a sensory cue. Distinguishing two people who look identical would require other information. Even a consistent choice cannot establish feelings, understanding of a player's intentions or realism to human observers. Live interactions in the [vivarium](../README.md) will be exploratory and will not enter the measurements.

## Development result

[Fit 197011](../results/visitors/197011.json.gz) completed 1,024 paired situations. For vulnerable creatures and straight motion, the previously feeding visitor made first contact in 91.06% of returns. The previously injurious visitor arrived first in 6.59%. Both missed in 2.34%, with no ties. The signed score was +84.47 points. In 82.71% of pairs the first visitor changed sides when the experiences changed sides. Every such pair favored the feeder in both copies.

Exchanging appearances changed the score to −83.89 points. Exchanging only the two remembered outcomes gave −84.13. Blocking recall on the return gave +.10. When both visitors had the same appearance throughout, the score was −1.12. The latter control still changed first visitor in 18.36% of the pairs. A change of movement alone does not establish discrimination. Renaming the visitors left every command through first contact unchanged. An independent calculation using distances along and across each relative path verified all first contacts, and a second run reproduced the archive.

Keep the plan and scoring unchanged for the other seven controllers. The development fit will be excluded from all follow-up estimates.

[Procedure](../alife/analysis/visitors.py) · [Host](../alife/habitats/visitors.py) · [Runner](../alife/experiments/visitors.py)

## After the follow-up

In the seven follow-ups, six controllers had a positive score with a vulnerable body. Fit 197061 was the exception at −8.50 points. With the same paths in a hungry body it scored +96.09. A [single return with a different training consequence](risk.md) had also distinguished this fit.

Add a **post hoc** check. Take the straight approaches from all eight fits with the ordinary pairing, the training-like injury with food, and blocked recall. Measure the average of the first three motor commands projected onto the initial direction of the feeder. One unit would mean full speed toward it, minus one full speed away. The two visitors are still too far away to make contact on any of those movements. Then leave out one of the visitors on return only. Do this for each visitor separately, keeping both earlier encounters. Measure the projection toward the remaining visitor and count contacts through the eighth movement. This separates a response directed toward one surface from a relative choice when two share the scene. Treat all comparisons as descriptive.
