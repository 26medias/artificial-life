# When two visitors return, which one does a creature approach?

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
