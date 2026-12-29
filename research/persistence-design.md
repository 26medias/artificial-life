# Can an older deposit carry a memory when the organism can respond?

[Artificial Life](../README.md) · [Plan 19 in the research log](README.md#19--how-long-can-a-trace-outside-the-body-matter) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory) · [Read the results](persistence.md)

> A scent can linger, or the animal can keep renewing it. We can exchange older chemical deposits between two simulations while leaving the latest release alone. This lets us ask how far into the past a smell can reach.

After evolving in [isolation](origin-design.md), subjects in the [held-out test](field-memory-design.md) chose the beneficial material in .846 of exposures. Substituting their opposite-sign twin's final scent reading reduced this to .731. Substituting every scent reading reduced it to .404. Those are interventions on an observation stream. A one-step feedback loop could produce such a pattern even if every molecule vanished after its first reading.

We want to test whether deposits older than one step actually carry useful information. The subjects will be able to sense, respond and change their surroundings after the intervention. Nothing about the source or age of the deposits enters the brain.

## A single exchange at a known time

Use the 64 populations previously selected in isolation as an exploratory cohort. Test the prediction again on all 128 new populations with self access alone from the [factorial experiment](field-memory-design.md), keeping the two placements separate. Freeze all genomes and test all 32 paired worlds. Compute effects on the exposed individual. Analyze population means. The independent unit for the fresh comparison is one matched index across the two parent arrangements. Those populations were already being evolved at the time of this design. The activity and field exchanges described here had yet to be tested.

Construct otherwise identical lives with opposite consequences. The first contact occurs at tick zero. Its effect reaches the receptors at tick one. From tick two the ordinary inputs agree except for the environmental traces. At the beginning of one tick, before sensing, exchange any subset of three components between twins.

1. Exchange the eight private activations.
2. Exchange the field due to the most recent deposit, including diffusion and decay.
3. Exchange the rest of the field, due to earlier deposits.

Both contributions include all tracers. Linear diffusion permits a decomposition by deposit time at fixed positions. Each intervention represents a possible superposition of nonnegative fields, although the joint history may be unfamiliar. The receptor still reports only the transformed sum. After the exchange, run the normal laws and include **new emissions from the new decisions**. Do this separately before each tick 2 through 6. Keep all eight combinations, checking that a complete exchange recovers the twin choice and that unaltered histories agree with the original assay. At tick 2, old deposits cannot differ. At tick 6, exchanging both field components must equal exchanging only the terminal scent in the preceding study.

The primary measure is the difference in intake success between an intact life and exchanging **only the older field**. Average over ticks 3 through 6, then across the two parent arrangements within an index. Predict a positive effect in the fresh experiment. Report all 64 differences and a 95% percentile interval from 32,768 resamples of matched indices with seed 107051. Also give all times separately and compare the private, fresh and full field exchanges. A zero effect can mean the controller ignores the channel, compensates through feedback or has a redundant signal.

## Change the physical persistence throughout life

As a diagnostic, truncate the chemical response after one diffusion step, allowing all subsequent actions and perceptions to change. Compare with and without multiplying the surviving response at each tick by the ratio of the full cumulative response to the single-step response. The rescaling preserves the local reading for continuous, constant releases starting at birth. It cannot match all intermittent sequences. Include a full suppression. These interventions change concentration or timing, so they cannot alone establish storage. Neither successful intake nor recovery of a trace implies deliberate use of an external memory.
