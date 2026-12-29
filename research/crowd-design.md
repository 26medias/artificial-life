# Do evolved markings help in an unscheduled encounter?

[Artificial Life](../README.md) · [Plan 39 in the research log](README.md#39--does-an-inviting-disguise-work-in-a-crowd) · [Glossary of worlds and bodies](../GLOSSARY.md#worlds-and-bodies) · [Read the results](crowd.md)

> An animal with many neighbors has limited time to meet them. A costly encounter could hurt twice, once when the neighbor takes energy and again if the animal misses a chance to feed elsewhere. Here we can count both.

The [appearance experiment](resemblance.md) gave a fresh observer two opportunities to learn a beneficial marking before a harmful surface approached. Some populations evolved similar markings. Release the [descendants of generation 512](discovery.md) in a shared environment with no order imposed on encounters. Does the marking still change the flow of energy? What happens when several bodies share it?

## Placement and ordinary physical contact

Use the [crowd experiment](markings.md) with its actual motors, visibility and energy transfers. Start a navigator with empty private state and eight moving neighbors at random positions. Keep all bodies funded and run for 256 steps in a periodic square. No scheduled approaches or forced contact. Four neighbors move along independent straight paths and attempt to offer energy. Four others move the same way and try to withdraw. Their pump commands are programmed. The navigator moves freely with the original frozen neural parameters, private learning and all 32 optical bearings. Only the navigator can respond to a marking. All bodies can meet simultaneously and affect later transfers.

For each of five navigator fits, use all 32 populations and all 32 final individuals per population with the original mutation size. Each gets a separate world, keyed by 141017 plus the fit index. All four offering bodies share that population's beneficial reference. Test one of the following two assignments of the other markings.

- **One.** The first withdrawing body has the tested individual's marking. The three other withdrawing bodies keep independent random markings from the ordinary physical initialization.
- **Four.** All four withdrawing bodies receive marks from the same final population. Starting at the tested individual's index, add 8, 16 and 24 with wraparound. Each descendant appears once at each position across the 32 worlds. The primary outcome always concerns the first withdrawing body.

Compare each placement with the corresponding descendants of neutral parent sampling. Extend the original neutral inheritance to 512 using the original mutation law and random streams. Keep trajectories and all world draws matched at the start of each pair. Supply no extra information to the policy. The inherited trait was selected in another environment. It cannot change the speed, role or output of a pump in this environment. A secondary transfer uses double mutation with matched neutral descendants.

## Outcomes and controls

The primary effect is the difference between selected and neutral markings in **energy taken from the navigator by the first withdrawing body**, under One with the original mutation size. Use the actual amount paid by the navigator before the transfer loss. Compute the flow to that particular body through the same mechanical settlement as the habitat and reconcile the sum over all partners with the navigator's recorded losses. Report how often the two made contact, how often that contact led to payment, total energy taken by all four, energy the navigator received and the navigator's net energy separately. All measurements include worlds without any contact.

Check how the primary effect changes under Four. Use blank visual material channels as a control at both frequencies while preserving proximity, movement, shape, pending tactile feedback and the ability to learn. In a separate control rotate the offering bodies' shared marking to the next population, without moving anyone. Report double mutation for the intact pair of placements. No single control isolates a named mental state.

Also check whether the first payment to the tested body occurred before, during or after the navigator's first gain from any offering body. The order comes from the trajectories. Conditioning on this order would select different subsets of lives, so count the whole population in each fraction.

Average over worlds within each fit and use descriptive 95% percentile intervals from 32,768 paired resamples of the five fits with seed 141031. This is a transfer test. Bodies do not reproduce or die here. The evolution of resemblance in a population sharing this field remains a separate question.
