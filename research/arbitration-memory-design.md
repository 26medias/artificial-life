# Does the gate carry a memory of its earlier surroundings?

[Artificial Life](../README.md) · [Plan 64 in the research log](README.md#64--can-an-animal-learn-when-to-trust-its-nose) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory) · [Read the results](arbitration.md)

> One part of a brain uses odors to recall what happened in daylight. Another proposes a move without making that link. A third part decides how much each proposal counts. Does it learn when an otherwise useful skill is unreliable?

The [development test](arbitration-design.md) gave a weight of .308 to the acquired map in an isolated life, .014 in a crowd and .842 during free drift. This prompted a question about mechanism. Does a history of living in a crowd still suppress use of the map once the local surroundings are identical? Specify this test after the first motor and before examining the other seven.

## Identical future inputs

Run 2,048 isolated recipient lives through 48 daylight decisions and 48 dark decisions for each fitted gate and motor. Record the gate inputs and outputs, proposal disagreement and actions. Replay just the gate on this sequence, checking the intact reconstruction. From dusk onward compare the following combinations of internal state from independent donors, each of which has lived for exactly 48 decisions.

| Concentrations at dusk | Last three sensory summaries at dusk |
|---|---|
| Isolated donor | Isolated donor |
| Crowded donor | Isolated donor |
| Isolated donor | Crowded donor |
| Crowded donor | Crowded donor |

Use one additional set of 2,048 isolated lives. Generate 512 crowded worlds and use the first 2,048 surviving founders in world and slot order. They are not selected by any signal or reward. Late births are ineligible. Donors can share a world. Treat the motor as the unit of replication. For a given recipient and controller the same two donors supply all four combinations. The phases coincide. Both gates update every tick, so the previous secretion is overwritten before use.

Keep both motor histories, sensory maps, recipient feedback and all future input summaries fixed on the original recipient trajectory. No action drawn from a changed gate is executed in this diagnostic. The total variation change in a mixed policy equals the absolute change in weight times the disagreement between the two original proposals. This holds because mixtures are linear in probabilities.

## What to measure

Average weight on the first (linked) proposal over the first twelve dark decisions. The primary contrast is the effect of replacing only the four concentrations of the pool gate with a crowded donor's concentrations, averaged over both sources of input history. Report as isolated minus crowded. A positive value supports a persisting reduction from the crowded state. Also report the history contrast, the interaction, the full replacement and changes in action probabilities. Show the time course over 48 decisions and the absolute changes even when signed effects cancel.

Use the direct gate as a negative control. Swapping its zero concentrations must have exactly zero effect. After three shared inputs every donor effect on this gate must disappear. A difference in later behavior when changed actions are actually executed could persist through other parts of the brain and body. This test concerns the gate itself.

## Act on the changed state

In a separate branch rerun the night for each recipient with the complete gate state of its isolated or crowded donor. These decisions change subsequent experiences. Compare net gain, injury, gains and moves per 1,000 decisions. A persistent gate signal alone cannot show a benefit. Transplanting private signals is an experimenter intervention. It does not mean organisms can read another body's internal state.

For each motor in order use seeds 174901–174908 for recipients, 175001–175008 for isolated donors and 175021–175028 for crowded donors. Use matching schedules for the pool and direct networks. Keep the first motor separate and draw 32,768 matched resamples of the other seven motors (seed 175051) for descriptive 95% pointwise intervals.
