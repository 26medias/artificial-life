# Would a parent's warning help a newborn?

[Artificial Life](../README.md) · [Plan 112 in the research log](README.md#112--would-a-parents-warning-help-a-newborn) · [The original colony](../ECOSYSTEM.md) · [Glossary](../GLOSSARY.md)

> Imagine a baby born where its parent was bitten. Passing on the color of the visitor might save the baby from finding out the hard way. What if a different visitor bites by the time the baby arrives?

## How we got here

While making the original [colony](../ECOSYSTEM.md) easier to follow, we looked for a family where a single warning made a visible difference. We tried world numbers 1–214, including more than one child in some worlds. In world 95 the parent of newborn 36 had been bitten by a coral visitor. Putting that color into the newborn's memory prevented a bite during the next 100 steps. Changing which visitor could bite at birth reversed the outcome.

That family was **chosen after seeing what happened**. We then tried 512 more worlds (20001–20512). In the 497 that qualified, copying prevented a first bite in 48 worlds and introduced one in 8 when danger stayed the same. After the switch it prevented one in 14 and introduced one in 27. We designed the following check after seeing those counts. Neither set contributes to the new estimate.

## A new set of colonies

Start 2,048 fresh worlds numbered 30001–32048 with the standard 20 founders of the original [colony engine](../docs/ecology.js). Keep the usual five trained movement networks, mutations, perception, resource competition and last-bite memory. Initially only coral visitors can hurt a forager. Contacts with dangerous visitors have an 80% chance to hurt.

Run each colony to step 240, the earliest possible birth. Among newborns with a parent that has a recorded bite, select the one with the lowest identifier. Keep a count of excluded colonies without such a newborn. Use only information available at birth. Each eligible world supplies **one family** regardless of how many animals it contains. Selection can favor some movement networks. Report results by network as a descriptive check.

Make six separate copies of the world, preserving positions, internal states and the state of the random number generator.

| Visitor that can bite after birth | Empty memory | Copy the warning | Write the opposite color |
| --- | --- | --- | --- |
| Coral | Normal newborn | Coral | Blue |
| Blue | Normal newborn | Coral | Blue |

Only the selected newborn's one last-bite slot changes. The third column of treatments probes whether the **content** of a warning matters. The opposite color is supplied by the experimenter. We never give the animal the simulator's danger setting. All copies can learn from their own later contacts. After movement diverges, visits, competition, other animals' decisions and the order of random draws can also change.

## What will count?

Record whether the focal newborn is bitten at least once in its first 100 steps. Include deaths. Within each condition let the benefit of copying be the empty-memory injury indicator minus the copied-memory indicator. We predict **a larger benefit if coral remains dangerous than if danger switches**. Use the difference between these two benefits, averaged over eligible colonies, as the primary comparison. The two separate benefits and the opposite-color control are secondary. Report how often a warning helps, hurts or makes no difference, including both-bitten and neither-bitten counts.

Express changes in percentage points. For each comparison report a descriptive 95% interval of the paired mean using 32,768 whole-colony bootstrap resamples, NumPy generator seed 112095. Keep all six outcomes for a colony together. Record total bites, feeding steps and whether the newborn is alive at the end as secondary context. A feeding step means a positive intake of either food, regardless of quality. It is possible for an animal to avoid bites at the cost of food.

The simulator already chooses a food direction and which visitor to attend to. The warning affects attention as well as the trained movement controller. Every eligible parent has the same warning, so a rule that always initializes a coral memory would do the same thing. This experiment measures the effect of setting one memory in this population. It cannot show that parents communicate, that copying evolved, or that the animal is generally better off over its lifetime.
