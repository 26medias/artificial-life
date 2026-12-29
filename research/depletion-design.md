# When can a useful memory lead to starvation?

[Artificial Life](../README.md) · [Plan 81 in the research log](README.md#81--can-remembering-a-safe-meal-lead-to-starvation) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory) · [Read the results](depletion.md)

> A safe food can still run out. We can slow down how fast a patch refills and watch whether a stationary animal keeps feeding at the same spot. Hunger and injury are separate causes of death here.

In a first [transfer to spatial feeding](roaming-design.md), one controller lived longer on slowly replenishing ground when we blocked its recall. We followed one anchored body that kept choosing the same harmless tip. It took a full meal once, then took 1.25 units each step while spending two. It died with food elsewhere in reach. A matched body with recall blocked survived.

This example suggested a mechanism. Remembering the effect of a material can protect the body from injury and still concentrate demand in a small part of the environment. **Does the effect of recall on survival change when a single repeatedly used cell can cover maintenance?** If depletion matters, moving while feeding or transporting the resource itself could reduce this change.

## What stays fixed

Use the eight [immediate controllers](hunger-design.md) without further training. We saw results from training seeds 187101 and 187102 when choosing this question. Show both separately. Use the other six fits for the estimates. Give each one four new batches of 256 independent worlds with seeds 190101–190104, for 48 decisions each. Keep 190001 for execution checks. Use the same starts, ground, sensor noise and draws at every comparison. Each world begins at full stock with a single body.

Use the four equally spaced tips, 1.2-unit reach, periodic 8 by 8 ground, six materials, partial sensing and [metabolic rules of the transfer](roaming-design.md). All tips measure the local spectrum. The controller has no direct measure of available food or cell identity. It can experience the effect of intake on its reserves. In the intact condition it can retrieve past sensory associations. When recall is blocked, set the retrieved vector to zero for both the regulator and the scoring of each tip. Continue to write records and measure both reserves as usual. Preserve the action draw in each pair. Never feed the measurement of repetition to the organism.

## Change what a return can provide

Each opening demands five units from a single cell. After each decision restore a fraction of the gap between remaining stock and five units. Use fractions .125, .25, .375, .4, .425, .5, .75 and 1. Repeatedly emptying one cell then supplies .625, 1.25, 1.875, 2, 2.125, 2.5, 3.75 or 5 units per decision after the first. At .4 this just covers the metabolic cost. A body can still starve if it waits. No discontinuity in the population average is required.

Test both a body that stays anchored while opening a tip and one whose center moves to the chosen contact point. Repeat .25 and .5 with transport. After replenishment shift the stock field by one cell along the first spatial axis with periodic boundaries. Keep material spectra and injury effects fixed in space. Transport moves the depleted area away from an anchored tip while preserving total food at the instant of the shift. It can also move depleted stock under another tip. Compare trajectories with and without transport through the first difference in intake. The body has no signal announcing a change in supply.

## Comparisons

Time alive is the number of decisions survived, including zero for death on the first action. For each body and supply, measure the difference in mean time alive with intact versus blocked recall. Define the **main comparison** on stationary ground as the change in this difference from .25 to .5 for the anchored body, minus the same change for the mobile body. Compare that result with the change under transport. Report all component levels, the survival fraction at 48 decisions, food, damage, deaths by cause and attempts per starting body. Check that moving stock cannot change any action before the first difference in intake.

Count a run if a body opens a tip on at least four consecutive decisions, always contacting the same physical cell and receiving a positive, harmless meal. Count whether a body ever achieves that run and whether it dies of starvation alone at the end of such a run, including the fatal meal. Separately count runs defined by repeating a motor command in place of cell identity. Report the number of positive meals below maintenance and the number on directly repeated cells. Use all starting bodies as the denominator. A sequence before death is descriptive. The interventions on recall, supply, movement and transport establish the effects of those changes.

Compute all contrasts within each fit. Give the six follow-up fits equal weight. Use 32,768 paired resamples of whole fits and seed 190201 for pointwise descriptive 95% intervals. The inference is conditional on this world sample, motor geometry, learned policy family and fixed reserve dynamics. No inherited capacity or lifelong change of synapses is being tested.

## Check for survival on borrowed time

We added this check after seeing the first three short runs. It leaves the 48-step test and its estimates unchanged. With .375 replenishment, a body continually feeding from one harmless cell spends .125 more energy per step than it receives after the first meal. A full reserve can hide that deficit for most of a short trial.

Continue each matched trajectory to 192 decisions without changing the controller, body or settings. Verify that every action, death and balance in the first 48 steps exactly reproduces the short trial. Report changes around .375, .4 and .425. Separate the first three policies from the five later fits for this additional comparison. These are longer observations of the same bodies. They do not supply independent training runs or a second sample of worlds.
