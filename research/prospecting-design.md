# Can individual selection favor trying a costly alternative?

[Artificial Life](../README.md) · [Plan 71 in the research log](README.md#71--can-evolution-favor-trying-a-poor-option-again) · [Glossary of evolution](../GLOSSARY.md#evolution) · [Read the results](prospecting.md)

> One feeding filter is dependable. The other might become much better without warning. Trying it can cost a meal. This world lets us ask whether that gamble becomes more common after many generations of selection for food intake.

When an unused motor became effective, [the old routine supplied little evidence](departure.md). A body can still learn about the opportunity by trying the motor. Each unsuccessful attempt costs a meal it could have obtained another way. Does the timing of hidden changes affect whether whole lineages continue to try?

## What a body can do

Give each stationary body its own flow through eight ports. At each of 64 decisions, each port carries two solutes. Every concentration is a fresh independent uniform draw between zero and one raised to the fifth power. The organism senses all 16 concentrations. Two fixed filter assemblies can each extract one band, opening the port with the largest concentration in that band. A single assembly can be engaged per tick.

The body absorbs .05 plus the selected concentration times the yield of the engaged filter. One of the two bands, randomly assigned anew for each life, always gives a yield of 1.6. The alternative gives .3 or 3.6. Yield changes have no effect on any receptor until the filter is engaged. They have no effect on future flows. Average intake per decision is about 1.03 from the regular filter, .23 from a poor one and 2.27 from a rich one. A poor filter can still win on an individual draw.

## What can evolve

Each individual inherits one recurrent circuit shared across its two filters. It has two inputs at each filter, a bit for use on the previous decision and a copy of the previous meal. Each filter has its own four tanh units with 30% retention, initialized at zero. A shared linear readout times three supplies logits. Sample a filter by softmax. There is no input for phase, age, band identity, habitat type, change or unused return. A first decision has no previous use and no recorded meal. Only activity persists within a lifetime. There is no gradient training.

Start each of 16 separate populations with 256 independent draws of the 33 neural parameters per individual. Use centered normal draws of standard deviation .55. Each population replaces all individuals after a lifetime. Each newborn samples a single parent proportional to that individual's total intake, with replacement. Each synapse and bias independently has probability 1/33 of an additive normal perturbation of standard deviation .18. Clamp initial and inherited weights to ±4. No memory, acquired preference, band profitability or sensory scene passes between generations.

## Separate timing from abundance

Use identical initial genomes, flow and choice draws, parent quantiles and mutation draws across four treatments. The same draws can lead to different experiences once histories diverge.

- **Rise.** In 75% of lives the alternative changes from poor to rich after a uniformly drawn integer from 12 through 52 decisions. Otherwise it stays poor.
- **Fixed.** The alternative is rich for the entire life with probability 37.5% and otherwise stays poor.
- **Fall.** In 75% of lives the alternative changes from rich to poor at the same times as in rise. Otherwise it stays poor.
- **Drift.** Give individuals the rising schedules and sample parents with equal weights regardless of meals.

All four have the same expected fraction of decisions with a rich alternative. Only in rise does a better option become available while the one paying a regular meal remains just as profitable. Fall also involves a change within a life, this time observable through a drop in intake if the rich filter is in use.

Use seeds 180101 through 180104 for 2,000 replacements in each treatment. Keep the entire last newborn cohort regardless of performance. Set aside 180001 for execution checks. Record progress by population over blocks of 100 generations.

## Common tests

Use all 256 newborns from each population with empty memories. Give each a new flow, orientation and choice draws matched across treatments and tests. Use 16 independent repeats per body with seeds derived from the evolution seed plus 1,000. No further selection takes place.

1. Give 32 decisions with a poor alternative. In one copy it stays poor for the other 32. In the other it becomes rich. Check identical choices up to and including the first use of the alternative in the second half. The **primary contrast** is the probability of trying that alternative within the next 12 decisions for rise descendants minus fixed descendants. Count an immediate use, even if the alternative was already in use. Include every body. Also report whether a body preferred the regular band before the change and whether it uses the newly profitable band late in the second half.
2. Compare total meals in these worlds, in worlds rich from birth and in fresh worlds following each of the three timing laws. Estimate the cost of unsuccessful trials from the meals the regular filter would have obtained in the same flow. Calculate this quantity outside the controller.
3. Replay the poor-world choices in the rising copy, giving the rich return when due but continuing to report the poor meal. The intake difference from ordinary rising lives measures the value of responding to the new information with future actions. This works because actions do not affect subsequent flow. Compare a single imposed use of the alternative after 32 decisions in both copies. Measure the difference in the probability of using it on the very next decision.
4. Include fall, drift and the original unselected founders in the tests. A high trial frequency alone could reflect indiscriminate sampling. Seek a cost when the alternative remains poor, a gain when it becomes rich and a response to the evidence.

Average over lives **within** a population first. Pair each population with the corresponding population under each other treatment. Show all four seed blocks. Use pointwise descriptive 95% intervals from 32,768 matched resamples of the 64 populations, seed 180201. Independent flows, mutations and parent lotteries distinguish populations within each block. Trials of related individuals are repeated measurements. An advantage here concerns a finite family of foraging schedules. It would not establish conscious planning or the value of the same rule for a moving body.
