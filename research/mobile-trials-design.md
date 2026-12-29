# Does inherited sampling help in a new body?

[Artificial Life](../README.md) · [Plan 73 in the research log](README.md#73--could-a-stationary-feeder-teach-a-moving-animal-to-explore) · [Glossary of worlds and bodies](../GLOSSARY.md#worlds-and-bodies) · [Read the results](mobile-trials.md)

> A circuit evolved in animals that never moved and chose between two feeding filters. We put it in charge of choosing how to steer. Can a tendency to give an old option another try survive a change of body and task?

In the first 16 matched populations of the [selection experiment](prospecting-design.md), a lineage that had experienced hidden improvements tried the previously poor filter more often than a lineage with the same average opportunity fixed at birth. Trying everything was easy for randomly initialized founders. Using the outcome to improve a later choice was harder.

Do any of these differences help a moving body? We have already studied the [mobile motors](abrasion.md), their [control by a private actor and critic](bouts.md) and [transfer from a trained stationary selector](transfer-choice.md). This test uses the complete newborn cohorts from the filter experiment. At the time of specifying it, the first selection block and part of the second have run. No inherited circuit from that experiment has steered a mobile body.

## Exchange everything except the choice rule

Use all 256 newborns of all 64 populations in each treatment, plus their original founders. Transfer only the 33 parameters of the recurrent circuit. Reset its activity. Do not fit anything on mobile experience. Each body now has directional vision, local surface measurements and two neural steering policies. These policies were selected separately for food when pushing a disk opens the ground or when it has no effect. Both can still turn every tick. No rule instructs the body to move the object.

One choice engages a policy for 32 movements. An input of one corresponds to mean intake of .03 per movement, as in the earlier tests. The circuit receives only this reading and the bit for use of each option on the previous interval. A separate steering network receives the current scene. The disk can be displaced on both surfaces. At the change only its ability to expose food changes. The world's state, the body and all its private activity persist.

Within each population, assign all eight motor pairs in the same repeating order, giving 32 individuals per motor pair. New positions, initial headings and motor and choice draws are matched across histories and treatments. Use independent starts across individuals, split into batches with seeds derived from 182101–182104 in evolution block order. Every individual lives alone and faces four tests, each lasting 64 choices.

- **Start.** Scraping has no effect for 32 choices, then opens the ground for 32.
- **Stay smooth.** The initial scene and all disturbances match start. Scraping remains ineffective.
- **Stop.** Scraping opens the ground for 32 choices, then has no effect for 32.
- **Stay rough.** The initial scene and all disturbances match stop. Scraping keeps working.

## Controls

Use all five inherited cohorts at the original scale. Give the rise and fixed cohorts half and twice the numerical meal reading as well. In another control replace each completed meal reported to rise descendants with a constant one. Keep the first empty reading. Include uniform random choice, a separate exponential value estimate for each option using the [previous settings](transfer-choice-design.md), and each of the two fixed steering policies.

Each alternative receives the same starts and random inputs. Verify every choice against its draw, check when reported amounts become available, and check agreement across both branches through the change. Choices proportionally favoring the motor selected on rough ground can still be poor choices in some physical states. Only actual intake counts toward the food comparison.

## Measurements

**Primary test.** For the start condition, measure food during the final 32 choices for rise descendants minus fixed descendants. This compares two selection histories after an opportunity appears. Because the histories can have produced different physical states before the change, also report the contrast after subtracting each lineage’s result on the matched stay-smooth branch. Record the cost on stay-smooth, lifetime and second-half food in all four tests and the difference from always using the same motor.

Measure the chance of trying the rough-trained motor in the first 12 choices of the second half, its use in the last eight choices of each half, and movement of the disk. In stop, also measure the chance of using the smooth-trained motor in the first 12 choices of the second half. Count everyone, including individuals already using the relevant motor. Unlike the stationary experiment, scraping can change the physical scene and the payoffs of both options before the new motor is tried.

Average within population first. Use equal weights on the 64 populations with 32,768 matched resamples of entire populations, seed 182201, for descriptive pointwise 95% intervals. Show all four evolution blocks and results across the eight fixed motor pairs. These populations share the same eight pairs of steering networks. The intervals describe variation over selection histories conditional on those motors. A benefit in the primary comparison would establish a difference between inherited rules in a particular body. It would not imply that the rules evolved under mobile conditions, beat a fixed motor, or generalize to every scale.
