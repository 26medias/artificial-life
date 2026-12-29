# Did the organism need a trial of the other motor?

[Artificial Life](../README.md) · [Plan 68 in the research log](README.md#68--can-a-rule-learned-by-a-stationary-feeder-guide-a-moving-animal) · [Glossary of learning](../GLOSSARY.md#learning) · [Read the results](transfer-choice.md)

> A rooted animal picks a feeding valve. A moving animal picks a steering skill. Both can remember which option they just used and how much they ate. That common experience lets us try the same decision rule in two very different bodies.

In the first two pairs of the [transfer experiment](transfer-choice-design.md) a selector trained in a stationary body had trouble when scraping became useful. Late use of the rough-trained motor stayed below 5% with the original feedback scale, and exceeded 99% when intake readings were divided by two. Can the learner respond to evidence that it fails to collect? Specify this follow-up after those two pairs, before inspecting the remaining six.

## Create a common history

Use all eight pool selectors and the corresponding steering networks. Use CPU, 256 new starts for each pairing, seeds 178501–178508. Use a common [draw table](../alife/learning/windows.py) for each pairing. Start with a smooth disk for 20 bouts of 32 ticks. Use the original measurement scale throughout. Change to a rough disk with no other change, then observe 12 more bouts.

Record the probability and use of the rough-trained motor, food, private signals and the time of the first use. Measure the fraction of lives in which that motor is never tried during those 12 bouts. The disk moves only through the usual physics. Both steering networks see the current optical and surface readings.

## Impose a trial and change its reported outcome

1. **Free.** Leave the controls alone.
2. **Trial.** Force only the motor index on the first bout after the change. Use the rough-trained motor. Let the selector and both timescales of movement operate normally from then on.
3. **Same trial, different report.** Repeat exactly that imposed movement on the new rough disk. Only when the next choice is made, replace the intake reading with what this body would have received had scraping stayed ineffective. To obtain this reading, run a copy of the same checkpoint through the same forced motor for 32 ticks with the disk still smooth. The steering network can react to the surface it actually encounters in that copy. Transfer only the scalar mean intake. Both rough trials must still have identical physical and private state before the substitution. The first trial is imposed in both copies, so the selection network in both gets the same index.

The primary outcome is the probability of choosing the rough-trained motor **on the first free decision after the imposed trial**, actual report minus substitute. Also report actual and substitute meal amounts, the fraction with a higher probability, subsequent intake over the remaining 11 bouts and intake over all 12. Compare the trial with free behavior. The imposed trial can change motion and the ground as well as experience. The report substitution isolates a feedback effect at the same physical checkpoint.

## Remove a possible source of persistence

Before any decision on the changed surface, separately zero the private concentrations or the recent input history behind the pool selector. Preserve the other channels including the last index and the actual pending food credit. The next decision consumes that last feedback as usual. Let each body choose freely. Report the first probability, frequency of going without a trial, subsequent choices and intake. Both interventions can create combinations of internal readings that rarely occur naturally.

Show the two development pairs separately. Give descriptive 95% pointwise intervals over 32,768 resamples of the six remaining matched pairings with seed 178551. A response to a forced trial would tell us the gate can use at least one artificially supplied experience. It cannot establish that organisms discover how to conduct the test themselves.
