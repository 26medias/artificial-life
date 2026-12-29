# Can a rule for choosing how to feed transfer to a different kind of body?

[Artificial Life](../README.md) · [Plan 68 in the research log](README.md#68--can-a-rule-learned-by-a-stationary-feeder-guide-a-moving-animal) · [Glossary of learning](../GLOSSARY.md#learning) · [Read the results](transfer-choice.md)

> A rooted animal picks a feeding valve. A moving animal picks a steering skill. Both can remember which option they just used and how much they ate. That common experience lets us try the same decision rule in two very different bodies.

A [private actor and critic](bouts-design.md) changed how often a moving organism used two steering networks. The early runs showed slower adjustment to the loss of a benefit than to its appearance. The first run also favored a single fixed motor over private learning on lifetime food. Can a rule learned in an organism without locomotion improve that choice?

This is a transfer test. The starting choices of both bodies are designed or pretrained. The shared network will learn solely from a stationary organism. No mobile trajectories, motor weights, optical inputs, material names or environment labels enter its training. We know how the mobile world works and have seen early measurements. The engineering of the interface, test distribution and comparison rules reflects that experience.

## Learn in a flow

A stationary body receives a fresh array of concentrations at eight inlets on every tick. Each inlet carries three independent bands, each drawn as a uniform random number in [0,1) raised to the fifth power. The body has three fixed filters. Each filter opens the inlet with the strongest reading in a different band. One inlet opens per decision. The body takes in **all** bands at that inlet.

Intake equals a background plus a coefficient times the concentration in the currently usable band. Draw background uniformly from [.05,1.05) and coefficient from [.6,3.4) independently per life. The usable band starts uniform and changes after each decision with probability .04, moving uniformly to a different band. The receptors reveal every concentration and the preceding intake. The useful band and the conversion parameters are hidden. Neither age nor the change is signaled.

Use the same [selector](../alife/neural/choices.py) at each option, with a separate private state and shared weights. Each decision starts with two readings per option, a bit indicating whether that option was used and the body's last intake. Both start at zero. A 20-unit tanh network reads three frames and four concentrations and produces four secretions. [Accumulation, decay and inhibition](../alife/neural/regulation.py) update the concentrations. A common linear score of the four concentrations, centered at .5 and scaled by six, supplies each option's logit. Draw a choice from the softmax. The score weights begin at zero. Neither weights nor input sizes depend on the number or order of options.

In a matched **direct** network the prior concentrations are zero and the score reads current secretion. It sees the same three frames. A separate critic uses the previous intake and the mean and maximum of each channel across options. Stop gradients at the critic inputs. The critic serves only during training.

Train on CPU with two threads for 320 batches of 256 new 48-decision lives each. Optimize [individual actor and critic losses](../alife/learning/returns.py) with discount .93, trace .85, entropy weight .01, critic weight .25 and intake centered by subtracting 1.2. Use Adam at .009 with gradient norm clipped to one. Use the last update. Initialization and [sampling windows](../alife/learning/windows.py) use seeds 178101–178108, shared between the two networks in each pair. A separate 180-update development run on seed 178048 raised average training intake from 1.19 to 1.56 in the stationary body. No trained rule has operated the mobile body at the time of this design.

## Test with all shared weights frozen

For each pair of fits run every condition with a common start and sequence of disturbances, allowing subsequent actions and experiences to diverge. Measure intake, choices and proposed probabilities. Check first-decision agreement for equal initial preferences.

**Stationary.** Test in 1,024 fresh flows of 80 ticks at each of five settings. Use the training distribution, two or five bands instead of three, or three bands with a stable or rapidly changing (.18) usable band. Use seeds 178201–178208 in fit order. Measure intake per step and the probability of using the filter matched to the current band. A matching filter maximizes intake for a given array. Other filters can select that same inlet. The observer may calculate this reference after the choice.

**Mobile.** Pair the eight fits in order with the eight [pairs of steering policies](abrasion.md). Match the [two change orders](bouts-design.md) in new worlds, 256 starts for each, seeds 178301–178308. The body sees the optical and surface arrays and turns every tick. The choice network selects one of the two steering policies every 32 ticks. Give it the preceding interval's mean intake per tick divided by .03, the same units used by the private actor and critic. Each life has 20 intervals with one surface effect and 60 with the other. Retain everything except that effect at the switch. Test the trained pool model at half and twice that input scale as well.

Compare both learned models with the following alternatives in each body.

- The [private actor and critic](../alife/neural/repertoire.py) used in the original mobile test, with actor .8, critic .4, retention .96, no discount or traces and initial weights zero.
- A separate exponential mean for each motor, initialized at one. Update only the selected mean halfway toward the preceding intake, then sample with softmax inverse temperature eight.
- An independent uniform choice on each occasion.
- The trained pool model with a constant reading of one in place of the experienced outcome after each choice. It retains its own action history. Its first frame remains zero.

Also compare lifetime mobile intake against each fixed steering network and the better of those two mean totals in hindsight for each order and pair. This is a stronger control than a fixed choice across both orders. A better response to change can still have a cost in stable intervals.

## Estimate

The primary contrast is **mobile lifetime intake with the transferred pool network minus intake with the private actor and critic**. Average equally across the two orders within each pairing. Mark the first pairing separately because its steering networks were used in earlier development. Report every pairing. Average the other seven and use 32,768 matched resamples of whole pairs (seed 178401) for descriptive pointwise 95% intervals. Use the same split in the stationary results. Show comparisons to direct and simple rules, early and late preferences and scale dependence. Distinguish transfer of a trained rule from its private changing state. This design cannot establish that concentration dynamics are necessary for transfer or that a general ability to learn emerged without a shared interface.
