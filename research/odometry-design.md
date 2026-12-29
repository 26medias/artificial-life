# Can a body learn to use its own movement to find its way back?

[Artificial Life](../README.md) · [Plan 100 in the research log](README.md#100--can-animals-use-their-own-footsteps-to-find-the-way-back) · [Glossary of senses](../GLOSSARY.md#senses) · [Read the results](odometry.md)

> A creature measures its own movement with a little error. It can add the movements since each meal to estimate how far it has traveled in each direction. We supply that running total and let a network learn what to do with it.

In the first three follow-up fits of the [continuous transfer](wayfinding-design.md), every individual using the trained exploration regulator on the disturbed plane reached both nutrients. Yet the lower store averaged less than 3% of capacity late in life. A body can find both nutrients and still have trouble going back. Can it learn to use a record of self-motion without being given a turn toward any location?

## The new sense

Keep both continuous fields and the same motor and intake physics. In addition to the local chemical mixture, two store fractions and the two most recent intake pulses, the body senses its own displacement over the previous movement. It measures the displacement through a noisy sensor with fixed axes. Add independent, centered Gaussian errors with standard deviation .02 per component, including during movement disturbances. The body has no reading before the first action. A crossing of the world boundary gives the short physical displacement. Neither world size nor position is available. Stable sensing axes are an assumption of this experiment.

Draw a different rotation of the motor axes and permutation of the commands in every life. Begin with no information about the effect of a movement. After each action, update the mean displacement measured for just that command. For each intake channel, start adding displacements after the first pulse, starting again at zero whenever that channel fires. Store the displacement from the endpoint of the movement during which intake happened. An individual cannot measure the contact point along the path, the center of the source or its radius. These records can drift. They cannot compensate for wrapping by taking a shortcut.

## A supplied memory and a learned motor policy

Give the body three frames of sensory history and four regulated concentrations as before. The frame contains the five-dimensional encoding of the local chemical mixture, both store fractions, both intake pulses, whether each has occurred and two bounded lengths of the private displacement records. The neural regulator sees its previous levels. Passive decay, saturation and inhibition are separate. Feed the current frame and updated concentrations to a value network and a motor network.

Apply the same motor network separately to each command. In addition to the common input it sees whether this command was ever tried, whether it was the last one used, the length of its mean measured movement, and its projection onto the last displacement and onto each intake record. Bound a vector used for projection by dividing it by the square root of one plus its squared length. This representation preserves relative directions when all measurement axes are turned together. It expresses no preferred turn. Supply no route planner, rule about alternating, movement target, desired projection, contact label outside the body's own intake channels or reward for revisiting. Draw an action from the scores using matched random numbers per command.

The direction of an earlier experience may be useful, useless or actively misleading. A local reversal could exploit a recent collision without using longer histories. The primary intervention will preserve motor calibration, the previous movement, the intake history and lengths of both records. Remove **only the two projections onto accumulated movement** at the motor network. The counterfactual individual then continues on its own path.

## Development and tests

Start with the frozen sensory encoder from fit 207101. Train seed 227101 on the disturbed plane in fresh batches of 192 worlds for 192 movements. Use the [actor and critic](../alife/learning/populations.py) with the lower store after a movement multiplied by .1 as the only task reward. Try 600 batches with Adam at .003, discount .98, trace .95, value coefficient .25, entropy coefficient .001 and gradient norm limit one. Monitor the last half of each batch. Test the standard runtime and accelerated execution on matched inputs. Check calibration timing, reset on only the measured channel, rotation and command permutation symmetry, same motor draws across conditions and absence of source information in the sensor. Use the development run to check viability. Record its results and any changes before further fits.

Plan to measure mean lower store on movements 385–768 in new disturbed planes, intact minus the intervention specified above. Use all starting worlds. Include a sign reversal of the projections, a uniform motor and transfer with no further fitting to a volume with six commands. Assess the gap between first acquisition and repeated feeding. A learned policy might use a supplied memory. Even a large effect would leave open how the memory itself could evolve. No survival, reproduction or inheritance occurs in this test.

## Measurements for development

We specified the details below during the first fit, after seeing the improvement in the training curve and before testing a trained actor on fresh ground. The actor uses two hidden layers of 48 units with tanh activations. The value network has one such layer. The regulator has 48 hidden units. Each action gets one independent uniform draw transformed to Gumbel noise. The highest perturbed score wins. Memory, calibration and the environment have no gradients.

Use 96 worlds for each of the plane and volume. Pair the initial positions, fields, sources and motor wiring across steady and disturbed movement and all interventions. Use seed 600,000 above the actor seed for the plane and 610,000 above it for the volume. Prepare matched random draws by moment in blocks of 32 movements. Keep the entire trajectory of 768 movements. Check the first command against all interventions. Check every command in the erase and reverse conditions until the first intake and one subsequent movement have occurred. At that point a nonzero directional record can first affect a decision.

Also zero the measured movement, silence the concentrations at readout, zero the encoded mixture or replace both store fractions by one half. Keep all other paths open. Compare error scales 0 and .12 with .02. Measure the lower store, the proportion of movements with both stores positive, first encounters with both nutrients and [visit intervals](wayfinding-design.md#exploratory-check-added-during-the-transfer-tests). Use the two movement laws separately. The intact and interrupted controllers see different surroundings once their movements diverge. These comparisons test the whole trajectory after changing a signal.

## Development result and fixed follow-up

The first fit completed 600 batches. During the final twenty the lower store averaged 61.54% of capacity over movements 97–192. In the following development results, move limits are longer and all ground, starts and movement axes are new. The network learned only on the plane. All entries give the mean lower store as a percentage of capacity over movements 385–768.

| Development fit 227101 | Intact | Erase direction | Reverse direction | Uniform | No pool at readout | No chemical code | Motion error .12 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Disturbed plane | 61.86 | 5.32 | 5.53 | 2.48 | 61.95 | 62.71 | 32.52 |
| Disturbed volume | 50.86 | 3.36 | 4.00 | 2.64 | 58.19 | 52.61 | 18.68 |

Every intact individual and every individual with direction erased encountered both intake types in these disturbed worlds. The two groups differed in how often they could eat again. On the disturbed plane, 99.05% of late nutrient receipts were followed by the other nutrient within 15 movements with intact memory and 35.25% with the directions erased. In the volume these rates were 92.44% and 28.34%. The regulator may even hurt on transfer. The plane and volume also differ in size and nutrient density. The small tests verified motor permutation, rotation of the sensing axes, feedback timing, resets and agreement between ordinary and captured training and transfer. A CPU audit recovered each contact from the development trajectories.

Keep all methods unchanged. Use the eleven remaining fits 227102–227112, paired with encoders 207102–207112. Keep the development fit in the archive and out of the estimates. No fitting on test worlds or on volumes. The primary comparison remains intact minus erased directions in the disturbed plane on movements 385–768. Report all individual differences. Give individuals equal weight within each fit except for the conditional visit analyses. Give follow-up fits equal weight, using 32,768 paired whole-fit resamples with seed 827201 for descriptive pointwise 95% intervals. Every other contrast is exploratory, including whether silencing the concentrations helps or hurts on the volume.

[Training](../alife/experiments/odometry.py) · [Transfer](../alife/experiments/evaluate_odometry.py) · [Pilot weights](../results/odometry/policies/227101.json.gz) · [Pilot trajectories](../results/odometry/evaluation/227101.json.gz)

## Exploratory analysis after the first four follow-ups

The first four follow-up fits had lower reserves than the development fit on the disturbed plane. In two of them reversing the direction inputs raised the lower store substantially in the volume. Before examining the other fits in this way, add an observer calculation. No changes to fitting, execution, original measurements or inclusion.

Over moves 385–768, identify the nutrient with the **lower reserve before the command**. Use steps with unequal stores, a previous receipt of that nutrient and nonzero distances to both reference points below. Compare the intended movement before external disturbance with two unit vectors.

- Aim back at the endpoint of the last movement that delivered this nutrient, using the accumulated physical displacements with no wrapping or measurement error.
- Aim at the closest periodic copy of the actual source center from the current position.

A cosine of one points straight toward the reference. Record the fraction of decisions eligible, both cosines, how often the references make an obtuse angle and the same alignment measures when the references disagree in this way. Compute them separately for the intact, erased, reversed and uniform conditions on both bodies and movement laws. Use equal weight per eligible command within a fit and equal weight per fit, with pointwise intervals as above and seed 827202. Report a missing estimate if a fit has no qualifying choices. These steps can differ between interventions. An alignment is a property of the path. It cannot establish that the policy knows the center, or that it could follow a route in unbounded space.
