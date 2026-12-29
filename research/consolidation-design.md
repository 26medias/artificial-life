# Can a neural signal regulate when a body should forget?

[Artificial Life](../README.md) · [Plan 28 in the research log](README.md#28--can-an-internal-signal-regulate-when-a-body-should-forget) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory) · [Read the results](consolidation.md)

> Forgetting an old way of moving can help just after the controls change and cost food the rest of the time. A small neural network in the animal controls signals that can make old movement lessons fade faster or slower.

A [private motor policy](motor-learning.md) worked well until its mounting reversed. A small, fixed decay in its weights helped it recover at a cost in stable worlds. [Populations evolved different retention rates](learning-ecology.md), yet one lineage won direct competition in both environments. Now give the same individual a way to adjust retention using only its experience.

## What is learned across lives?

Keep the eight-direction motor, concentration ring, aperture, passive energy intake and private actor and critic from the single-body study. Every private coefficient and trace starts at zero. At every decision, encode eleven measurements into six tanh units. The measurements are nine stock samples divided by .05, the last change in reserve divided by .05 and clipped to [−2, 2], and the previous private critic prediction. Absent history at birth is zero. A decoder with sixteen hidden units tries to reconstruct the eleven inputs.

Use the three most recent embeddings and two previous private concentrations as input to a sixteen-unit tanh network. Each of its two outputs is passed through a sigmoid to give a secretion rate in [0, 1]. In the main case the concentrations decay by multiplication with .58 and .96. Each concentration inhibits secretion into the other pool. Uptake (.63 and .19) acts on remaining capacity after decay. The [kinetics](../alife/neural/regulation.py) operate at every decision. A linear readout of the new concentrations followed by a sigmoid gives a value q. The fraction of the old private actor and critic weights kept at this update is .75 + .25q. The readout starts with weights +4 and −4 and bias 3. This is an imposed link between physiology and plasticity. The two pools have no emotion labels.

Compare three models, with matched initial weights.

- **Leaky** uses the two fixed pools above.
- **Direct** overwrites the two internal values with the current drive and has no mutual inhibition. Previous values are still network inputs. This preserves recurrent feedback, frame count, readout and parameter count.
- **Fitted** starts with the leaky kinetics and learns four scalar parameters governing decay and uptake. Inhibition stays fixed.

No shared weight can set a direction, change the energy reading for the private learner or write a preference directly. Neural regulation can only change retention. The [controller](../alife/experiments/regulated_motor.py) receives no angle, planting location, accident flag, clock, task label or field beyond the receptor samples.

## Training

In each 256-tick life choose with equal probabilities a stable motor, a single half-turn before a uniformly drawn decision from 64 through 191, or an independent half-turn with per-tick probability 1/96 after the initial decision. Use fresh worlds every update. Optimize the shared encoder, regulation network and readout with the log probabilities of the actions sampled by the private actor. Differentiate through the private updates. Movements and physical measurements lie outside the gradient path. The training return uses actual net energy divided by .05, with discount .98 and advantage trace .93. Fit a separate baseline to returns with coefficient .25 using detached readings and concentrations. Add .025 times mean squared reconstruction error. The baseline and decoder have no action output. Use Adam at .009, clip gradient norm at one, 384 independent worlds per batch and 320 batches. Keep the last update for every run. Seeds 119023, 119041, 119053, 119069, 119081, 119093, 119107 and 119123. Use paired starts, draws and body variations across the three models.

An excluded leaky pilot (119003, 80 batches) informed the choice of comparisons. In 384 CPU worlds drawn with 119007, the regulator's mean retention was about .996 before an unexpected reversal at tick 320. The lowest population mean in the next 30 decisions was .898. Mean net energy in the last 80 of 640 ticks was .0230 with reversal, .0228 without. A quarter-turn also elicited a drop in retention. These observations are exploratory. Neither pilot seed is used for the study.

## Frozen tests

Use 2,048 fresh paired worlds with seed 119151 and batch index zero. Evaluate decisions 0 through 639 with unchanged replenishment, reserve and geometry. Test a stable body, one reversal at decision 320, one previously unseen quarter-turn at 320, repeated reversals with independent probability 1/128 after birth, and a reversal at 320 on a body moving at .075 instead of .13. Compare net energy per tick over the full life, over ticks 320–639 and in eight successive 80-tick windows. The movement implementing the change can first affect feedback one step later. In stable and single-reversal cases record mean retention and pool trajectories and measure the decrease relative to the stable twin over decisions 321 through 352 inclusive.

Compare against fixed retention of 1, .999, .998, .996, .994, .992, .99, .985, .98, .96 and .94. The private learning rule and action draws are identical. No fixed policy is fitted. The grid is chosen in advance. For the main comparison give stable and single-reversal worlds equal weight and use each world's average net energy per tick over ticks 320–639. Compare to .99 from the prior study and to the **largest across-world mean** among the eleven fixed rates for this mixture, giving the fixed competitor the benefit of hindsight. Also show its best separate rate for each environment. Do not choose a rate separately per world.

## Does timing matter?

Use three sets of interventions. All start at birth unless explicitly time-limited. The private updates continue to use the real energy changes.

1. Record intact retention on the stable and reversal branches. Replay the stable twin's schedule after reversal and the reversed twin's schedule in a stable world. Check identity replay. Also replay the changed body's own schedule shifted forward by 80 ticks using a circular shift of the final 320 decisions only. This preserves the post-change multiset. For a timing control on the same body replay the stable twin's schedule only during the first 32 updates that can sense a change. Outside that window let the living regulator respond freely.
2. At the regulator's input only, suppress the reserve change, previous prediction, local field array, or all inputs. Leave the real local array available to the actor and critic. Retest stable and reversed bodies. Suppression can be outside the training distribution.
3. Under repeated reversals replay the retention history of a different individual, moving every world's tape to the next one cyclically. This preserves the distribution at each time while uncoupling each body from its own experience.

Primary questions for the leaky model are whether it beats the best constant on the equal mixture, whether the changed body does worse on the stable twin's schedule and whether the changed body does worse when the same retention values are delayed. Expect all three. Compare leaky against direct on the mixture without predicting the sign. Other comparisons are diagnostic. A replay effect identifies the consequence of using a different retention schedule, not the meaning of any particular hormone.

Report all eight independent training fits. For policy comparisons average paired worlds within each fit and use 32,768 paired bootstrap draws over fit indices (seed 119167). Intervals are descriptive, conditional on the fixed paired worlds and the grid. Archive per-world outcomes, time curves, retention measurements, fit histories and interventions. Before interpreting the training results check the isolated rollout against the production engine and exact replay in the tested backend.
