# Can an individual learn how to use its own body?

[Artificial Life](../README.md) · [Plan 26 in the research log](README.md#26--can-an-individual-learn-how-to-use-its-own-body) · [Glossary of learning](../GLOSSARY.md#learning) · [Read the results](motor-learning.md)

> Imagine figuring out which muscle moves you toward food just before the muscle starts pulling the other way. Each animal has to learn its controls from the consequences of its own actions.

The [pursuit study](pursuer.md) exposed a limit of pretraining a movement policy. A response that kept organisms safe against a passing surface could be costly against a faster, turning pursuer. The animals updated private predictions about contacts, but the rules translating those predictions into movements had already been learned before birth.

Here each body starts with **zero movement weights**. It senses local concentrations and its own reserve. We ask whether changes in that reserve can teach the individual to use an unfamiliar motor. Can it keep learning if the same command suddenly has a different effect? Does forgetting help?

## A hidden difference in morphology

Start one organism in a continuous 4.8 by 4.8 periodic habitat with a 24 by 24 field of renewable stock. Place eight receptors on a circle of radius .16 around the body and one at its center. All measure local concentration by linear interpolation. An aperture passively consumes up to .065 units in the cell reached by each step. The cell restores .03 of its deficit before consumption. Stock limits vary smoothly, with maximum .12. Basal expenditure is .025 and active movement costs another .004. No movement target, route, reward for walking or label for a desirable reading is provided.

The body can rest or request one of eight equally spaced motor commands. Full motion covers .13 units. The mounting angle differs between individuals by a uniform random multiple of 45 degrees. The brain has no access to this angle, coordinates, compass heading, velocity or a clock. The [physical receptors](../alife/habitats/basin.py) can also measure surrounding bodies, contact and scent. The simple controller here uses just the local stock array and bodily energy. There are no other bodies or chemical deposits in this test.

## Private learning

Use an [actor and critic](../alife/neural/reinforcement.py) with accumulating eligibility traces. At a decision the body observes its change of reserve over the previous step in units of .05. Subtract the preceding critic estimate and add .8 times the current estimate. Multiply the result by the previous eligibility traces to update the actor and critic with step sizes .25 and .10 respectively. Both vectors have a norm cap of eight. The trace carryover is .8 × .65. The actor trace adds the chosen action's features minus the probability-weighted mean of the features. The critic trace adds a constant, center reading and mean peripheral reading, with concentrations in units of .05 and all three divided by three. There is no eligible action at birth.

The [ring of receptors](../alife/neural/ring.py) supplies eight contrasts around the mean, divided by the square root of their squared norm plus .0125 squared. For each heading use the whole vector, starting at that command's ring index and proceeding cyclically. The same eight coefficients score all headings. This assumes that the motor commands are arranged around a circle in the same order as the sensors. It does not determine which offset is useful or the sign of any weight. A ninth weight multiplied by .35 controls rest. Choose with a softmax. In an untied control give each command its own eight weights on the unshifted contrasts. The actor then has 65 weights. No policy or critic parameters are trained across individuals.

An optional retention factor multiplies the two weight vectors just before adding the new update. This is an imposed forgetting mechanism. A retention of one leaves the weights unchanged apart from learning. All rules and learning rates are fixed for the duration of a life.

## Excluded pilot and comparisons

In an engineering pilot with 192 individuals and seed 115007, mean net intake per tick in the last 80 ticks before a reversal at tick 320 was .0246 with full retention. It fell to −.0249 over the last 80 of the next 320 ticks. Two individuals ended with positive net intake over that window. With retention .99 the corresponding means were .0185 and .0185 and all 192 ended positive. We also inspected rates .996, .98, .96 and .92, other traces and the untied control. Use the primary comparison below on independent worlds. The pilot is excluded.

Use 1,024 independent lives with seed 115039. Match resource fields, initial orientation, position and uniform action draws across all conditions. Give every individual 24 units initially and capacity 64. Disable reproduction and set the age limit above the 640-tick horizon. These stores prevent starvation or clipping even at the extremes of the action and intake budget. At tick 320 branch each individual with its field and private state into two futures. Keep the mounting angle or turn it by 180 degrees. The decision at tick 320 can still update weights from the last transition before the change. There is no announcement of a change.

Test retention 1, .996, .99, .98 and .96. Include the untied control at 1 and .99. Also use a zero-weight actor with learning disabled. Under full retention repeat the reversal after clearing the actor alone, the critic alone or both. Clearing one component includes clearing its eligibility and clearing the corresponding previous prediction for the critic. Clear the pending transition when resetting both. These interventions provide information about timing which the ordinary policy does not have.

The primary contrasts are the difference between .99 and full retention in net change of reserve per tick over the final 80 ticks of the changed and unchanged lives, and their difference. Predict that decay helps after reversal at the expense of stable performance. Measure movement, uptake, mean absolute prediction error, maximum choice probability, actor norm and the fraction of lives with a positive balance in each 80-tick window. Measure action alignment separately with a standard probe. Present one high tip and seven low tips for each bearing, freeze learning, and project the expected physical movement along the high tip. This analysis uses the true mounting angle. The organism never receives that projection.

## Is the mapping personal?

Save the individual actor at the tick 320 boundary before the change. Install only those weights in a fresh body with 1.65 units of energy and capacity nine. All traces, previous readings and critic weights start empty. Disable learning. Use 1,024 fresh habitat draws with seed 115061 and follow survival for 192 ticks. Compare reusing the original mounting angle, reversing that angle and erasing the weights. Repeat on a slower body with speed .075. The primary transfer contrast is mean ticks alive with the original angle versus its reversal for the full-retention tied learner at speed .13.

Use sixteen consecutive blocks of 64 independent paired worlds. Report all block differences and descriptive 95% percentile intervals from 32,768 paired resamples of these blocks, seed 115079. Archive each individual's window measurements, learned motor weights and transfer outcomes. The design tests one specified family of motor variations. Transfer is an experimental transplant of a private policy. It is separate from genetic transmission.

## Correction during the first run

Before interpreting the movement tests we checked the energy ledger in the full-retention transfer. All 1,024 matched bodies and **all** reversed bodies lived the full 192 ticks. In one reversed life the body paid more than three units less than the minimum expected maintenance over the preceding 191 ticks. The original open field collected movement and maintenance only out of the reserve **before** feeding. An exhausted body could pay less than maintenance, collect a tiny amount of stock, and remain alive. The smooth positive stock limit and continuous replenishment made survival uninformative. The sum of energy still balanced, which is why conservation tests alone missed this.

Keep this first transfer and its planned duration comparison. Reproduce the old convention only inside this experiment. Correct the habitat to reserve costs before voluntary or involuntary transfers and then collect any unpaid cost from incoming food and energy before deciding survival. Outgoing transfers still cannot spend that income. Add a regression test for starvation with positive but inadequate intake. The 640-tick acquisition trials cannot reach this boundary even with zero intake. Their design is unchanged.

Repeat both transfer tests with the corrected accounting as a separate comparison. Keep every original policy, mounting angle, habitat seed, starting reserve, cost, speed and duration. Verify the two conventions match until the affected boundary on a small synthetic example. Report both results. The correction was motivated by the failure on the first full-retention record. It is not an independently specified replication.
