# Can a single early exchange change a habit hundreds of decisions later?

[Artificial Life](../README.md) · [Plan 33 in the research log](README.md#33--can-a-single-early-exchange-change-a-later-habit) · [Glossary of experiments](../GLOSSARY.md#experiments) · [Read the results](first-exchange.md)

> Two copies of an animal make the same attempt to take energy from a neighbor. In one copy the pump jams on that occasion. We can now follow how one piece of luck affects later habits.

In the [change of neighbors experiment](individuality.md), previously learned action and value weights carried behavioral differences into two fresh contexts. What created the individual differences? Test the effect of a single early outcome in otherwise identical copies of a learning population.

## Find an event without supplying a policy

Use the same [six mobile private learners](exchange-design.md), well funded, with pump cost .006, metabolism .010 and normal transfer. Use eight batches of 512 independent populations. Training and continuation seeds in batch order are respectively 129001 + 2i and 129002 + 2i, starting with i = 0. Follow the individual in slot zero through its first 128 actions. Look for the **first** step on which all the following occur.

- This body and another have swept contact with each other and with nobody else.
- Exactly one of the two tries to withdraw and the other leaves its pump idle.
- The request transfers energy under normal physics.

Earlier interactions can include offers, simultaneous attempts and contacts with several bodies. Classify a qualifying step as a withdrawal by the focal body or a loss to its counterpart. Both movements and both commands are chosen privately in the real shared world. The two groups are self-selected. Compare treatments **within** each group. Record every event time and every world without an event. Draw no conclusions about never-qualifying lives.

## Four copies at the same decision

Branch after all actions are committed and before energy is settled. Either let the transfer through or set just the outgoing extraction request of the active pump to zero for that tick. Keep the effort charge in both worlds. A successful withdrawal transfers .055 from the payer and credits .0495. A blocked one leaves the two bodies in exactly the same places, with the withdrawal cost still paid. Every other transfer proceeds as before. Other organisms sense the true consequences.

Cross this physical intervention with a one-step intervention on the focal body's perceived reserve change. On the next decision, use either the change actually measured in the successful world or that measured in the blocked world. This reading goes into the private learner only. In all four copies save the true current reserve as the baseline for the following step, so there is no compensating error. Thereafter let every body learn freely for a total of 1,024 decisions following the event, including that first feedback decision. Use paired new draws at the same time relative to each event. No additional motor intervention is made.

Call the branches **natural** (flow and an accurate report), **blocked** (no flow and an accurate report), **hidden** (flow with the blocked report) and **reported** (no flow with the successful report). Check the event budgets and actions, and equality of focal weight updates across copies with the same reading on the first feedback decision. Partner energy differs when the flow differs. Keep that difference, since another learner's response could affect the individual later.

## Outcomes

At the first update and after 64, 256, 512 and 1,024 updates, use the same single-decision physical probes as the earlier study. Measure withdrawal probability and expected movement along the bearing at .20, .33, .70 and 1.40 center distance. Also record actual attempts, successful withdrawals, contact rates and net energy in eight successive 128-decision windows. These measures cover subsequent decisions only. Exclude the initiating event from the measured energy return.

Primary tests concern **self-initiated withdrawal**. Predict that the natural branch has a higher withdrawal probability at contact than the blocked branch just after feedback and after 512 updates. Compare natural with hidden and reported with blocked. These comparisons change the reading without changing the event itself. Check how much of the physical contrast remains between branches with a common reading. Compare both signed mean difference and mean absolute difference after 1,024 updates. A large unsigned difference alone could arise from diverging stochastic trajectories.

For the loss group, test the sign of the mean movement response toward the other body at .33 and the probability of trying to withdraw at .20. No particular direction is predicted. An injury during an idle pump action could discourage idleness even if the body never learns to avoid the approach. A stronger pump preference by itself would not show fear.

Report all four branches. Use 8,192 paired resamples of qualifying world indices per group with seed 129043 for descriptive 95% percentile intervals. Report a single intervention in this environment as evidence about one possible cause of divergence. It need not explain most of the variation in intact lives.
