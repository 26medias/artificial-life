# Can experience with one neighbor guide behavior in a moving crowd?

[Artificial Life](../README.md) · [Plan 36 in the research log](README.md#36--can-markings-tell-an-animal-which-neighbors-to-approach) · [Glossary of senses](../GLOSSARY.md#senses) · [Read the results](markings.md)

> Some neighbors can give energy on contact, others can take it. The animal sees markings and learns what has happened at each touch. Exchange the markings while everyone keeps moving to find out what the animal recognizes.

A [previously trained navigator](approach.md) learned to approach familiar beneficial materials and to withdraw from familiar harmful ones. Those materials disappeared on contact. Test the same five trained networks in the [open field](../alife/habitats/basin.py), where several mobile bodies persist, occlude one another and can exchange energy repeatedly. No retraining. We ask whether private experience with particular **visible features** helps when other bodies may also learn.

## Bodies and experience

Start one navigator and eight other bodies at independent uniform positions on a periodic square of side 3.2. Give each body a different six-channel marking drawn independently as a random unit vector. A marking is visible on its surface and felt on energy transfer. It carries no innate information about the body. The navigator sees the nearest surface at each of 32 bearings out to distance 1.35, including motion and proximity. It also receives its previous tactile and internal readings. It does not use the stock and chemical fields. Other bodies have access to the same geometry. No policy gets a list of individuals, a contact partner index or a role label.

The navigator has radius .085 and maximum step .065. It spends .00030 for maintenance and .00022 for full movement. It has no pump and does not feed on stock. Its only way to gain energy is through contact. Transfers can be shared among several bodies. The optical marking remains individual. A tactile reading can mix several sources. We measure benefit and injury in units of the corresponding full transfer.

Compare two populations of neighbors, all with radius .125, pump capacity .055, receipt efficiency .90 and five steps of recovery after using the pump successfully.

- In the **fixed** comparison, four bodies continually offer energy and four continually attempt withdrawal. Each travels at .085 along its initial random heading. These motions and pump directions are programmed. They make the consequences of repeated contact predictable.
- In the **learning** comparison, each body independently learns its movement and when to try either pump command, starting with an empty [private joint policy](exchange.md). Each has eight optical bearings, local stock and chemical sampling, contact and reserve feedback. It has a randomly oriented motor with speed .10 and a randomly connected two-way pump. It can also take up stock. Its policy ignores surface markings. All eight can interact with each other as well as the navigator.

Use 256 independent initial worlds per comparison, seed 135013, for each of the five frozen [hybrid navigation policies](../results/navigation/policies/). Begin with 192 free decisions and ample funds in all bodies. No contact or specific movement is forced. Record the last direction of energy transfer with each neighbor when that neighbor was the navigator's sole contact. The navigator has no access to this ledger.

## Swap the markings

Branch each world at the same decision. Keep the original markings, swap them in pairs across fixed transfer directions, or swap in pairs within the same direction. Neighbor slots with even indices offer in the fixed condition. Swaps use the same index with the low bit or the second bit reversed. This exchanges every marking exactly once. Apply both permutations to the learning populations too, where neither permutation has any prescribed relationship to behavior. Change only the surface property. Leave previous tactile readings, physical states, private memory and all random draws unchanged. Later paths and experiences can diverge.

For each arrangement test the following continuations, all 256 decisions long.

- With ample funds the navigator keeps its private state. Compare the first 64 decisions, the final 64 and the complete continuation. Measure net energy, positive inflow, losses, contact, motion and the frequency of harmful or beneficial transfers separately.
- Erase just the navigator's private records and fast synaptic weights at the branch. Preserve working memory, internal concentrations and pending measurements. Continue ordinary learning.
- Keep all memories and set the navigator's reserve to .165 at the branch. Measure subsequent time alive and survival to the final step. All other bodies retain their reserves. This explicit resource intervention tests survival separately from the funded energy comparison.

Primary predictions for the fixed population concern the first 64 funded steps. Expect higher net energy after a within-direction swap than after an across-direction swap. Expect this gap to shrink with the records and weights erased. In the learning population compare intact markings with the low-bit swap. We do not know whether the partners' behavior will be predictable enough for an advantage. Do not treat the difference between the two populations as a pure effect of learning. They also differ in motion and transfer schedules.

## How specific was the response?

At the branch show each navigator each of its neighbors' actual markings alone on a copy of the same physical body, approaching from .70 at .085 per step. Standardize speed of the observer to zero and average over eight bearings. Preserve the prior state and the pending tactile experience. Use the real optical sensor. Read the expected motor command along the bearing, with positive values indicating approach. Do not expose the original worlds to these probes.

For navigators whose experience included both directions from different neighbors, compare the mean response to markings last associated with gain with those last associated with loss. Report coverage in each fit. The selected history is observational. The intervention on the markings in free movement tests their causal importance.

Report individual fitted networks and descriptive 95% percentile intervals over 32,768 paired resamples of five fit indices with seed 135029, conditional on the tested worlds. A positive result would demonstrate useful memory for appearance under these conditions. Identity tracking through an arbitrary change of appearance, a concept of intent and subjective emotion would require other evidence.
