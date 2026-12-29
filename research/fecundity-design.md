# Can learning help a parent provide for more offspring even when it shortens life?

[Artificial Life](../README.md) · [Plan 86 in the research log](README.md#86--can-shorter-lived-parents-provide-for-more-young) · [Glossary of evolution](../GLOSSARY.md#evolution) · [Read the results](fecundity.md)

> A long life and a large family are different outcomes. Here a parent has to pay for each newborn out of its own reserves. The young leave immediately so we can count what a parent can afford before any children start competing with it.

Early [population histories](brood-design.md) showed increases in the inherited strength of a private learning rule. When [descendants started alone](offspring-design.md), the same ability could help or hurt survival depending on replenishment. Neither comparison measures how much one individual can pay toward reproduction under controlled conditions.

We specified this study after seeing some or all earlier results from training seeds 187101–187105, 187109 and 187110. Keep these seven development cases separate. The nine follow-up pairs are 187106–187108 and 187111–187116. Use the same base networks. No new fit receives a label for its behavior.

## Test one body in a known starting position

Put twelve available slots in each eight-unit periodic square. All bodies are stationary with the original four tips. Use the [same starting reserves and life cycle](brood-design.md#a-life-cycle-with-two-reserves), including the uniform lifespan limit of 96 through 192 decisions. Keep the demand, material effects, costs and repair. Use 256 fresh worlds for each fit, seeds 195101–195116 in numerical order of training seed. Keep environments, placements, lifespans, sensory noise and choice draws matched within each fit. Draw the usual 32-step blocks and follow every initial body for 192 decisions.

Choose the first slot before seeing the world. Compare this focal body alone with the same body sharing the surface with eleven other residents. The neighbors have the same trained base brain and associative memory but a motor learning coefficient of zero. They make their own choices and can consume the food the focal body could otherwise reach. Keep the physical layout at twelve slots even in the solitary case to preserve matched disturbances.

Test .25, .30 and .50 replenishment. Use each of the immediate and latent controllers, with the actual reserve readings. The focal body has a coefficient of either one or zero. A value of one enables the [previous learning rule](motor-history-design.md). Zero disables just this update. These interventions set the learning coefficient directly. No population or descendant is selected for inclusion.

## Separate parenthood, competition and what gets reinforced

In the main setting, each surviving resident aged twelve or older with at least ten units in **each** reserve pays five from each. Every transfer goes to a potential offspring that leaves immediately. Count the transfer and remove those resources from the world. Do not allocate a new body or replace a dead resident. This tests the parent's ability to pay in full. It leaves open whether offspring would survive and reproduce. It also removes competition for nursery slots and any effect that new offspring could have on their parent.

Run two additional interventions.

- With payments disabled for every body, record when the focal individual could have made its first payment. A second opportunity on an undebited trajectory cannot count as another child.
- With payments enabled, give the learning focal body a measurement of its own outflow. For updating the private motor preferences and running baseline only, add the actual export to the change since the previous decision. Preserve both true reserves, regulatory inputs, memory of the contacted material and the next comparison's starting measurement. The actuator provides no direct reward. This is a designed control for credit assignment. The ordinary learner has no such adjustment.

Check that the first opportunity is identical with or without the outflow adjustment. In a solitary world it must also agree with the first opportunity when payments are disabled. In a shared world earlier payments by neighbors can alter later competition. The two focal rates must give identical opening actions until a gradient can act. Verify all accepted transfers, the corresponding loss in both reserves, changes in available food, cause of death and the absence of newly occupied slots. Only the observer sees hidden stock, the opportunity count, individual deaths and identity.

## Compare consequences over a life

**Primary test.** In shared worlds with .30 replenishment and the immediate controller, subtract the number of complete transfers by a focal individual with learning disabled from that of its learning counterpart. Use the ordinary paid setting. Count every starting focal individual, including those dying before maturity. Report the probability of at least one payment, number of subsequent payments, time alive, food, injury and cause of death separately. Record survival without payments. Measure how the paired effect of learning changes in solitude, at other rates of supply and after outflow correction.

Average over 256 worlds within each fitted pair, then equally across the nine follow-up fits. Use 32,768 paired resamples of entire follow-up fits with seed 195201 for descriptive pointwise 95% intervals. Show development and follow-up results separately. These are controlled interventions on the individual. None of the measurements estimates a lineage's long-run growth rate.
