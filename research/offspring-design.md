# Does an inherited tendency to learn help a newborn on fresh ground?

[Artificial Life](../README.md) · [Plan 85 in the research log](README.md#85--do-offspring-live-longer-with-an-inherited-tendency-to-learn) · [Glossary of evolution](../GLOSSARY.md#evolution) · [Read the results](offspring.md)

> A family can prosper in a crowd without its children doing especially well alone. Here we take the tendency to learn from movement that descendants inherited, give it to solitary newborns and compare each with a copy that cannot use it.

An inherited change in [reproducing populations](brood-design.md) can reflect competition, chance, the cost of births, or how long bodies live. A different question is whether a change that survives in one of these populations can improve a new life on its own. We wrote this test after seeing initial changes in the immediate, anchored populations from training seeds 187101, 187103 and 187105. We had already tested [individual learning at a fixed rate](motor-history-design.md). None of these inherited values had been tried in fresh individuals.

## Give the same newborn different rates of learning

Use all bodies alive at decision 2,048 in the anchored setting with .30 replenishment, for each of the 16 pairs of immediate and latent networks. Take the two endpoint values of each individual. Start each test in a solitary body with a fresh world, age zero, independently drawn reserves between one and twelve, empty associations and no motor preferences from the parent. Keep the same fitted base brain. Allow no births. Give each donor a single new start matched across these interventions.

- Use its inherited learning coefficient.
- Set the coefficient to zero, as it was for the original founders.
- Reverse its sign.
- Substitute the unexpressed marker from the same donor.
- Set it to one, the value used in the previous individual test.

Use both the lineages that could express the coefficient during reproduction and those in which it could only drift. Enable expression for both at test time. Test all surviving donors, retaining the archive order and all 24 possible positions per world in the random stream. Never count padding as a donor. The same zero and unit controls can serve both histories at corresponding positions. In each comparison verify the identical actions through the first two decisions, before a command can have a learned effect. Confirm that no learning occurs with the zero coefficient.

## Change the body or the physical return from a command

Keep the original receptor range, material spectra, reserve costs and [private learning rule](motor-history-design.md). Test six settings. The reference uses four fixed tips and .30 replenishment. Change just one thing at a time by reducing replenishment to .25, increasing it to .50, moving food one cell per step or allowing the body to move. Finally test seven tips at fixed positions on a three-dimensional body in an eight-unit periodic cube at .30. This changes the number of actions, geometry and field together.

Use 192 decisions per start, seeds 194101–194116 in training order, with the [same 32-step stream convention](brood-design.md#the-calibrated-comparison). Keep all disturbances matched within each setting. Record time alive after decisions, remaining alive at steps 48 and 192, meals, intake, damage and cause of death. Check the balance of both reserves, deaths and survival time. The observer alone sees the assignment, future survival and cause of death.

## Who is in the comparison?

**Main test.** Among donors from populations expressing the coefficient during reproduction, subtract time alive at zero from time alive at the inherited coefficient. Use the immediate controller and stationary body at .30 replenishment. First average paired differences over all donors in each surviving population. Then average equally over occupied populations in the fit. Show the number of populations and donors. This estimates an effect for the descendants that exist. A population that died out contributes no donor. Report its absence, and use the [population study](brood-design.md) for unconditional persistence.

Also measure the same effect after silent inheritance. Within pairs of source populations where both survived, report the difference between the two effects, retaining equal population weights. The identities and sizes of these two endpoint populations can differ. Their comparison does not identify a causal effect of selection history among all starting worlds. Compare with the marker, sign reversal and unit coefficient on exactly the same donors. A transfer benefit at the inherited value need not establish that this value is optimal.

Keep seeds 187101–187105 separate as development cases. Treat the other eleven as follow-up blocks conditional on the previous training and population designs. Give each equal weight and use 32,768 matched resamples of whole blocks, seed 194201, for pointwise descriptive 95% intervals. Show individual blocks. Omit a pooled comparison if any follow-up block has no eligible donors for that comparison.

## Execution and second stream

The first development fit gave −8.95 steps for inherited minus zero on CPU and −6.26 on CUDA in the reference body. The two devices draw different starts and future disturbances from the same seed. Before trying other fits we chose CUDA for the complete comparison and added a CPU run of the immediate, anchored condition across all 16 fits. This checks sensitivity to the execution backend and test lives while preserving the same donors. Report both results separately. The second stream supplies no additional independent populations or training seeds.
