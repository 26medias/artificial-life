# Can a hungry body learn to risk a familiar injury?

[Artificial Life](../README.md) · [Plan 78 in the research log](README.md#78--would-you-eat-something-dangerous-to-avoid-starving) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory) · [Read the results](hunger.md)

> Every meal in this current restores energy. Some also use up part of the animal’s health. A single dangerous meal might save a starving animal or kill a wounded one. The brain has to decide when to open an inlet.

The [optical learner](escape.md) could avoid another injury after one painful encounter. The [intake learner](appraisal.md) used both its recent history and the identity of the current surface. In both experiments a harmful contact had no nutritional value. Here the same meal can keep the body alive and injure it. Does knowing the state of its own body change what it does with a true memory of danger?

## Two needs and one body

Use the changing current from the intake experiment. At each of 48 decisions the body measures two surfaces in six bands and can sample either or wait. The two lanes independently retain their surface with probability .80. Positions are randomly permuted per step. Replacement marks have independent uniform channels on [−1, 1], with new normal receptor noise of standard deviation .025 on every view. A hidden two-state process starts equally likely and flips with probability .10. At creation, a surface is harmless with probability .85 or .15 according to that process. A retained surface keeps its original effect.

Start energy and integrity independently uniform on the integers 1 through 12. Each step costs two energy and restores one integrity. Each sample restores five energy, even if it also costs five integrity. Add the changes together in each store before bounding it to [0, 12]. The body dies if either store reaches zero. A death ends all new observations, decisions and survival credit for that individual. The simulator retains the last state for analysis. At the next decision a survivor receives contact feedback indicating a harmless or injurious meal, or two zeros if it waited.

A body at energy two and integrity eight can survive a known injurious meal, but waiting kills it. At energy eight and integrity two, eating that material kills it and waiting is viable. These implications of the physical rules give us a test. The body receives no rule for either case.

## What is learned?

Use the same actor in all four treatments. A learned pointwise encoder with a reconstruction loss represents both surfaces. A four-entry private store associates a contacted surface with its measured consequence. A regulator reads the past three frames of mean embeddings, the previous sample, its familiarity, the observed outcome and the two fractional body levels. Two secretory drives feed two bounded concentrations. The local controller scores each site from its embedding, its recalled effects and the two concentrations. Waiting has a logit of zero. Only the regulator sees the reserves. No component sees the hidden process, the outcome of a rejected meal, the age of a surface or the remaining lifetime.

- **Latent** uses learned regulation with .65 retention, .70 uptake, saturation and .15 mutual inhibition. The channels have no prescribed interpretation.
- **Unfelt** has the same network and dynamics, with both internal readings replaced by .5 from birth during training and evaluation. It can infer something about its condition from past events.
- **Grounded** adds a loss on the two concentrations, the mean squared error from fractional energy and integrity **deficits** before acting. These targets are functions of the body's own measurements.
- **Immediate** removes passive retention and inhibition and sets uptake to one. Its network can still see the preceding concentrations and three frames. This is a comparison of dynamics, not the removal of recurrence.

Train by actor–critic updates. The only task reward is one for being alive after the action, zero otherwise. Use 1,200 batches of 384 new lives per fit, Adam at .004, discount .97, trace .90, gradient norm bound one, value coefficient .25, entropy coefficient .02, reconstruction coefficient .03 and, if grounded, deficit coefficient one. Use seeds 187101–187108. Share initial learned weights, flows, starting reserves and uniform choice draws within a seed. Do not choose a checkpoint by its score. Each evaluation begins with zero concentrations and empty memory. The shared weights are fixed throughout an evaluation life.

## Pilot and planned comparisons

An excluded CPU check uses seed 187001, 450 batches of 192 lives and test seed 187002. The first latent fit survived 19.20 steps on 1,024 new currents. Replacing both reserve readings by .5 at test reduced survival to 18.69. Blocking associative recall gave 10.14. The other pilot fits were still running when this comparison was specified. The main contrasts use independent training and evaluation seeds.

**Primary test.** Compare time alive under the latent and unfelt treatments on the ordinary distribution. Count post-action steps alive per starting individual. Include deaths at the first action. Report survival to the end, meals, injuries and deaths from each cause. Reevaluate each frozen policy with internal readings fixed at .5, with recall blocked, and with those two changes together. Also feed the readings of the next unrelated individual from the same batch's original trajectory. After that donor's death, hold its final store readings. This last intervention can present unlikely combinations.

Check transfer without fitting to three different currents. Use a single site, four sites, or two entirely new surfaces every tick. Other parameters stay unchanged. Include random choice among all actions and always opening the first site as simple reference policies. For each condition draw eight batches of 512 individuals using indices 0–7 and evaluation seed 187201. Keep the same test cases for every fit. Use identical latent uniform draws and starting reserves whenever dimensions permit.

## Separate physiology from recognition

Give the same body one controlled contact. Assign the result to be harmless or harmful. Use one site, a new random mark and independently noisy views. Start with both reserves at nine. After the first meal feed back the corresponding wound signal and the actual resulting reserves, then impose two waits with no further contact. Offer either the familiar mark or a new one. At this decision alone present the four combinations of energy two or eight and integrity two or eight. The history, present surface and the other channel stay fixed in each comparison.

Record probabilities of sampling and both concentrations before acting. Verify that the unfelt model's responses are identical under the four conditions. Exchange both concentrations after their update and verify that the resulting choice probabilities follow the donor with all earlier history and the two target observations fixed. Also exchange individual concentrations. A successful full exchange is required by the architecture. The magnitude and direction of changes in choice are learned. Use 1,024 matched pairs from seed 187301.

The principal mechanistic comparison uses a familiar harmful surface. Compare sampling at energy two and integrity eight with sampling at energy eight and integrity two. Also measure the separate effects of each reserve, and how much less often a body accepts a known harmful meal than a known harmless one at matched readings. These experiments supply readings directly, including combinations that may be rare under free behavior. They test the response to information about the body. They cannot establish a conscious emotion.

Report individual fits and descriptive pointwise 95% intervals with 32,768 paired resamples of eight training seeds, seed 187401. Thousands of related decisions from one fit do not create thousands of trained policies. The question of whether these internal signals help when a body moves through and changes the world requires a separate test.

A [follow-up design](need-design.md) separates a sudden reading from physically reachable reserve histories. It also measures survival losses from actions in ordinary lives. It was specified after the first four fits and leaves the comparisons above unchanged.
