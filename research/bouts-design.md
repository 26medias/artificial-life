# Can a learner change how it uses an inherited motor skill?

[Artificial Life](../README.md) · [Plan 67 in the research log](README.md#67--is-a-useful-habit-hard-to-give-up) · [Glossary of learning](../GLOSSARY.md#learning) · [Read the results](bouts.md)

> This animal has two ways of steering. One is good at pushing a disk. The disk can stop scraping up food without any visible change. The animal has to decide which skill to use based on what it ate.

[Selection for feeding](abrasion.md) produced networks that push a disk even when it no longer exposes food. Give an individual two trained networks, a private preference between them and only the food it actually receives. Does it change that preference when the relationship between the object and the ground changes? Does the change help it eat?

## Two timescales

Use all eight pairs of [rough and smooth steering networks](../results/abrasion/policies/). Keep the weights fixed. The same body can execute either network. Each network maps the current optical and surface readings to a turn every tick. Only the chosen network drives the body. The individual's preference starts equal and has no information about the meaning of each motor. Every 32 ticks the individual samples a motor to use for the next 32 ticks. Call this interval a bout.

Use the [private actor and critic](../alife/neural/reinforcement.py) with two one-hot choices, one constant value feature and zero initial weights. The selector receives the previous bout's mean intake per tick divided by .03. The first decision ignores any prior reading. Subtract the prediction saved when the bout began. Retain .96 of each preference and the predicted value, then add the prediction error times .8 times the previous log probability gradient to the preferences and .4 times the error to the value. Limit each vector to norm 8. Both discount and trace decay are zero. Apply a softmax to the preferences. The [motor selector](../alife/neural/repertoire.py) knows its own bout phase. It receives no external time, disk property, explanation of its last meal or result for the motor it did not use.

We tried this setting with the first pair in a separate CPU pilot of 64 lives per order (seed 177051, three phases of 20 bouts). In the last four bouts of the first phase the mean probability of the rough-trained motor was .955 on rough and .318 on smooth. In the last four bouts after losing the scraping effect it was still .769. We extended the second phase to study that persistence. Report this first motor pair separately from the other seven.

## Switch the effect in place

Run 256 new worlds per pair using seeds 177101–177108. Give paired copies the same start, motor disturbances and choice draws. Use one prepared [draw table](../alife/learning/windows.py) for a full life of 2,560 ticks. Each of two initial conditions lasts 20 bouts (640 ticks). One has a rough disk and the other has a smooth disk. The optics and dynamics are identical. Only the work left on the surface by disk motion differs. The organism, depleted stock, momentum, internal readings and memory persist at the boundary. No event signals a change.

At each checkpoint branch into 60 further bouts under each of the following conditions.

- **Stay.** Keep the old surface effect and keep learning.
- **Switch.** Change only the disk's effect and keep learning.
- **Erase.** Change the effect and erase the private selector memory, including the previous bout's credit. The body still carries its last meal. Like a newborn the reset selector has no previous choice to credit.
- **Freeze.** Credit the twentieth bout, then keep only the resulting preference weights fixed. Change the effect and keep sampling with those probabilities. The first choice after the switch must match free learning exactly.

As whole-life controls, follow each change order with three more controllers. Use the rough motor alone, the smooth motor alone or a fresh fair choice at each bout for the entire life. These controls start from the same initial conditions. They can have different bodies' positions and different ground at the switch. There are no births or deaths. In every arm movement remains responsive to the sensory stream.

## Primary measurement and controls

Measure the probability of choosing the rough-trained motor in the final ten bouts. Within each initial history subtract the mean with a smooth disk in the second phase from the mean with a rough disk in that phase. Take the average of those two contrasts per motor pair. This is the **primary outcome**. Both terms compare copies of the same past, including past changes to the ground. The last meal of one phase can only influence the next decision. The two branches should therefore still have the same preferences at their first decision after separation.

Report probability, actual choices and intake trajectories, early and late intake, and the fraction of individuals favoring the rough motor on the final decision. Compare switched lives with frozen and erased copies, including both whole-phase and final ten-bout intake. Compare lifetime intake to the better of the two constant controls for each order and pair and to random switching. An effect on preference alone cannot demonstrate a benefit of private learning.

In a separate test move only the two preference weights after the twentieth bout into bodies in identical fresh worlds, seeds 177201–177208. Freeze learning. Compare donors with rough and smooth histories on both kinds of disk for five bouts. The transferred weights are the sole initial difference. Verify the probability and shared-draw coupling independently of the physical outcomes. A difference in intake here tests whether the acquired preference itself has consequences away from the ground where it formed.

Use equal search weights. Show the pilot pair and all seven remaining pairs. Give descriptive pointwise 95% intervals over 32,768 resamples of the seven complete follow-up pairs with seed 177301. Distinguish the original offline discovery of the two steering policies from the individual's update of two preference weights.
