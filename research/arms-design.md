# Do more arms help, or just more ways to choose a meal?

[Research log](README.md#115--do-more-arms-help-or-just-more-ways-to-choose-a-meal) · [Try the body diagram](https://26medias.github.io/artificial-life/build.html) · [How the first meal changed](../BODY_PLAN.md) · [Glossary](../GLOSSARY.md)

Give a feeding animal four extra arms. It can reach new patches. But the brain also gets four more chances to choose **eat** and still only one chance to choose **wait**. Could that change alone explain a survival advantage?

## Why ask?

In the [body editor](../BODY_PLAN.md) just one extra arm changed a life without ever opening. It sampled a patch already within reach. The new reading could affect internal regulation. The extra option could also shift how often the animal waited.

A pilot with the first trained network (187101), a rooted body, slow regrowth and 256 starts from seed 335001 gave mean lifetimes of 29.72 steps for four arms, 30.27 for the same body with double weight on every feeding action and 34.79 for eight arms. Eight arms with half the feeding weight lived 34.09 steps. The pilot also considered walking bodies and rapid regrowth. Network 187102 powered the editor. These two networks will stay outside the main estimate. We will test all eight on fresh ground.

## Four comparisons

Use one [trained feeding brain](hunger.md) at a time in the [spatial habitat](roaming.md). No change to the trained weights. Each tip measures six bands with noise. The animal can sense its own reserves and the result of its last meal. It does not receive a count of arms, available food, safety, position or an instruction to use a particular arm.

| Name | Body | Weight on each feeding action relative to waiting |
| --- | --- | ---: |
| Four | Nori’s four arms, A C E G | 1 |
| Double | Same four arms, each with two identical ways to open | 2 |
| Eight | All eight arms, A through H | 1 |
| Half | All eight, each option has half the usual weight | 0.5 |

The network produces one score per arm. The sampler exponentiates each score and divides by the sum of all weights, including a weight of one for waiting. Two adjacent identical commands for one arm are equivalent to doubling that arm’s weight. We implement the combined weight by adding the natural logarithm of the multiplier to each feeding score. Verify against explicitly duplicated entries. This intervention leaves the sensors and physical effects of the four-arm body unchanged. With equal scores, Double and Eight give the same probability to waiting. Half matches Four in the same sense.

In the eight-arm animal, directions B D F H fall halfway between the original directions. All tips reach 1.2 patch widths. Use the [body editor’s noise assignment](../examples/body_plan.py) so each retained arm keeps its original stream. Reuse the same random number for each decision across conditions. An arm inserted earlier in the list can change which action that number picks. We will estimate means across fresh starts. Individual pairs can depend on that ordering.

## What to measure

Start in 4,096 new worlds per brain and setting, in eight batches of 512, seeds 336101 through 336108. Keep all starts. Use separately trained networks 187101 through 187108 from the immediate treatment. Follow the ordinary energy, injury and meal rules for up to 48 steps. Count steps begun alive including the last decision if the animal dies. Record survival at the end separately.

The **primary test** compares Eight minus Double in mean steps alive for a rooted body with one quarter of missing food regrowing after each step. We predict a positive difference. Average the six follow-up networks 187103 through 187108 equally. Report individual values and a descriptive 95% interval from 32,768 resamples of the six networks with replacement using NumPy seed 115095. Each resample keeps all paired starts for a network together.

Also report Eight minus Four, Double minus Four and Half minus Four. Check the first probability of feeding, end survival, starvation and injury. Repeat for full regrowth, movement to the chosen patch and both changes together. These comparisons are secondary.

Extra tips can introduce new information, repeat an existing material, offer other meals and possibly change subsequent movement. The primary comparison separates this combination from counting the exact same actions twice. It cannot isolate every component, price the construction of an arm or show which anatomy would evolve.
