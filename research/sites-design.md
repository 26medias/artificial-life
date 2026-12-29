# Can current need redirect a return to one of two specific places?

[Artificial Life](../README.md) · [Plan 108 in the research log](README.md#108--can-hunger-change-which-place-an-animal-revisits) · [Glossary of experiments](../GLOSSARY.md#experiments) · [Read the results](sites.md)

> A creature needs two nutrients from different places. We guide it through both meals, take the food away and let it go. If it heads toward a former meal, would it choose differently with a different need or a different direction of arrival?

In a [repeating world](tiles.md), an animal can obtain the same nutrient from many positions. In a [fixed world](homing-design.md), one position keeps supplying it. Removing all but one source changes the density of food, travel costs and what a contact can teach the agent. Here **all policies face the same test with no available food**. We score their paths against two places where they ate earlier. Both places are equally far from release.

This is a behavioral test of the [existing movement policies](odometry.md). We supplied a movement integrator and event records. The question is whether a policy uses them to go to the former site of the nutrient it currently lacks. We already know that policies from fixed training perform better on fixed ground. We will test new paths with no training on the test and no choice of fits.

## One guided route, four possible lives

Use both the plane with four commands and the volume with six. A new organism has a randomly oriented orthogonal motor with command labels permuted. No coordinates, compass readings, landmarks, positions of targets or motor vectors enter observations. Previous executed command, noisy displacement in fixed sensory axes, local chemistry, two intake pulses and two reserves are observable. Use background chemistry with zero signal and Gaussian sensor noise of .035 in each of twelve channels. Displacement measurement error has standard deviation .02 per axis. The true step is .75, with motor components rounded to units of 1/65,536.

1. Guide a new body through each command once in random order for calibration, then one step into the first supply. The only intakes in the test occur at the two guided arrivals. Each supplies one nutrient. Each movement consumes 1/16 of both stores. Newborns start full. The host executes the guided commands and the brain processes the resulting observations in sequence.
2. Move from the first site to the second along a random shortest sequence of motor steps. Continue along another random shortest sequence to the point of release. The guided movements have no execution disturbance. Positions are given here relative to release, in units of the hidden motor's step. For the primary test place the sites two steps on either side of the origin along one axis. Also try opposite diagonal sites at ±(2,1) and sites around a right angle at (2,0) and (0,2). In 3D these paths lie in a randomly oriented plane. Movement after release can leave that plane.
3. Repeat the route with the nutrients exchanged. For each assignment fork the life at release. Set reserves to 8/16 and 14/16, or 14/16 and 8/16, just before the first free decision. There is no change of position, sensory history, stored contacts or motor calibration when the need changes. A test of current need should distinguish remembering an older site from always retracing the most recent route.
4. Give each copy six free decisions. Allow independent execution disturbances of up to 1/16 per component as on the original training ground. Use identical motor perturbations, sensor errors and action draws **by time** across all conditions, assignments and needs in that world. No nutrient can be consumed. Passing through a former site leaves no trace in the sensors or reserves. The evaluator tracks the first entry into either ball of radius .5 over continuous movements.

A private state can retain previous motion, touch and physiological changes. During guidance a brain that models its commands must receive the executed one. Do not feed it the identity, relative direction or distance of a site. During the free test, the host can evaluate all possible motor choices using the physical state. The controller may use only its own inputs.

## How to score a return

Give +1 if the site of the currently scarcer nutrient is reached first. Give −1 if the other site is first. Give 0 for no arrival or an exact tie. Average over the two assignments and two needs in each situation, then all situations for the fit. Express differences in percentage points. Also record how often both copies differing in need reach their respective correct sites first, how often both reach their incorrect sites first and how often neither site is reached. Report results by chronological order of the desired site. A controller which always returns to the newest site should score exactly zero across the two needs. Report unsigned contact rates to distinguish that pattern from never reaching either site.

Compare with three designed agents. One chooses uniformly from the supplied independent action draws. A second integrates measured motion and heads toward the most recent meal. A third maintains both records, chooses the scarcer nutrient and takes the command expected to put it nearest to the remembered position. The latter has the intended strategy programmed. None are upper bounds.

For each trained policy test the following interventions separately.

- Run intact.
- Hide the two current reserves during the free test by holding the readings at .5. Each pair differing only in need must produce identical commands. This is a zero-score control.
- Erase both projections onto the integrated displacements on release and thereafter. Keep lengths and other motion features available.
- Exchange only the two displacement records on release, including the final guided movement. Then let them update normally.

## Estimation and limits

Use fit 227101 in development. Report it and exclude it from the estimate. Use all eleven remaining paired starts 227102–227112. Generate 512 new situations per fit and arrangement for each body. Use the fit seed plus 700,000 for the plane and plus 710,000 for the volume. Add 0 for the primary arrangement, 1,000 for diagonals and 2,000 for right angles. Keep the test generator and its command interface usable without the training code.

The **primary comparison** is the score of the fixed-trained policy minus the repeated-trained policy on the plane, intact, in the first arrangement. Estimate the mean of eleven paired differences and pointwise descriptive 95% intervals using 32,768 resamples of entire starts with seed 867201. The hypothesis is positive. All other comparisons are secondary. In particular a large positive difference could arise from **going away from the appropriate site** after repeated training. Show both scores and their components.

These are imposed routes with a sudden change in need. A good score would show flexible return under these conditions. It would not establish spontaneous discovery of a spatial representation or use of the same strategy on unconstrained foraging paths. A failure might also reflect poor transfer to guided motion or an unfamiliar chemical field. The prior [measurements of unforced routes](tiles.md) address a different part of the question.

## Development result

In the [development record](../results/sites/227101.json.gz) both learned policies usually reached a former site. In the primary arrangement, the fixed-trained controller reached the right site in 95.70% of returns. The repeated-trained one did so in 58.74%. Their scores were +91.41 and +17.63 points, for a difference of +73.78. With the older supply needed, both scored +100. With the newer one needed, the scores were +82.81 and −64.75.

| Site arrangement | Fixed score | Repeated score |
|---|---:|---:|
| Opposite, plane | +91.41 | +17.63 |
| Diagonal, plane | +100.00 | +61.57 |
| Right angle, plane | +99.80 | +8.59 |
| Opposite, volume | +91.50 | +26.07 |
| Diagonal, volume | +100.00 | +59.03 |
| Right angle, volume | +99.80 | +16.80 |

On the primary arrangement hiding current need gave zero for both. Erasing the projections gave +1.03 and +.05. Exchanging records gave −90.04 and −18.60. A programmed return to the most recent site entered a former site on every occasion but scored zero. Uniform decisions also scored zero. The programmed return to the site of the scarcer nutrient scored +100.

This is one previously strong fit after repeated training. Exclude it from the follow-ups and retain the unchanged plan. The host with only the Python standard library and a batched implementation independently agreed on which of the two sites was reached first for every recorded path. The second execution reproduced the commands.

[Portable task and reference agents](../alife/probes/sites.py) · [Batched adapter](../alife/analysis/sites.py) · [Study runner](../alife/experiments/sites.py)

## Follow-up after seeing the results

In the primary test, fits 227104, 227106, 227107, 227108 and 227110 after fixed training reached the older site first every time, even when the other nutrient was lower. **The last guided step points straight at the older site.** An animal continuing in a straight line would give exactly this result, even without remembering the older contact. This is a post hoc diagnostic of the same policies. Keep the original comparison.

Use 512 fresh situations per fit on the plane, with seeds 720,000 above each fit. Start with the same opposite sites and guided approach. After the second meal, use four guided steps to reach release in place of two. A positive step points toward the older site, a negative step toward the newer one. In a third path use an orthogonal direction for the detour.

- Forward finish. Take one negative step and then three positive ones.
- Reverse finish. Take three positive steps and then one negative one.
- Side finish. Take one orthogonal step, two positive steps and the inverse of the orthogonal step.

The first two use identical command counts. The first path passes through the second site again while it is empty. In all three the two recorded intakes are the only supplies. Match all arrival times, endpoints, errors, command quantiles, needs and assignments. Retain all the original conditions and follow-ups. Add a controller that repeats its last executed command. Its path must reach the older site, the newer site and neither site respectively, independent of need, barring a deflection by the disturbance.

Measure first arrivals at **each physical site** as well as the signed need score. Report the five selected fits separately from the others as an exploratory description. A directional effect in this test can reflect the entire guided route. It cannot isolate the effect of the final command on its own.
