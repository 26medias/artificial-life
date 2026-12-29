# Do bodies follow others onto ground that is easier to eat from?

[Artificial Life](../README.md) · [Plan 75 in the research log](README.md#75--are-animals-following-each-others-tracks-to-find-food) · [Glossary of experiments](../GLOSSARY.md#experiments) · [Read the results](openings.md)

> Imagine following another animal across a crust of soil. Its footsteps may expose food. Eating from the openings could be a lucky accident, so we measure both the food those openings supply and how often an animal reaches fresh tracks.

With [both survival pressures](pressures.md), scrambling the motion the small bodies saw on one another cost 10.3 steps of life on average. Blanking the whole peer image increased the fraction that starved from 14.8% to 65.3%. The earlier [surface replay](grazing.md) found that bodies benefited from sharing the work of opening the ground. But two bodies can press together on the same step. Sharing a patch at once and following a body onto a patch it opened earlier may have different effects.

We specified this test after seeing movement and survival from all eight searches. There is no further fitting. The test changes what an existing network can see and what the environment allows it to eat.

## Preserve current work and vary past work

Give each of the 14 small bodies its own hidden record of access to every cell. At each step that record loses 8% of its value in every cell. Only the cell where the body lands gains .09, up to a ceiling of one. The public record still gets .09 from every body on the cell. It also loses 8% per step before new work. Both kinds start at zero. Bodies can sense local samples of the public record and the actual stock. The private accounting never enters a receptor, action or reward.

In the **shared** world, keep the ordinary rule. Every body on a cell can use its public access after all the current work.

In the **restricted** world, the effective access for one body equals its own record after decay and before new work plus **every** current contribution on that cell, capped at one. Current cooperation in opening the ground is physically possible. A body cannot benefit from a previous opener's work unless it also did that work itself. The public mark stays visible, even where access is restricted.

In both worlds each body requests .15 times its effective access at the landing cell. When combined requests exceed the available stock after renewal, divide it proportionally. Subtract only what the bodies receive. Pay the same cost of .045 and settle mortality as before. Include the final press of any body that dies. Leave surviving bodies free to react to changed stock, neighbors and pursuit.

## What happens along the ordinary paths?

On the shared path, split each meal three ways without changing the rollout. Let k be the number of bodies on that cell and hold the equal allotment of available stock (stock divided by k) fixed.

1. Take the smaller of this allotment and the request using only the body's own record including its current press.
2. Let all current presses contribute to that body's access, still capped at one. Calculate the additional food this allows, under the same allotment.
3. Allow earlier work by peers too. The remaining increment gives the food gained through past openings along that path.

The three components should be nonnegative and sum to the meal. They use the realized stock and current visitors. This accounting cannot replace rerunning the restricted world, where stock, relative shares and deaths may all change.

Also count visits to a cell that the body has not touched in the previous eight steps, another body has touched in that interval, and **no other** small body occupies now. Count each qualifying decision over all living decisions. A visit might happen by chance. The body receives neither the count nor an identity.

## Comparisons

Use the eight short-range pursuers and the fixed steering networks from the [selection study](pressures-design.md). Generate 256 new worlds per pair, seeds 184101–184108. Keep initial conditions and streams of motor noise matched. Follow each for 192 steps, with lethal hunger and eight passes of contact correction. Test both lethal and harmless hunter contact with a moving hunter. Use no births or replacements.

Test the original controller with ordinary signals, randomly oriented apparent peer velocities, blank peer rays, ground samples held at their initial values, and both random apparent peer velocities and fixed ground readings. Also run its separately selected competitor with blank peer rays as in training. An intervening body continues to obscure what lies behind it. Nothing changes the actual motor noise, speeds, contact geometry or ground work at a given position.

**Primary contrast.** With lethal contact, subtract time alive with scrambled motion from time alive with true motion in each access condition. Subtract the restricted difference from the shared difference. Count post-movement steps alive per starting body, as in the selection study. A positive difference would indicate that access to the past work of others increased the survival value of seeing their true motion in this world.

Report deaths, intake, the meal components, recent visits and the same contrasts with harmless contact or fixed ground readings. Check that ordinary sharing reproduces the original habitat for the same starts. The intervention may change the distribution of food between bodies and what they can learn about the surface from the visible marks. It cannot isolate the causal effect of group alignment or establish intentional helping or following.

Keep the development hunter separate. Resample the seven other whole search pairs 32,768 times, seed 184201, for descriptive 95% pointwise intervals. Keep all worlds and conditions for each search together.
