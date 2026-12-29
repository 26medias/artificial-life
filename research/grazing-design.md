# Can using the ground change which collective movement survives?

[Artificial Life](../README.md) · [Plan 43 in the research log](README.md#43--does-sharing-a-feeding-ground-bring-animals-together) · [Glossary of worlds and bodies](../GLOSSARY.md#worlds-and-bodies) · [Read the results](grazing.md)

> Picture a layer of grass that has to be pressed down to reach food underneath. Going where another grazer has been might save work, or its meal might have left the patch empty. What kind of group movement would pay off?

In a pursuit, traveling together can mean fleeing a common threat. Here the world starts uniform, with no pursuer, no landmarks and no destination. Each body can expose a local reserve. Others can take advantage of earlier work or find the supply depleted. **Does selection for time alive produce close, sustained collective movement? Do groups live longer when they can see one another even if they can sense the ground?**

## Two local measurements and a panoramic eye

Use the 14 small bodies from [the optical pursuit study](hunt-design.md), in a continuous periodic square of side four. Keep their physical scale, optical range, independent initial positions and headings, motor noise and forward speed. Use eight contact corrections. Each body can turn. It also works and consumes automatically wherever it moves.

The surface is a 20 × 20 grid of cells. Each initially has one unit of reserve and zero access. After movement, count the number of live centers in each cell. For each cell independently, with count `n`, remaining reserve `s` and access `a`, apply

```text
available = s + .004 × (1 − s)
new_access = min(1, .92 × a + .09 × n)
intake = min(.15 × new_access, available / n) for each occupant
new_stock = available − n × intake
```

In an empty cell there is no intake. A single body can open a cell and benefit immediately. There is no minimum group size. All contacts settle simultaneously. Equal shares are a physical assumption. No directional information enters the surface. On bare ground access stays at one.

At each step each body first measures the previous scene. The eye casts 24 rays to a range of 1.65, resolving proximity, reflectance and relative motion of the nearest visible surface at each bearing. At the same bearings, another sensor samples both ground variables at distance .24 with bilinear interpolation. A reflection-symmetric network maps each bearing to a signed motor contribution. It has five hidden units and 50 inherited parameters. Empty optical rays can still carry ground information. It has no direct reading of the overall group, location, reward, time, family or other bodies' energy. All work and consumption are programmed. No brain changes its weights or stores a memory during a trial.

The energy balance starts at 1.6, adds intake, pays .045 per tick, and caps at 3.2. Hitting zero removes the body in survival trials. In the fixed-census trials, keep every body present regardless of energy and record gross intake before expenses or overflow. Energy is never a policy input.

## Pilot and decisions made before search

A calibration run used 128 *random* controllers, four common starts and 192 ticks without removal. It used four contact corrections. The median mean income per body per tick was .030 on covered ground and .123 on bare ground. The best covered controller reached .050. Three of the highest covered incomes came with agreement above .90 and nearest distance below .21. Some other groups had significant overlap. This motivated a test with stronger contact corrections, the operating cost above and longer fresh tests. No pilot controller enters the searches or main evaluation. The pilot used CUDA, weight seed 149003 with stream `pilot` and world seed 149006.

## Five searches from the same starting distribution

Run matched searches with seeds 149021, 149033, 149047, 149057, 149069, 149083, 149101 and 149113. Each of 80 generations evaluates 96 candidate networks in eight new arenas for 192 ticks. Each controls a complete group. Share the eight starts and noise across candidates. Repeat with new draws every generation. Use the [previous distribution update](hunt-design.md#two-successive-searches) and the center after the final update.

1. **Covered survival.** Maximize mean post-step time alive. Both sensors work normally.
2. **Only ground.** Repeat survival selection with the optical signals of every other body masked. All physical contacts and surface changes remain.
3. **Only vision.** Repeat survival selection with the surface sensors always reading the virgin state. All optical signals remain.
4. **Covered intake.** Keep the census fixed and maximize mean gross intake on covered ground.
5. **Bare intake.** Repeat the same gross intake search on bare ground.

The two intake searches permit comparison of access dynamics even when survival saturates on bare ground. No objective measures spacing, direction, agreement, displacement or the behavior of a particular neighbor. Selection acts on groups sharing a network. The experiment cannot determine which individual traits would spread in a mixture of competitors.

## Fresh tests

Use 256 new worlds per fit with seed 150013. Compute time alive in 384-tick survival trials, and separately measure movements and income in fixed-census arenas over the first 192 ticks. For motion use the final 96 ticks and the [joint criterion](hunt-design.md#define-the-movement-before-looking). At a given tick the magnitude of the mean unit heading must exceed .90, mean nearest distance must be less than .35 and the group must have sustained translation above .80 over the preceding 16 ticks including this one. Also report how often these conditions hold together with at least 75% of bodies connected at threshold .65.

The primary movement comparison is the difference in fraction of ticks meeting the joint criterion between covered survival and a search with random ranks. The primary survival comparison is the difference in ticks alive between covered survival and independent selection with only ground readings. Use percentile intervals from 32,768 paired bootstrap samples over the eight matched search seeds, with seed 150043. All trials within a fit are repeated measurements. Report all fits.

Use the same weights from the first search and separately hide peer readings, hide ground readings, or scramble displayed peer velocity directions at each tick. Include a network from the initial distribution and straight propulsion with motor noise. Compare both intake selections on each surface. Compare the survival-selected network and the ground-only controller again in new worlds with seed 150079 and sixteen contact corrections. Check for overlap beyond 1% and 10% of a diameter.

Finally record the physical paths in the fixed-census test. Recompute the exact same contacts while allowing each body's pressure to open the surface **only for itself**. The stock is still shared in each cell with proportional settlement of simultaneous demands. Keep trajectories fixed for this calculation. It tests how much intake on those paths depended on earlier or simultaneous work by others. It cannot predict how the bodies would choose to move under the changed rule.

A positive result would be conditional on this mobility, sensor arrangement, access rule and search. Geometry may follow from physical contact, an architectural bias, attraction to surface changes or a learned response to other moving bodies. Treat these as competing explanations.
