# Can two survival pressures favor sustained travel together?

[Artificial Life](../README.md) · [Plan 65 in the research log](README.md#65--what-makes-a-flock-form) · [Glossary of evolution](../GLOSSARY.md#evolution) · [Read the results](pressures.md)

> A grazer needs energy and can also be caught by a hunter. We give fourteen grazers one shared way of steering and select groups for time alive. Separately we watch for a traveling flock when the hunter is gone.

[Selection under pursuit](hunt.md) produced high heading agreement with wide spacing. [Selection on covered ground](grazing.md) often produced small distances with little sustained travel. Here we ask whether the **same bodies** can discover close, aligned travel when both pressures are present. We kept the earlier thresholds. No term in selection depends on proximity, alignment, group velocity or a travel score.

## Combine the environments

Fourteen bodies move continuously in a periodic square of side four. Each moves .065 per tick, at radius .082, turning up to .44 radians before independent motor noise. Resolve overlaps with eight simultaneous correction passes. A larger body moves .105 per tick. Each smaller body casts 24 rays to range 1.65, seeing the nearest surface at each angle, its brightness and apparent motion. It also measures stock and access at the same bearings at distance .24. The larger body has its own 24 optical rays to range .55. Body surfaces have different reflectances. No identity, target direction, heading average or neighbor count enters a controller.

The [larger body](../alife/habitats/predation.py) uses one of the eight existing short-range neural pursuers. It can touch at most one smaller body per tick followed by six ticks of recovery. All smaller bodies alive before movement work the [covered surface](grazing-design.md) at their new positions, including one just caught. A body can open the ground alone. Previous work by another body can make a cell more accessible or leave it depleted. Stock and accessibility start uniform. Each small body starts with 1.6 units, pays .045 per tick after intake, and can retain up to 3.2. When capture and exhaustion coincide record capture once and account for the body's last reserve.

During selection the pursuer, surface and both types of contact stay present in every condition. Only their consequences for survival and, in one control, the smaller bodies' optics change.

| Condition | Capture can kill | Running out of reserve can kill | Peer optics |
|---|---|---|---|
| Both | Yes | Yes | Ordinary |
| Capture | Yes | No | Ordinary |
| Starvation | No | Yes | Ordinary |
| Occluded | Yes | Yes | Peers still block rays but return blank signals |

Bodies keep moving at zero reserve if starvation is disabled. Harmless capture still starts the pursuer's cooldown. A body has no reading of its reserve, mortality setting or the consequences of a contact in this experiment. Its only action is steering. Speed, consumption and surface work are supplied by the habitat. There is no learning during an individual life.

## Select by survival

Use a reflection-symmetric [network](../alife/neural/steering.py) with five hidden units, 50 inherited weights and shared processing across bearings. One candidate steers every small body in a group. For each condition independently start with a diagonal normal distribution with zero means and standard deviations .55. In each of 80 generations sample 96 candidates and eight new worlds. Share the eight starts and motor disturbances across candidates. Rank only by the mean fraction of post-movement ticks alive over all 14 bodies, eight worlds and 192 ticks. Move each parameter's mean and standard deviation .35 of the way toward the corresponding statistics of the best 16 candidates. Use minimum deviation .09. Test the last center.

Use seeds 175101–175108 in the order of the [eight earlier pursuers](../results/hunt/policies/hunter/), paired across all four searches. Three pilot generations with separate seed 175001 and the first pursuer checked performance and mortality. Mean survival fractions were .377, .381 and .378. No pilot weights enter the study. This is group selection on a shared controller through a parameter search. It cannot establish evolution through individual births and deaths.

## Score movement independently of survival

First remove the pursuer and keep the population fixed for 192 ticks on covered ground. Cells still change. Test in 256 new worlds per starting pair, seeds 175201–175208. Measure the last 96 ticks. The primary outcome is the share of world-ticks meeting all three [earlier conditions](hunt-design.md) simultaneously.

1. Magnitude of the average unit heading above .90.
2. Mean nearest neighbor distance below .35.
3. Magnitude of the average unit heading over all bodies and the last 16 ticks above .80.

The primary difference subtracts the **larger** of the capture-only and starvation-only fractions from the fraction for both risks, separately within each matched search seed. Also report each component, polarization, nearest distance, translation, overlap and a stricter joint measure requiring at least 75% of bodies to be connected by edges shorter than .65. Report persistence through the longest consecutive run. A fraction above zero alone would provide weak evidence. Earlier control controllers occasionally met all thresholds by chance.

Repeat the movement measurement with a harmless pursuer and no deaths. Test the combined controller with peer rays blanked, peer velocities scrambled or ground readings replaced by the initial uniform values. Test the independently selected occluded controller with its training optics. Include straight motion, unselected weights and a [random ranking search](../alife/experiments/group_tests.py) as controls. The last two reference weights use the matched CPU sampler. All controls face the same physical conditions at test.

## Test survival separately

Enable both causes of death with the original short-range hunter. Count post-movement ticks alive, deaths by cause, the surviving fraction, gross intake and discarded or spent energy. Use 192 ticks and the same starts as the movement tests. Compare the combined controller with each single-pressure controller, the sensory interventions, independently trained occluded controller and controls. Repeat with the corresponding previously trained long-range hunter (reach 1.65) to check transfer. Compare with 16 contact correction passes in new worlds (seeds 175301–175308) for the three main controllers and the intervention blanking peer rays.

Report every matched seed. Separate the first, which shared a hunter with the pilot. Draw 32,768 paired bootstrap samples of the other seven complete search seeds using seed 175351 for descriptive pointwise 95% intervals. Selection pressure, individual use of peer cues, collective geometry and survival are different outcomes. A survival advantage of peer vision could arise without close travel. Changing sensory information may affect several strategies at once.
