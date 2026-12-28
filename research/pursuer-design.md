# Does withdrawing after injury keep an organism alive?

The first [avoidance study](approach.md) used surfaces that followed straight paths and disappeared on contact. In the [motion study](motion-design.md) their speed could determine the effect of contact. A mobile organism that takes energy can turn, catch up and take more. Can a response learned in the first world help the body survive in the second?

## A physical encounter

Use the [open field](../alife/habitats/basin.py) with a periodic side of five, two bodies, no stock, no births, no age deaths and no beacons. Motion is continuous between steps. The bodies can overlap and pass through one another. The measurement uses [swept contact](../alife/spatial/exchange.py). The vision adapter uses 32 optical rays and reach 1.35, with every surface eligible. Resource and chemical readings are available to the bodies, but the previously trained movement controller has no inputs for them.

The focal organism has radius .085, speed .065 and eight possible propulsion directions plus rest. Each movement costs .004. Its partner has radius .115, no movement cost and a pump that attempts to withdraw one unit of energy on contact. A successful pump requires 12 full ticks of recovery. Both bodies start with 3.5 energy units and can store eight. The transfer is lossless. An organism dies when its reserve runs out. The partner uses a **programmed** pursuit controller. It turns toward the first angular moment of all occupied rays weighted by proximity, subject to a limit on turn per tick. If the image has no resolved direction, it continues straight. The pursuer cannot read the position, neural state, action or energy of another body.

Each trial draws a fresh direction and random unit optical signature for each body. During the first seven ticks the focal organism processes the image but must rest. Its partner moves straight in from distance .2 plus 6.5 times its speed. The first withdrawal must occur on tick six. Freeze the entire state there. For the next 89 ticks both controllers can act, the partner can turn and the same two bodies remain in the world.

## Change the perception of a single event

Branch into three possible continuations. Give the focal brain its actual tactile feedback, silence the two effect readings, or exchange the two readings to simulate gain. Keep tactile appearance and any impact velocity intact. This exchange occurs at the first decision after the withdrawal, **once**. The actual loss, pump recovery, body position, neural state and all future random draws are paired at the branch. Every later effect is reported accurately. Either body can respond to changed movements by the other. The focal controller receives no intervention flag.

Measure mean radial propulsion during the 12 recovery ticks. Positive means movement toward the partner. Score time alive after the first injury (maximum 89), fraction alive at tick 96, first subsequent withdrawal tick with 96 for no further withdrawal, energy taken, effort, final energy, and turning of the pursuing body. Save every trial. A long period of movement away, a delay in being caught and survival are different outcomes.

## Engineering trials and predictions

Two short training pilots excluded from earlier experiments, hybrid 491 and calibrated 593, informed the comparison. On 96 pilot bearings with a turn limit of .5 radians per tick and speed .085, accurate feedback increased time alive relative to reporting gain. At speed .125 the sign reversed. At turn limit 1 most organisms died at the first physically possible time. With no turning most survived. The geometry of pursuit could defeat or even reverse the usual advantage of withdrawal.

Use the five final hybrid material learners (503, 509, 521, 523, 541) and the five calibrated speed learners (601, 607, 613, 617, 619). All were trained before this test was designed. Use 512 new directions and appearances with seed 114071, shared across all conditions. Test speeds .055, .085, .125 and turn limits 0, .18, .30, .50 and 1 radian per tick. Keep every fit. The slower speed is outside the training range. It allows the focal body to outrun the pursuer.

For each training family compare accurate and exchanged first feedback at turn .50. Predict more outward propulsion with accurate feedback at both .085 and .125. Predict a larger survival-time advantage for accurate feedback at .085 than at .125. Report the two individual differences and their contrast, including cases where both policies die. Also compare with silent first feedback to distinguish a benefit of accuracy from a cost of reporting the opposite. Show each of the five training differences and descriptive 95% intervals from 32,768 paired resamples (114097). Keep the training families separate. Fits share test worlds.

This study can test spontaneous changes of movement in the focal agent under an unfamiliar closed loop. It cannot establish that both sides learned pursuit, that injury is a subjective feeling or that a turn limit in this world applies elsewhere. Repeated contact, overlap geometry, sensor limitations and the timing of pump recovery are plausible explanations to test after the primary comparison.
