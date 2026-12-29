# Can individuals learn when to take energy from one another?

[Artificial Life](../README.md) · [Plan 30 in the research log](README.md#30--can-individuals-learn-when-to-take-energy-from-one-another) · [Glossary of learning](../GLOSSARY.md#learning) · [Read the results](exchange.md)

> A pump is a part of this simulated body that can move energy between touching animals. An animal can try it even when nobody is there. The timing of those attempts helps us distinguish a useful habit from a lucky collision.

Place six initially identical mobile organisms together. Each can move and pump energy across its boundary in the same decision. Every individual learns both actions from changes to its **own reserve**. The field has no predator or prey roles. Taking, giving, moving and resting are supplied motor abilities. There is no reward for approaching, touching, withdrawing, attacking or helping.

The [private movement study](motor-learning.md) used one action per tick and a single individual. The [pursuit study](pursuer.md) gave one body a designed response and another a controller trained on previous encounters. This experiment removes the assigned behavioral roles. It tests a possible conflict between the consequences for one body and the consequences for its population.

## Physical and learning conditions

Use a [periodic open field](../alife/habitats/basin.py) of side 3.2 with 16 × 16 stock cells. The spatially varying ceiling has scale .08, with .05 of the missing amount restored per tick. Movement speed is .10. Each body has radius .125, pays .010 per step plus .003 for moving, and passively takes up to .04 of the available stock at its destination. Every body leaves .025 of an identical chemical per tick. The tracer diffuses and decays. There is no metabolic charge for that passive trace.

For a pump cost of .006 a body can either offer .055 or try to withdraw .055. Transfer requires swept contact during the tick. Requests are split across all touched bodies. Both directions can operate in the same encounter. A recipient keeps 90% of what was paid. An idle pump is free. There is no recovery period. Set the opening reserve to 512 and the ceiling to 1,024. Even if every other body took from one body at the maximum rate on every step and it gave away its own maximum, it could survive the 1,024 decisions. This removes death, energy limits, births and survivor bias from the learning comparison.

The body samples the stock and tracer at its center and eight tips at radius .13. Eight rays of length 1 see the nearest surface in each direction, with presence, distance, motion and contact. All physical surfaces here have the same appearance. Use contrasts around the complete ring as movement features with a separate weight for rest. Movement weights are shared under rotations. Use scalar summaries of the local measurements for the value function and pump choices. Pump choices have separate coefficients for idle, take and give. No coefficient is initialized with a preference. The movement and pump distributions are independent given private weights and the current observation. Both learn from the same error. Changes to the reserve enter **only** through learning.

Use the [private actor and critic](../alife/neural/reinforcement.py) with actor step .25, critic step .10, discount .8, trace .65, full retention, maximum norm eight and energy units of .05. Start all weights and traces at zero. At decision 1,024 incorporate the final experience, save the weights and discard that decision. Do not update any shared weight. The actor learns in the same bodies as its interaction partners.

## Comparisons

Run 256 physically paired worlds per condition, seed 123211. Repeat in full with these changes separately.

- **Sealed** makes the pump unable to move energy while preserving command costs.
- **No image** removes presence, proximity, motion and contact in the controller. The tracer, stock and actual energy consequences remain.
- **No contact reading** removes the binary overlap measurement alone.
- **No odor** leaves the tracer physically present and blocks its reading.
- **No learning** freezes both readouts at zero. All commands have uniform marginal probability.

Track stock intake, actual expenditure, withdrawal, offers, injuries, total transfer loss, net change, movement, contact and command rates. Keep a time course of these values, check energy accounting and retain individual final weights. Do not classify a command as a successful transfer when it misses.

### Compare responses to the same scene

Place each saved actor in a measured scene with one other stationary body. Use eight equally spaced bearings. Hold the stock constant, clear the tracer and set both velocities to zero. Compare center separations .20 (overlap), .33 (reachable in one movement), .70 (visible) and 1.40 (outside vision). Measure expected commanded movement toward the surface and probabilities of withdrawal and offer. These are single decisions with learning frozen. Compare the difference in withdrawal probability between .20 and 1.40 with the difference learned with a sealed pump. Expect a larger difference from learning with a functional pump. Also inspect movement at each tested distance without predicting its sign.

### Distinguish timing, personal gain and population cost

Return all six saved actors to a fresh world with new stock, placements and draws (seed 123239). Run 256 decisions with learning frozen. Give every body a functioning pump for this test, including learners that experienced a sealed pump. Retain sensory blocks in the corresponding conditions. Measure the value of the focal body's pump, choosing slot zero before running. Compare four branches to the intact run.

1. Replay the exact recorded pump commands to check identity.
2. Delay the focal body's own pump commands by 64 ticks circularly. This preserves its command counts and effort cost.
3. Close just that body's pump.
4. Close every pump.

Here frozen command probabilities cannot depend on previous transfer or reserve. With these ample reserves and no pump recovery, the motor choices, contact opportunities, field and trajectories should stay identical across the four interventions. Check that property directly. The replay is a measurement intervention only. No live policy ever sees a future command.

Primary predictions are a positive response contrast against sealed learning, higher personal net gain with the learned timing than with its own shifted schedule and higher personal net gain than with its own pump closed. The last contrast includes missed effort. The group spends energy whenever anyone activates a pump, and net transfer dissipates energy by construction. Calculate the group cost and test its physical decomposition. Compare each contrast with the same interventions after learning with the sensory blocks and the two other controls. Treat the fresh tests as measurements of frozen policies from this cohort, without inferring that more descendants would carry them.

Use one contrast per independent world, averaging repeated bearings and individuals within world where applicable. Report mean differences and descriptive 95% percentile intervals from 32,768 paired bootstrap draws, seed 123257. Archive the paired measurements. No fitting or policy selection across these worlds.
