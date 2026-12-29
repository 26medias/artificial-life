# Can a body learn when to leave a familiar route?

[Artificial Life](../README.md) · [Plan 98 in the research log](README.md#98--can-an-animal-learn-when-to-leave-a-familiar-route) · [Glossary of learning](../GLOSSARY.md#learning) · [Read the results](exploration.md)

> An animal following a familiar route can choose to take a random step instead. When is exploring worth the detour? We can swap schedules among animals while keeping the same total amount of exploration in the population.

A [feeding study](sustenance-design.md) turned up a problem with accurate memories. In an exploratory check of all twelve fits, 45.75% of the individuals using the current reading with distinct textures repeatedly reached one nutrient and never reached the other in 768 moves. Every uniformly moving individual reached both, yet mean reserves in the second half of life were low. Can a neural regulator learn to change how often the body tries a random movement?

## Separate memory from willingness to use it

Give the body the same 32-slot private transition memory keyed by the current sensory code, the same planner and the same two stores. It learns the outcome of the action it actually executed. At every step the body can use the highest scoring command or take a uniform draw over all commands. Both decisions use the same motor tie draws. They always agree if all scores tie. An override can also happen to select a highest scoring command.

Use a [regulator](../alife/neural/regulation.py) with three sensory frames, 24 hidden units and four bounded concentrations with passive retention and inhibition. Its frame contains the five-dimensional local code, both store fractions, both intake measurements from the preceding movement, the highest predicted value among the current actions and the fraction of commands with a recorded outcome at this sensory record. One learned affine projection of concentrations followed by a sigmoid gives the probability of using the uniform draw. A value network sees the frame and concentrations. No aim, body type, site identifier, explicit time, nutrient discovery flag, next sensory reading or other individual's state is available to either network.

The planner, sensory matching, mixture between two motor distributions and lower store as the learning objective are supplied. The probability of using a random command is trained across lives. Sensory associations, routes and regulatory state are private and start empty. The body never receives an extra reward for novelty, exploring, changing strategy or finding both sites.

## Development

Use route encoder 207101 for development only, with training initialization and schedule seed 217101. Use a plane with distinct textures, fresh layouts, command permutations and intake sites. Drain each store by 1/16 per move as before. Draw 128 worlds per batch and follow the first 160 movements. Try 400 batches. Use Adam at .004, gradient norm bound one, discount .98, trace .95, value loss coefficient .25 and motor entropy coefficient .001. The reward for each movement is .05 times the lower store after metabolism and absorption. Use the log probability of the executed command under the full mixture, including ties. No gradient passes through the discrete choice or the world.

Check that both fixed extremes reproduce the existing planner and uniform motor. Check timing, transfer with unchanged weights, finite learning, and consistency across the general engine, recorded trajectories and accelerated training. Inspect the development fit and document any changes before the remaining eleven fits. Keep every follow-up fit. Do not use development as a unit of evidence.

## Tests to fix before the follow-up

Use fresh worlds with the plane, volume and directed network. Keep the same regulator parameters despite changing the number of motor commands. Include distinct, twelve and four available textures. Preserve the pairing of layouts, initial sensory noise, random draws by moment and motor wiring across interventions. Outcomes can change later readings.

- Compare the learned regulator with fixed probabilities of 0, 1/32, 1/16, 1/8, 1/4, 1/2 and 1. Assess the best fixed rate in each fit after observing outcomes and name that advantage.
- Take the actual binary override history of every learner and assign it to the next world within body and texture. This intervention preserves how often the option is used at each step and the serial structure of the complete histories. It removes the match between one individual's experience and the timing of its own overrides. The externally applied schedule is a control. The normal controller never sees another's history.
- Replace internal levels by .5 just at the regulator. The planner still uses the real deficits. Distinguish choices to draw uniformly from movements outside the set of maximum-scoring commands.

The primary question is the change in mean lower store from using the body's own timing compared with the reassigned timing on new planes with distinct textures. Use movements 385–768. Also report first encounters with both nutrients, time with both stores above zero, early and late override rates, actual departures from highest-scoring commands, the comparison with the best fixed rate and transfer. A repeated action can be useful. Leaving a route does not by itself show that the learner is seeking information.

## Development result and fixed follow-up

The first fit completed all 400 batches. Over its final twenty batches the rate averaged 7.10%. Actual movement outside the maximizing set occurred on 3.32% of steps. On 96 new planes with distinct textures its mean lower store during moves 385–768 was 61.12%. Reassigning the binary exploratory choices to the next body gave 55.54%. The best of seven fixed probabilities, 1/4, gave 61.68%. Across the three bodies with four textures the learned controller reached 9.96% and the unmodified planner 18.03%. The small CPU and GPU checks also verified replay of the body's own schedule, shared motor draws, the fixed extremes and correspondence of ordinary and graph-based training on the same inputs.

Keep the development method unchanged. Fit 217102–217112 using encoders 207102–207112. Draw 96 worlds per body for each, with seeds equal to the **training** seed plus 400,000 for the plane, 410,000 for the volume and 420,000 for the network. Use named draws in blocks of 32. Preserve layout, movement wiring, start and nutrient sites across texture settings. Follow 768 movements. Keep all worlds, including those that reach no nutrients. Calculate the best fixed result separately within each fit on the same evaluation worlds. This comparison gets to see the outcomes. In the pooled comparison use one rate for the entire mixture within each fit.

Keep the primary comparison above. Contrast the role of the direct internal channels by masking only those two. The best action score can still convey information about bodily need. Show the seven fixed results, the override rate over time and performance on the other bodies and textures. For description, record the number of distinct nutrients encountered **before** each decision. Compare the realized override rates when none, one or both have been encountered. Only the observer makes this classification. It is correlated with many other differences in history.

Take equal means across starting individuals within each setting, then across relevant settings within each fit. Use paired resampling of eleven follow-up fits with seed 617201 and 32,768 repeats for descriptive pointwise 95% intervals. Report all eleven primary effects separately. Keep the development fit in the archive and exclude it from the estimates. Every secondary comparison is exploratory.

The [observer](../alife/analysis/exploration.py) records the commanded movement, a bit mask of the highest scoring commands and the binary choice of a motor distribution. It retains the learned rates rounded to the nearest 1/255. Rounding occurs after the trial. Replaying the individual's own binary choices must reproduce every movement and score mask. The intervention replaces the draw at a threshold of 0.5, leaving all motor and sensor draws unmodified. In the reassigned control, world `i` receives the schedule from world `i − 1` with wraparound. Draws for all seven fixed probabilities are nested. Verify that every recorded departure requires a random draw, and whenever the overall motor draw winner is among a planner's maxima the two movements agree. Reconstruct visits and stores independently using the physical layout.
