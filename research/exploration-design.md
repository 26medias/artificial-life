# Can a body learn when to leave a familiar route?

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
