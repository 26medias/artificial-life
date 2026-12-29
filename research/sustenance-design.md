# Can an individual learn which memory helps it stay fed?

[Artificial Life](../README.md) · [Plan 97 in the research log](README.md#97--can-an-animal-learn-from-meals-which-route-memory-to-use) · [Glossary of learning](../GLOSSARY.md#learning) · [Read the results](sustenance.md)

> Finding one meal can leave an animal with a route it keeps repeating while its other nutrient runs out. Here the animal can change which kind of route memory it uses based on what happened to its two food reserves.

Predicting sensory changes can help an organism choose a memory, yet that choice need not keep the body fed. In the [forecast experiment](forecast-choice-design.md) the first nine fits each fell short of the best fixed 32-slot readout in a mixture of settings. Ask what happens if a body faces both needs throughout its life and updates its choices from its own reserves. Specify the comparison before testing these new lives.

## Physiology and action

Keep the [three bodies, sites and private motor permutations](routes-design.md). Give each body two initially full stores. On every movement, consume 1/16 of each store's capacity, stopping at zero. Then take in the material at the site entered. Each nutrient immediately fills its corresponding store. A body can move with an empty store. There is no separate exploration phase, imposed change of need, mortality, offspring or reset. Follow 768 consecutive decisions.

The learner senses the local noisy mixture, the intake from the previous move and both current store fractions. Give it three [private memories](context-design.md) with 32 records each. They use the current code, current and previous codes, or both codes and the previous command. Each memory learns from the movement that actually happened. At every movement the chosen memory scores commands by planning over its records using both current deficits. Equal scores use a uniform motor draw. All memories start empty. The reader, planner and intake valuation are programmed.

Every six movements the body chooses a memory. It can change motor commands within that interval. Give its [private actor and critic](../alife/neural/reinforcement.py) one action per memory, one scalar prediction and zero starting weights and traces. The actor has one logit per option and no prior. Use learning rates 0.25 and 0.10, discount 0.8, trace coefficient 0.65, full retention and norm bound 8. At a choice, report the mean of the **smaller** store fraction after each of the six preceding movements. The first choice has no feedback. No nutrient identity, next sensation, target position or other body's experience enters this preference update. The monitoring rule and scale are supplied. The policy can learn an individual preference, with no explicit input encoding which situation it faces.

## Comparisons

Start each of the following conditions from the same physical state. Pair the sensory noise, motor tie draws and memory choice draws by moment. Changes of action can lead to different later experiences.

- Learn from the lower store, leave the preferences at zero for uniform choices, or learn from the negative of the same measurement. These three should have identical movements over their first six steps.
- Use each of the three readouts throughout life. Repeat with a single 96-slot memory of each type. The larger memories can hold the same number of links as three smaller ones. Key widths and processing costs differ.
- Draw every motor uniformly. The body still consumes reserves and absorbs nutrients.

After 576 movements of the learning condition, copy the body, all its records and its private preferences. Run 192 more movements on the same future draws with the preferences held fixed. In a matched copy set only the actor weights to zero and likewise stop preference learning. The two copies retain all their route memories and continue updating them. They both omit any outstanding update to the actor. This checks the effect of using a preference already formed, separately from the history that formed it.

## Measurement

The **primary effect** is the change in the average lower store fraction over decisions 385–768 with reinforcement compared with uniformly selecting a memory. Include empty stores and every starting body. Report the trajectory in eight blocks of 96 moves, the reversed feedback control, the late preference removal, each fixed readout and the best fixed readout at each capacity. Compute the best fixed mean over the entire mixture of settings separately in each fit. Measure the proportion of steps with both stores above zero, how often the body enters each nutrient site and how often each memory determines action. These describe reserve regulation. They cannot establish a survival advantage.

Use the twelve [frozen sensory encoders](../results/routes/) in their original order. Draw fresh batches of 96 worlds per body with the original world seeds plus 300,000. Cross plane, volume and network with independent material draws, twelve and four available textures. Hold the layout and draws fixed across texture conditions. Use named future draws in blocks of 32. No training on these batches takes place outside the individual's life.

Store commands, choice histories, layouts, selected measurements and late branch state summaries. Reconstruct each movement and its reserve changes from the initial conditions and commanded motions using integer sixteenths. Verify matched starting positions, the first bout and the state at the branch. Rerun the learned decisions and paths from the same random inputs.

Weight worlds equally within a setting, all nine settings equally within a fit and all 12 fits equally. Use 32,768 paired resamples of whole fits, seed 507201, for descriptive pointwise 95% intervals. Show every paired primary difference. All other comparisons are exploratory. Do not select fits on performance.
