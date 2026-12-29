# Can an organism learn routes before it needs them?

[Artificial Life](../README.md) · [Plan 94 in the research log](README.md#94--can-an-animal-learn-a-route-before-it-gets-hungry) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory) · [Read the results](routes.md)

> Imagine exploring a town before you know whether you’ll need food or water. This agent can record which moves connect one local sensation to another. When a need appears, a planner we built can use those private records to look for a route.

A body explores while both reserves are full. Then one becomes empty. Can a record of its own actions and sensory changes help it reach the newly valuable nutrient on the first try? Does it matter which way the recorded transitions lead?

This is a test of **learning during one life**. Supply the machinery for recognizing a sensory pattern, recording what followed an action and planning over those records. Learn no routes outside the life being tested. Use the same machinery on three bodies with different movement options and no common coordinate system. We specified the comparison before fitting the encoders or running any routes.

## Information available to the organism

A contact receptor samples twelve continuous channels at the current position. Mix five independent uniform concentrations in [−1, 1] through five orthonormal columns in twelve dimensions. Generate one mixing matrix per fit. Add independent normal noise with standard deviation .035 to each reading each time it is made. Supply the two current store fractions and the two amounts absorbed on the preceding step. The learner also has a copy of its own preceding motor command. It does not receive a location, a bearing, a map, a resource label for a place, a distance to a target, or the simulator clock.

Fit a fresh [point encoder and decoder](../alife/neural/encoding.py) with a five-dimensional tanh code and 32 hidden units in the decoder. Use Adam at .01 for 384 batches of 256 independent noisy readings. Minimize squared error reconstructing the underlying twelve channels before noise. These samples have no motion, reward or trace of the worlds to be explored. Freeze the encoder. Measure reconstruction on a separate set of 4,096 readings. Normalize codes for matching.

## Learning and acting

Each body has 32 private entries. Recognize a stored key if cosine similarity reaches .96. Otherwise open a slot, replacing the oldest if full. Use the first sample as its key. Clear incoming and outgoing links to a displaced key. For each recognized starting point and command, record the most recent following key and two measured amounts absorbed. Do this on receiving the next sensory frame. The initial decision cannot create an observation of an outcome.

A unit of intake is worth one if the corresponding store is empty and zero when it is full. Multiply each remembered intake by the current deficit in the corresponding store and add the two products. Compute a command's score from its immediate value or .8 times the best remembered continuation, whichever is larger. Use six rounds, starting all continuation values at zero. Unknown transitions have score zero. Choose uniformly among the highest scoring commands. There is no bonus for exploration, proximity, a particular direction or staying in a familiar place. With full stores all actions tie. The valuation rule, discount and backup procedure are programmed.

## Three worlds

One individual per world. Every body gets its own uniform random permutation of commands, held fixed through the life. Initial positions are uniform. Distinct sites provide one unit of one nutrient each on entry. Draw the two sites uniformly without replacement in every world. The supply is renewed immediately. Other sites provide no intake. A full body can still measure uptake but retains no surplus. There is no maintenance cost or mortality in this test.

- A planar body takes a unit step along one signed axis on a periodic 5 × 5 surface. Four motors. It starts at a cell center and samples the material under its body.
- A volume body swims along one signed axis in a periodic 3 × 3 × 3 volume. Six motors. Like the planar body, the endpoints lie on a lattice.
- A body in a network samples one site at a time. One port follows a directed cycle of 24 sites. Each of two other ports follows an independent random permutation of the sites. All three paths are physical connections and the body never reads an index. A shortcut can return to the same site.

Draw new texture independently at each site. Repeat with just four textures per world, assigning them uniformly and independently to sites while holding movement, nutrients, initial conditions and motor draws fixed. These repeated cues test a limit of treating sensory matches as places. Even the distinct textures can collide in code space. A unique texture could function as a landmark.

## A change of need

Observe 192 movements while both reserves are full. From the resulting state, run matched branches with the first or the second store emptied. Include all starting sites, even if already at a nutrient. The body must **enter** a site to absorb anything. Keep learning and moving for six more steps, whether or not the store refills. Pair future sensory noise and motor draws, and compare four ways of reading the same private record.

| Branch | Choice rule |
|---|---|
| Plan | Use six rounds of backup. |
| Immediate | Use one round. All immediate intake predictions are the same as in the planner at the first choice. |
| Rewired | Use six rounds. For continuation only, shift each remembered destination to the next occupied slot, wrapping at the last. Preserve the source, command, validity and immediate intake. |
| Random | Let all commands tie. Keep the same observations and recording rule. |

The **primary estimate** is the probability of entering the needed site within six movements with planning minus that probability with immediate choices on the planar body with distinct textures. Report the result after rewiring, the random baseline, both other bodies, and the corresponding results with repeated textures. Report how often the first command changes between the two needs. Check the first command against shortest paths computed by a separate observer, including how often that command starts a shortest route **when the resource is two or more movements away**. For this conditional measure, exclude starts on the target. Keep this conditional comparison separate from the all-world measure.

For every recorded path, rebuild the physical transitions, contact, and reserve changes from the initial conditions and commands. Verify equal exploration within a match, identical initial one-step values across all four branches and invariance of the random policy to need. No path check can change the action or the recorded memories.

## Replication

Use twelve independent CPU encoder fits and world batches, seeds 207101–207112. Within each fit, use 256 worlds per body. Evaluate on CUDA with the same encoder for all three bodies. Average the two needs within a world and give every world, then every fit, equal weight. Use 32,768 paired whole-fit resamples with seed 207201 for descriptive pointwise 95% intervals. Show every primary effect. Keep all fits. No success threshold determines which fits count. The conditional shortest-route estimate is undefined for a fit with no eligible observations.
