# Can the last movement distinguish places that feel alike?

[Artificial Life](../README.md) · [Plan 95 in the research log](README.md#95--can-remembering-how-you-arrived-make-you-forget-where-you-are) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory) · [Read the results](context.md)

> Two intersections can look identical. Remembering the road you took to get there might tell them apart. It might also make a familiar intersection seem new if you arrive from the other side.

A learner that [stored each local sensation as a place](routes.md) often confused places covered by the same material. It also had many empty slots. Will remembering **how the body arrived** help? The risk is splitting one physical place into many records and forgetting how to proceed.

Specify this test before running the new worlds. Reuse the twelve trained, frozen encoders of the route study, in the same order. Draw fresh independent batches of 256 worlds per encoder and body, using the old world seeds plus 100,000. Keep the habitat, sensory noise, random motor assignments, exploratory movements with full stores, two changes of need and four choice rules from the [route protocol](routes-design.md). Test the plane, volume and network with four repeating textures. Test the plane with independent textures as a check on damage when current sensation is already informative.

## A private record of the past

Use the following keys for sensory matching. Every entry includes the current normalized code. Each extra code is normalized separately and each extra command is a one-hot vector. Concatenate these parts, normalize the result and use the same 0.96 cosine threshold. Before there is a past reading or command use zeros in that part. No record gets a clock, a coordinate or a hint about whether two readings came from the same place.

| Key | Additional parts |
|---|---|
| Current | None |
| Command | Last motor command |
| Reading | Last sensory code |
| Arrival | Last sensory code and last motor command |
| Two | Each of the last two codes with its own command |
| Delayed | The sensory code and command from eight moves ago |

The delayed control has the same number of components as arrival. It changes their temporal connection to the present and takes longer to fill initially. It can contain useful information in a small world. The command control can capture a directional bias. The reading control can recognize the preceding texture without access to the action.

Compare 32 slots, the original limit, with 200 slots, enough to avoid replacement even if every input is novel. Keep the same threshold, tie breaking, valuation, backup and replacement rules. Each record can store one destination and one measured intake vector per motor. Wider keys and larger memories are free in this test. These comparisons do not fix total bytes or computational cost.

## Predictions and checks

The primary comparison is the change in the probability of filling the missing store by move six with **arrival minus current**, using planning on the plane with four textures and 32 slots. Ask whether useful history requires more capacity, whether a stale context has the same effect, and whether the direction holds in the other bodies. Include both signs of every contrast. Compare the planner with looking one move ahead, rewiring destinations and random movement. Use the paired physical and choice checks of the route study. Verify identical exploration, physical layout, and random movement under all memory interventions within a body.

During exploration record the fractions of all observations that reuse a record first written at another site, reuse a record from the same site, or create a new record. Within the last category, count new records created while a key from that site still exists. At the first decision after need changes, measure the fraction of commands with known consequences at the current key. A lower rate of false matches alone could come from treating every experience as completely new. Report the effect on behavior alongside recognition and knowledge of actions.

Average both needs within a world and weight worlds equally within each fit. Use all twelve independent fits and their new batches, seeds 207101–207112. Use 32,768 paired resamples of whole fits, seed 307201, for pointwise 95% intervals. Show the primary effect per fit. This tests the utility of a supplied form of temporal memory. It does not test whether a learner would discover that form or adjust its history length on its own.
