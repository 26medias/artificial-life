# Can a body learn when to use an acquired sensory link?

[Artificial Life](../README.md) · [Plan 64 in the research log](README.md#64--can-an-animal-learn-when-to-trust-its-nose) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory) · [Read the results](arbitration.md)

> One part of a brain uses odors to recall what happened in daylight. Another proposes a move without making that link. A third part decides how much each proposal counts. Does it learn when an otherwise useful skill is unreliable?

A connection between smell and sight [helped during direct approaches](twilight.md) and [cost a lineage time alive in a crowd](daylight.md). In the [movement price experiment](night-cost-design.md), making movement free at night improved the learners' share for all seven follow-up motors. Those results informed this design. Here the outcome is the short-term return from action. Following a population through generations is a separate question.

## What a body can do

For each of the eight [existing visual motors](nocturnal.md) give a body two copies with the same frozen weights. One learns 54 private connections from paired sensory scenes at rate .1 and the other keeps those connections at zero. Both can remember smells experienced in darkness. Both observe the same lived history, including the same recent actions through body motion. Each proposes probabilities for rest and eight directions.

A gate assigns a weight between zero and one to the first proposal. Mix **probabilities** with that weight and its complement. Draw one action. Each proposal has its own working state, concentrations and records. The link forms independently of its influence on action. Reducing its influence preserves the acquired map. Children get fresh wiring, blank stores and empty concentrations.

The gate sees three successive 15-value summaries. Each contains the two contact feedbacks, speed, fatigue, log mean chemical strength, relative range of strength around the body, relative variation across sites, velocity projected along the sensed direction, the two recall outputs of each motor, their movement probabilities and the total variation distance between proposals. The gate has no habitat, tick, target, material or lineage label. Its features are designed and can contain clues to context. Previous responses of the two recurrent motors already contain history.

- **Pool.** A 24-unit tanh layer reads the summaries and four concentrations. Four sigmoids control secretion. Use the [reference dynamics](../alife/neural/regulation.py) every tick. Retentions range from .58 to .96, uptake from .63 to .19 and the first two pools mutually inhibit secretion. A sigmoid reads the updated concentrations.
- **Direct.** Use the same network, with zero concentration feedback. Read secretion directly. This removes both accumulation and its feedback. The first three frames of input history remain available in both versions.

Initialize the final linear readout to zero for an even mixture. Both versions have 1,810 parameters including a separate training critic whose gradients stop at its inputs. The actor and critic have the same initialization in a paired comparison. The two motor networks are frozen throughout. Updating the gate is offline reinforcement learning across lives. The sensory map, memories and concentrations change privately during a life.

## Environments and training

Use 48 decisions in daylight followed by 48 in darkness. Eight receptor sites sample nine chemical channels with a fresh permutation for each body. The field retains seven releases. In daylight a 64-ray spectral eye sees the scene. Each body has a movement cost of .016 per active decision.

1. In the [sparse world](../alife/habitats/encounters.py) a single body experiences repeated approaches. The launches aim near that body. There are no other residents.
2. In the [shared world](../alife/habitats/daylight.py) eight founders in sixteen slots live among forty drifting surface slots. Each living body also emits .05 units. Birth, competition and death can occur. All residents use the same gate weights.

Each decision earns material gained minus harm minus movement cost. Use only the acting individual's events. Stop credit at death and at tick 96. Give each habitat half the average actor-critic loss over its living decisions, with discount .97, trace .90, critic coefficient .25 and no entropy bonus. Use Adam at .006 with gradient norm clipped at one. Each of 400 updates draws 128 single lives and twelve communities. No checkpoint selection. Initial and single-world schedule seeds are 174101–174108 in motor order. Shared schedules add 100. [Window sampling](../alife/learning/windows.py) gives each batch a distinct stream. Development checks used other seeds and the first motor.

## Matched tests

Use 4,096 new sparse worlds and 256 new shared worlds per motor, seeds 174301–174308 and 174401–174408. Use the same starts and stochastic draws across treatments within a habitat. Recompute the sensory histories along each trajectory. Check first-day agreement before the linking ability affects movement.

The primary score is net gain per 1,000 living decisions **after dusk**, equally weighted between the two environments. Count all living actions, including an action that ends a life. Sum each numerator and denominator within a habitat and motor before dividing. No score for having children or surviving. The primary contrast is pool minus the best of five constants (0, .25, .5, .75, 1) **chosen separately for each motor** by its score across both test habitats. This gives the fixed controls hindsight. It asks whether any one of these five fixed mixtures could replace regulation over both settings.

Additional comparisons use the direct gate and a separate fixed weight for each habitat. For the latter, estimate the mean night weight of the pool gate on independent lives, using 1,024 single worlds and 64 communities, seeds 174501–174508 and 174601–174608. Clamp to these means on test worlds. This control receives the habitat identity from the experimenter. It can reveal whether adapting within a habitat helped beyond a different typical weight for each one. Record gain, harm, effort, weight, its variation and the proposal disagreement.

Test transfer without refitting on two changes to the sparse habitat. Replace aiming with free drift or reverse material effects at dusk. Use the same single-world schedule as the main test. Compare both gates with the two pure proposals and the fixed weight calibrated in the ordinary sparse habitat. These are sensitivity tests. We did not train on either change.

Show motor 167011 separately. Use matched resampling of the other seven starting motors with replacement (32,768 draws, seed 174701) for descriptive pointwise 95% intervals. Report every primary difference. Performance across these controllers in two tasks cannot establish general regulation, conscious emotion, lifetime acquisition of the gate, or a survival advantage.
