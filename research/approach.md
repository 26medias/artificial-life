# One injury changes the next approach

[Artificial Life](../README.md) · [Study 09 in the research log](README.md#09--can-a-single-injury-change-how-an-organism-moves) · [Glossary of learning](../GLOSSARY.md#learning)

> In this world moving objects can feed or injure an animal. The animal sees their surfaces and feels the outcome of a touch. Compare its response to the same approaching object after giving it two different first experiences.

**Can an organism learn to move away before it gets hurt again?** After a single encounter, a trained controller usually propelled its body toward a previously beneficial surface and away from a previously harmful one. The behavior depended on the surface's appearance. It persisted when the surface was moving away.

[Protocol](approach-design.md) · [Individual measurements](../results/navigation/evaluation/) · [Fitted weights](../results/navigation/policies/) · [Replay an encounter](https://26medias.github.io/artificial-life/inspect.html?record=encounter-contact-503.json)

![Free outcomes, return contacts and initial propulsion for each of 15 policies](../results/navigation/approach.png)

## The organism gets a motor and an eye

Release moving surfaces into a continuous square world. The organism can rest or propel itself in eight directions. Each active step costs .004. At contact the surface disappears and changes the organism's account by +1 or −1. Four materials have new random six-channel spectra in each life. Two help and two hurt, with stable effects during the life. The organism senses a noisy image of nearby surfaces through 32 rays with occlusion. Touch samples the material, and bodily feedback reports the consequences.

During training, an actor-critic algorithm optimizes the account. It receives no reward for escape, approach, speed or direction. The brain has a designed symmetry between motor directions, a learned sensory encoder and decoder, attention, and shared projection of visual and tactile spectra. The latter makes matching feasible. Compare three designs.

- **Hybrid** adds an eight-entry associative store, a private plastic layer and four internal levels controlled by learned secretion with separate kinetics. Two drives are trained in part to track recently sensed benefits and injuries.
- **Unanchored** has the same modules with no targets on those drives.
- **Recurrent** uses a larger recurrent cell in place of the three additional systems.

The first two use 14,006 trainable parameters and 1,168 bytes of private state per individual. The recurrent reference uses 14,010 parameters and 124 bytes. Storage, pathways and inductive biases differ substantially. A reference failure here cannot establish what recurrence alone can learn with different training or memory.

Use all five fits of each design after 1,000 updates of 256 lives × 96 steps. Freeze shared weights during the tests. Only the individual's memories, fast weights, working state, internal concentrations and body can change. The [design](approach-design.md) gives release schedules, motor geometry, learning settings and seeds.

## First movement and eventual contact are different outcomes

Branch a life at the first encounter, changing only its consequence. Force rest until the test. After eight empty ticks the body has no current feedback. A surface approaches from a new bearing, starting .75 units away and moving at .120 units per tick. The two subjects have the same current sensory image and action draws. Give both 14 ticks to move. A resting subject would be hit. We also ran a separate [unexposed comparison](../results/navigation/naive/) in which the first 14 ticks were empty. The test then starts at the same age.

| Controller | Contact when unexposed | After benefit | After injury | First propulsion after benefit | After injury |
|---|---:|---:|---:|---:|---:|
| Hybrid | .9291 | 1.0000 | .0001 | .953 | −.527 |
| Unanchored | .9839 | 1.0000 | .0000 | .957 | −.509 |
| Recurrent | .9730 | .9730 | .9729 | .014 | .014 |

Propulsion is the expected unit motor request projected onto the initial bearing, with rest contributing zero. Positive means toward the surface. Means give equal weight to each of five fitted networks. Each faces 2,048 paired test worlds, reused across fits. The unexposed hybrid mean varies from .706 to 1.000. With experience all 10,240 hybrid trials after a benefit made contact. One trial after injury did. Those counts describe the simulations, with five independent training seeds.

After injury the hybrid's mean absolute transverse command was .763 and its probability of resting was .005. It turns aside as it moves away. With a beneficial history, those values were .227 and .007. The mean contact time after benefit was 3.66 ticks. Assigning a value of 15 to a trial with no contact gives 15.00 after injury. This censored number cannot tell us when those trials might eventually make contact.

Use **New approach** to compare [hybrid](https://26medias.github.io/artificial-life/inspect.html?record=encounter-contact-503.json), [unanchored](https://26medias.github.io/artificial-life/inspect.html?record=encounter-latent-503.json) and [recurrent](https://26medias.github.io/artificial-life/inspect.html?record=encounter-recurrent-503.json) recordings. The viewer uses separate CPU examples. It plots actual sampled behavior and can show the expected movement before sampling.

## What was learned?

Change just the returning material to a new spectrum. The hybrid now makes contact with probability **.027 after benefit and .998 after injury**. A general tendency to flee after injury would predict the opposite. In these training worlds, having met a harmful material makes the next *different* one more likely to help. The [assignment study](priors.md) changes just that relationship and finds a reversal.

For each paired world, subtract the effect on the new surface from the effect on the familiar surface. Each effect is the difference in contact probability after benefit versus injury. This specificity score can range from −2 to 2.

| Controller | Familiar effect | New effect | Specificity | Range across fits |
|---|---:|---:|---:|---:|
| Hybrid | .9999 | −.9710 | 1.9709 | 1.8887 to 1.9951 |
| Unanchored | 1.0000 | −.9368 | 1.9368 | 1.8384 to 1.9937 |
| Recurrent | .0001 | −.0001 | .0002 | .0000 to .0010 |

After 96 empty ticks the hybrid's familiar contrast was still .9999. This retention test contains no interfering experiences. [Interference](retention.md) and reversals can be more difficult.

**Would a faster approach change the decision?** A familiar harmful surface initially elicited propulsion of −.571 when stationary, −.547 at .060, −.527 at .120, and −.507 at .180. At .180, faster than the training range, it still hit in 4.6% of trials. A *receding* surface at −.120 elicited −.618 after injury and +.949 after benefit. Catching it was mechanically impossible. This is evidence for a learned response to a cue, with substantial wasted motion. It leaves [speed as a predictor](motion-design.md), imminent danger and subjective fear as separate questions.

## Free behavior

In a separate test no commands were forced. Moving surfaces could overlap, miss, intercept the subject, or block each other from view. Net outcome sums over 96 ticks. Active is the fraction of ticks with propulsion. No injury is the fraction of lives without a single harmful contact.

| Controller | Benefits | Injuries | Active | No injury | Net | SD across fits |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid | 3.344 | .961 | .896 | .414 | 2.039 | .056 |
| Unanchored | 3.412 | 1.014 | .891 | .390 | 2.056 | .085 |
| Recurrent | 3.770 | 3.703 | .621 | .009 | −.172 | .046 |

The same 2,048 worlds with a stationary subject yielded .079 mean net, with uniform random commands −.257. Only four of ten hybrid lives escaped injury entirely. The paired test is an isolated encounter with prior knowledge. The free test requires gathering that knowledge and acting amid multiple moving surfaces. The subjects remain alive for all 96 steps by design.

## Which channels matter?

Apply one intervention throughout conditioning and test. Use the same intervention in a separate free life. The last column compares the two familiar histories. Values average over the hybrid fits.

| Intervention | Free net | Familiar contact effect |
|---|---:|---:|
| Intact | 2.039 | 1.000 |
| Reset private state every tick | −.232 | .000 |
| Block outcome feedback | −.312 | .000 |
| Rotate tactile spectrum channels by one | −.301 | −.973 |
| Remove visible spectrum | −.291 | −.980 |
| Remove visual motion channels | 2.007 | 1.000 |
| Remove previous recurrent state | 1.957 | 1.000 |
| Block association reads | −.287 | −.971 |
| Disable private weight changes | 2.034 | .999 |
| Block regulation | 2.078 | .999 |

The [blocked recall example](https://26medias.github.io/artificial-life/inspect.html?record=encounter-blocked-503.json) illustrates how a familiar material can be treated as new. A reversal of sign has a different interpretation from a zero effect. Removing feedback also suppresses the contact-triggered update in this controller. Whole-life interventions can affect acquisition, later memory and the immediate decision.

Blocking regulation or motion has little effect on net return. The probability of an injury-free life changes from .414 to .333 or .206 respectively. Net outcome can hide a change in willingness or ability to take risks. The internal level associated with injury averaged .155 after injury versus .115 after benefit at the return. Its auxiliary training target and the small effect of blocking it both limit psychological interpretation.

## Where the strategy breaks

Transfer the same weights without retraining. With 16 or 64 rays the hybrid earned 2.012 and 2.040 respectively. With motor inertia, net was 1.983. Lowering maximum propulsion from .065 to .040 gave 1.918. Further changes were less forgiving.

| Habitat or body change | Net | Mean injuries |
|---|---:|---:|
| Fatigue reduces effective propulsion | 1.395 | 2.092 |
| Twelve different materials | .647 | 1.536 |
| Optical noise increased from .035 to .25 | .770 | 1.573 |
| Surfaces drift independently of the subject | −.035 | .519 |
| Reverse effects halfway through life | −.132 | 1.897 |
| Independent consequences per surface | −.338 | 1.970 |

Opportunity counts change with geometry. In drift, the subject has few contacts and still pays for movement. In unpredictable worlds contact cannot reliably predict the next encounter. Even in the reversal case it fails to earn a positive mean. These are material limits on using the policies in open habitats. [Competition with reproduction and mortality](capacity.md) tests a different setting.

## Independent execution on CPU

We [repeated the primary tests](../results/navigation/replication.json) on CPU using all 15 sets of weights fitted on CUDA. All 122,880 return trials matched on contact and timing (two signs × two appearances × 2,048 worlds × 15 fits). The largest discrepancy among initial rest probabilities and motor projections was .00000831. Of 30,720 free lives, one differed on an aggregate count. For the unanchored fit 541 in world index 1290, CUDA gave 79 active steps and CPU gave 77. Both gave three benefits and two injuries. This changes the account by .008 for that life. Matching aggregate counts do not imply identical trajectories.

## Reproduce

The full training and evaluation commands write to `runs/`. Start with evaluation and add `--root results/navigation/policies` to use the published weights. The naive diagnostic reads those weights by default.

```bash
python -m alife.experiments.navigation --device cuda --graph
python -m alife.experiments.evaluate_navigation --device cuda
python -m tools.audit_navigation runs/navigation-eval
python -m alife.experiments.naive
```

For an independent CPU check on a single fit use the following. Omit `--seeds 503` to repeat the primary tests on all networks. Matching seeds here pair the same CPU-generated inputs and action quantiles across devices. The comparison checks per-world gain, injury and move counts, contact times, and errors in the first propulsion and rest probability. It does not compare independently trained networks across devices.

```bash
python -m alife.experiments.evaluate_navigation --root results/navigation/policies --seeds 503 --primary --out runs/check-cpu
python -m tools.compare_encounters runs/check-cpu
python -m tools.audit_navigation
python -m tools.plot_approach
```

The [published summary](../results/navigation/evaluation/summary.json) contains means, dispersion across fits and uncertainty on individual fit estimates. The compressed ledgers support independent recomputation of free outcomes and the primary paired effects. The plot requires Matplotlib. See the [framework guide](../FRAMEWORK.md) for making additional paired recordings.

---

**Related experiment** · [Which memory tells a creature to dodge?](recall.md)
