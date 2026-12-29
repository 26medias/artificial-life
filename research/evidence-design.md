# Can a body learn what predicts injury in its own lifetime?

[Artificial Life](../README.md) · [Plan 45 in the research log](README.md#45--is-it-the-color-or-the-speed-that-predicts-injury) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory) · [Read the results](evidence.md)

> Something that looked bright and moved fast caused an injury. Which detail should the animal pay attention to next time? Here each animal can keep track of how well different clues predicted the outcomes of its own encounters.

In [the earlier motion test](motion.md#does-it-discover-which-rule-applies) a controller often withdrew from a fast surface even after six contacts pointed to appearance as the better guide. Can **several learned ways of comparing the same events** give a body the flexibility to change which experiences guide a prediction? First test the prediction itself. A separate experiment is needed to see whether that prediction affects an action.

## Learning two things at different times

Train on randomly sampled contacts with the same receptor calibration and outcome rules as [study 13](motion-design.md). Each sequence draws four independent material spectra. Each contact selects one spectrum uniformly and a speed uniformly from .075 to .135. The visual reading has additive noise with standard deviation .035 on each of six material channels. The contact reading is clean. Both include a continuous speed reading centered at .10 and scaled by .02 and a presence bit. Each sequence uses one of two outcome laws, chosen with equal probability. Either two random materials are beneficial or one side of .105 is beneficial. The complementary contacts cause injury. Neither the law nor the assignment is supplied to the learner.

At each event, predict gain or injury **before** receiving the contact and outcome. This is a controlled stream of receptor measurements. The experimenter supplies an encounter every step. There is no motor, interception, choice of partner or survival filter in this test.

- **Shared learning.** A linear projection followed by a hyperbolic tangent gives 32 coordinates. Learn it on sequences of twelve contacts by minimizing mean negative log probability of the observed outcome at events two through twelve. Use 500 Adam updates, learning rate .008 and 256 fresh sequences per update. The three architectures below start with identical projection weights and receive identical sequences. The only target is the experienced outcome. Training does not identify the relevant features.
- **Private learning.** Keep a record of the last eight contact embeddings and their outcomes. Before adding each record, use its tactile reading to predict the outcome from previous records. Add the log probability assigned to the actual outcome to that head's private score. Scores begin at zero and persist after old records leave memory. Every new life starts empty. The shared projection stays fixed at test time.

Each head normalizes its embedding to unit length. The weight for a remembered measurement with cosine similarity `c` to a new one is `exp(18 × (c − 1))`. Average the remembered outcome counts using those weights, with .04 extra counts per outcome. An empty memory predicts equal probabilities. The remaining design choice is how to combine these forecasts.

| Condition | Embedding coordinates per head | How predictions combine |
|---|---:|---|
| Adaptive | 4 × 8 | Softmax of accumulated private scores |
| Fixed | 4 × 8 | Equal weights throughout training and testing |
| Single | 1 × 32 | One sensory comparison |

The grouping of coordinates, the similarity function and the update rule are designed. Specialization by sensory property is possible. There is no designation of a head for motion or appearance. A pilot with seed 153001, 501 updates and test seed 153002 informed this choice. On event twelve it gave the correct outcome about 92% probability under the material law and 98% under motion when using adaptive weights. The pilot is excluded from all estimates.

## Conflicting histories and fresh events

Use eight CPU training seeds 153011, 153017, 153029, 153037, 153049, 153061, 153071 and 153079. Match test sequences across all fits. The primary test reuses the [six contacts of study 13](motion-design.md#which-rule-is-active-in-this-life). The outcomes and the multiset of physical inputs are identical in both histories. Two events exchange places. This makes the outcomes consistent with material in one history and motion in the other. The two laws make opposite predictions for A slow and B fast, combinations never experienced by these individuals. No test query produces a new contact.

Use 2,048 new worlds with seed 153101, randomizing the six events with one common permutation across the two histories. Test both polarities and both assignments of the slow and fast readings. Use the same visual perturbations and the same physical queries in each pair. Measure mean probability placed on the correct outcome, averaged over these assignments and the two new combinations. **Report the two histories separately.** For the primary contrast compare adaptive with separately trained fixed weights under each history. Also inspect familiar combinations. A mean near one half can hide opposite errors.

Repeat with the original event order. With the adaptive projection, (a) zero the private scores only at query time and (b) exchange just the scores between lives with opposing evidence. Keep all the individual contact records intact. A change under this exchange is evidence that the scores influence predictions. It would not establish that a particular head represents a particular property.

For a second test, sample 4,096 independent 24-event streams per law with seed 153137. Report log loss and probability assigned to the observed outcome by event. After the first twelve contacts, either keep the same outcomes or invert all signs. The projection and lifetime state persist. This measures recovery when old records and the previous assignment may mislead a body. There is no reversal in training.

For each contrast reduce the repeated tests to one mean per fit, then draw 32,768 paired bootstrap resamples of the eight fit indices with seed 153151 for descriptive 95% intervals. Report all fits. Check that the vectorized training computation agrees with stepwise forecasts before each write, even after the record store fills. Separate any later diagnostic from these planned tests. These results concern associative predictions with a supplied stream of experiences. They cannot establish fear, general reasoning or a survival advantage.
