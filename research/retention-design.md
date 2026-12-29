# Which experiences survive a long interruption?

[Artificial Life](../README.md) · [Plan 07 in the research log](README.md#07--is-a-bigger-memory-always-better) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory) · [Read the results](retention.md)

> Suppose a meal hurts you, then you have to pick it out of a crowd of other meals much later. The animals here can store only a few encounters. What gets updated, what gets crowded out and what would it cost to remember more?

The [first lifetime learning study](adaptation.md) found a strong effect of one good versus bad contact. After 16 unrelated decisions much of that effect was gone. A short queue, the discount on older entries, confusion between similar cues and interference from other memories could all matter.

We will isolate the contribution of each by swapping memory alone in the **five existing hybrid policies**. The encoder, online plastic layer, recurrent weights, endocrine control and motor are frozen. Learned policy weights can be shared, but private state starts empty in every life. Motivation includes [Pritzel et al. on rapid key-value memory](https://proceedings.mlr.press/v70/pritzel17a.html) and [Ritter et al. on reinstating past experience in a recurrent agent](https://proceedings.mlr.press/v80/ritter18a.html). The present design stores sensed consequences directly, without a material ID, a reward estimate or a saved recurrent state.

## Proposed mechanisms

1. Compare the trained five-entry queue with 80 entries at the original log discount of 0.65 per contact. Simply increasing capacity should do little for a memory whose weight decays to almost zero.
2. Remove the discount at both capacities. Compare the original exponential similarity scale of 8 with a narrower kernel of 32. This should help with many unrelated distractors. The risk is retrieving several incompatible memories of the same cue.
3. At scale 32, instead of keeping repeated contacts as distinct events, update a matching entry and move it to the front. Match the nearest occupied key if cosine similarity is at least 0.90. Evict the least recently updated entry when no match is found and the store is full. Test five, 16 and 80 entries. Contrast immediate replacement with a 25% update at 16 entries. Keys use the same update rate followed by normalization.

These are programmed alternatives. Hard assignment of a write is discrete. Whether a stored association changes action depends on the learned neural policy. In the first comparison we leave the weights trained on the original memory untouched. The novel contents and magnitudes may be outside the range of its training experience.

## Tests specified before measuring

Use 2,048 worlds per fit in each condition, the same worlds and random quantiles across memory variants, and all seeds 401, 409, 419, 421 and 431. Treat the five learned policies as the replication unit for policy variation. Keep the original policies and training distribution available. These tests are exploratory extensions using new world seeds.

- **Retention.** Run paired histories in which the same initial contact either benefited or injured the subject. At delays of 0, 4, 16 and 64 other contacts, measure the difference in the probability of choosing the target again. Force actions during exposure so both histories encounter identical future observations and unrelated feedback. Include 64 unique distractors and a repeating set of three or twelve other materials. Use both exact repeats and independent perceptual noise with standard deviation 0.09. Target and other material effects are independent. A distinct target can resemble another cue by chance.
- **Relearning.** First expose each history to its original consequence eight times. Reverse it without warning. Retest after one, two, four and eight new contacts. Keep the sign indexed by the original outcome. A negative contrast indicates a preference in line with the new outcome. Slow updating or repeated obsolete records can hurt here.
- **Free decisions.** Measure actual net benefit with no forced motor commands. Include the original task, stable and reversing contexts with six or 24 materials, higher observation noise and a scrambled appearance control. Show how long a reversal depresses net benefit. Stored memory can be useful on isolated probes yet costly when an agent has to choose whether to revisit uncertain materials.
- **Accounting.** Report bytes of private state, parameter counts and variability over fits. Compare mechanism changes at fixed capacity. Expose invalid writes, cross-individual leakage, stale entries, checkpoint behavior and gradients to tests. Distinguish the elapsed number of contacts from the number of different cues. No trial tests biological memory or indefinite recall.
