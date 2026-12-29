# Why did only some populations evolve a lookalike?

[Artificial Life](../README.md) · [Plan 38 in the research log](README.md#38--why-did-lookalikes-evolve-in-only-some-populations) · [Glossary of evolution](../GLOSSARY.md#evolution) · [Read the results](discovery.md)

> In this population a useful marking can bring a harmful organism into contact with an animal. To distinguish luck at the start from later evolution, we can give the same founders more time or give their offspring more ways to differ.

In the [resemblance experiment](resemblance-design.md), 54 of 160 stable-reference populations had a contact probability above 50% in fresh tests of their generation 128 descendants. Of the 160 populations, 58 had never registered a single contact by an evolving individual during selection. Among the 53 that reached at least 16 contacts in a generation, 48 first reached that level within four generations of their first contact. A fast expansion could reflect the design of the reproductive lottery. A rare first success could reflect either an effective marking or the luck of an unusual trajectory.

This follow-up uses the original experiments to ask about causes within these histories. The observations above informed the thresholds. Reuse the same five fitted networks, 32 populations each, random streams, mutation directions, parents' sampling quantiles, physical exposures and fresh tests. Every population counts. Comparisons here are exploratory and paired. They are not independent replications.

## Fork the history

1. **Ordinary selection.** Reproduce the original stable series from the same founders. Verify the contact record, reference and generation 128 genomes against the archive. Track the ancestry of the first individuals that made contact. How often did those individuals leave any descendants in generation 128? How many original founders contributed to that generation?
2. **Remove the first advantage.** In the earliest generation in which any member of a population makes contact, give everyone in that population equal reproductive weight. The individuals still make contact. From the next generation on, normal selection resumes. A population that never experiences contact is unchanged. Following the same future draws does not force the same later individuals to make contact.
3. **Founders only.** Begin with the identical 32 founder markings. Sample parents normally, but copy both inherited directions exactly with no mutation. This tests whether existing differences alone can support adaptation. Use a fresh life and empty navigator memory every time as before.
4. **More variation.** Double the Gaussian standard deviation per component to .09 while preserving its direction and restoring unit length. A change to mutation affects both finding and retaining effective forms.

Keep the original independent tests of four lives per generation 128 individual against two earlier beneficial surfaces. Measure contact rate and prevalence of populations with more than 50% contacts among these 128 tests. Also report the first generation with any contact, the first with at least half the individuals making contact, mean visible and hidden similarities and descendants of the first cohort to make contact. An inherited vector may change even while a lineage persists.

## Extend the horizon

Continue ordinary selection, exact inheritance and double mutation to generation 512. Generate 384 further sets of physical inputs and family draws using the same procedure. At 512 use a new key of 139033 for the fresh tests. Record both gains and losses of high contact between the two horizons. The original founders and background remain the same. The primary comparison of interest is whether extending selection produces more high-contact populations under ordinary mutation than exact inheritance, relative to their respective counts at 128. A larger mutation can improve discovery yet make effective appearances harder to preserve.

For the contrasts use descriptive 95% intervals from 32,768 paired resamples of five training indices with seed 139051. Publish the individual lineages and indicate the role of drift under this explicit whole-generation replacement rule.
