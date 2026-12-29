# How much pushing was present before selection?

[Artificial Life](../README.md) · [Plan 66 in the research log](README.md#66--can-an-animal-discover-a-use-for-a-loose-object) · [Glossary of worlds and bodies](../GLOSSARY.md#worlds-and-bodies) · [Read the results](abrasion.md)

> A loose disk can scrape food out of the ground. The creature can only turn as it moves forward. If it starts steering into the disk, replaying the same paths without scraping lets us count how much of its diet depended on that push.

This is a follow-up to [selection on a covered surface](abrasion-design.md). Two observations motivate it. The eight final controllers from rough environments performed consistently. Four of the first candidates in the same searches already obtained substantial amounts of food through disk motion. A mean for eight single draws can give a misleading impression of the starting population.

## Compare with one round of ranking

For each of the eight searches, reconstruct all 64 networks at generation one using the original CPU sampler. Recompute their scores on the initial six training worlds. Check the mean, maximum, standard deviation and updated mean search scale against the archived first row. Before testing on any new world, nominate the **single highest scoring initial network** on those six worlds. Break exact ties by the lowest candidate index. Compare this inexpensive selection step with the original rough-trained center after 48 generations.

Run each of the initial 64 networks and the final center on 32 new worlds with a rough disk, using the same starts and motor disturbances across networks. Use seeds 176501–176508 in order of the search seeds. As in the main study, record intake, the intake replayed without the disk's work on the same path, and the physical measurements. The primary contrast is mean intake at the final center minus mean intake with the nominated initial network. Neither controller has access to the testing data during selection.

Also draw 64 fresh networks from each of three distributions per search. Use the original zero-centered distribution, the final distribution of the rough search and the final distribution of its matched smooth search. Couple the three samples by applying each distribution's mean and scale to the same standard normal draws from a fresh stream (`audit-draws`) for the search seed. Test every candidate on the same 32 worlds. This checks the reliability of a new draw from each distribution. Report differences in intake and in food made available by scraping. Show distributions across networks. Include no score threshold for classifying a controller as skilled.

Average worlds within a candidate, then average the relevant candidates within a search. Give all searches equal weight. Compute pointwise descriptive 95% intervals over 32,768 resamples of the eight matched searches using seed 176551. This follow-up can distinguish a shift in how often initial behaviors occur from improvement beyond the first round of selection. It cannot establish that a behavior was absent from the space of possible starting networks.
