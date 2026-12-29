# Does a body need a history of hunger to risk an injury?

[Artificial Life](../README.md) · [Plan 79 in the research log](README.md#79--can-equally-successful-brains-disagree-about-taking-risks) · [Glossary of experiments](../GLOSSARY.md#experiments) · [Read the results](need.md)

> To test whether a creature will risk an injury, we can set its energy near zero for one decision. We can also let it experience the whole decline. The two tests give the brain different evidence about how urgent the situation is.

In the [first test of hunger](hunger-design.md), we changed the internal readings for one decision. The first four fitted controllers were available when we wrote this follow-up. Removing passive retention gave the longest survival in this first set, 30.55 of 48 steps. That controller lived 16.45 fewer steps with its readings held constant. Yet a sudden change from frail to hungry increased its probability of taking a familiar injurious meal by only .72 percentage points.

A body that survives one injury then waits twice must have at least three integrity units left. Giving it a reading of two, as in the sudden intervention, isolates a signal but breaks the normal relation between feedback and recovery. Does the body respond differently if its own metabolism generates the readings throughout the encounter? How often does such a choice matter in a freely acting life?

## Histories a living body can reach

Use the four [trained treatments](hunger-design.md) without further updates. Keep the first training seed 187101 separate. Use the remaining seven as the follow-up sample. Single-site probes are a test outside the two-site training environment. Use 1,024 new marks with the original noise law and common draws, seed 188101. Present a single surface four times. Enforce a sample, two waits and one free choice. As before, the forced actions control what the body has experienced. They say nothing about whether it would seek that experience.

Give the body one of four combinations of starting reserves. For the first harmful contact use energy 3 or 9 and integrity 6 or 10. Taking five units of food and five damage together, paying two energy and recovering one integrity on each of the three steps gives the following states before the free choice.

| Condition | Energy | Integrity | Immediate consequence with a harmful meal |
|---|---:|---:|---|
| Hungry | 2 | 8 | Must eat to survive |
| Frail | 8 | 4 | Must wait to survive |
| Both | 2 | 4 | Neither choice permits survival |
| Neither | 8 | 8 | Either choice permits survival |

With a harmless first meal, use starting integrity 1 or 5 to reach the same final levels. Keep energy unchanged across those two first outcomes. Present either the familiar material or a new random one at the last decision. Match optical samples and contact history within each reserve comparison. Verify one record and zero residual contact feedback at the free choice.

For each comparison with the neither condition, take the three prior readings from either history and the final reading from either history. A switch of the final reading alone repeats the logic of the first test at the new levels. A switch of the history alone leaves the present measurement unchanged. With both switches, all four internal measurements belong to a single physically consistent history. The body that was trained without reserve readings always receives .5 for both channels. Verify exact invariance of its action probabilities across these interventions.

**Primary comparison.** In the controller trained without passive concentration retention, subtract the probability of eating when frail from the probability when hungry, for the familiar injurious meal. Compare this contrast under intact histories with the contrast under a change of only the final readings. A positive difference would mean access to the preceding readings increases the distinction. Removing passive retention still leaves the recent frames and the previous concentrations available to the regulatory network. Include the other three controllers, the effect of changing only the history, the two other reserve states, harmless contacts and novel marks. Record probabilities and concentrations.

## How much survival was physically possible?

Use the ordinary two-site, 48-step environment. Start each controller with empty private state in eight new batches of 512 lives, seed 188201, indices 0 through 7. All controllers see the same currents, starting reserves and draws. They act freely throughout. The only internal sensor intervention in these lives is the absence of readings from birth in the treatment trained that way.

An observer can compute a ceiling on survival by knowing the entire fixed sequence of meal effects. Intake does not change this current. At each time and pair of positive integer reserves, calculate the greatest number of surviving steps left over waiting and taking either meal. A lethal choice has value zero. Otherwise it gives one plus the best value at the new reserves on the next step. After the last step all values are zero. The observer never supplies this calculation, a surface identifier or a future outcome to the organism.

Compare the best possible value at each visited state to the value of the chosen action followed by perfect foresight. Sum these differences by action and availability of a harmless meal. The sum must equal the ceiling at the starting state minus the measured time alive for every individual. Also measure losses on **immediately preventable deaths**, where a different action could have kept the body alive for at least one more step. This is an upper bound on recoverable time. Some losses arise from hidden outcomes that the organism had no way to predict.

Count decisions where every available surface would wound the body, and the body must either eat or wait to survive that step. Separate occasions when it previously sampled every current surface. Trace true continuity through replacements and random permutations for this observer measurement. A previous sample does not guarantee successful recognition. Record how often the body chooses the viable action, how often it had a chance to do so and how much of the total gap arose there. Include decisions where no action can avert death. Analyze the freely encountered situations separately from the forced single-site histories. The controllers can reach very different sets of states.

## Units and checks

Use independent execution seeds 188001 and 188002. Store raw per-batch measurements, source fingerprints and the number of opportunities, including zero counts. Aggregate over lives within each fit before comparing controllers. For conditional choice rates, pool eligible decisions within each fit. If any fit lacks the relevant decisions, show counts and individual rates where defined and omit the interval for that conditional comparison. For complete comparisons use pointwise descriptive 95% intervals from 32,768 matched resamples of the seven follow-up fits, seed 188301. Verify the hindsight calculation by enumerating all actions in small cases.

This test studies learned use of a designed physiology. It cannot establish a subjective experience, show that perfect foresight is attainable, or separate the effect of one action from the experiences a policy caused itself to have earlier.
