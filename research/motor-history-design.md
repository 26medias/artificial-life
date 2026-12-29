# Can a body learn whether to repeat its own actions?

[Artificial Life](../README.md) · [Plan 83 in the research log](README.md#83--can-an-animal-learn-to-break-a-feeding-habit) · [Glossary of learning](../GLOSSARY.md#learning) · [Read the results](motor-history.md)

> Imagine four feeding tips reaching four patches of ground. One has just paid off, but it needs time to refill. Here the animal can learn whether repeating the last action tends to help it, separately from remembering which materials hurt.

The [depletion test](depletion-design.md) revealed a conflict between remembering which material is harmless and revisiting the same depleted spot. Give the organism a short memory of its own outgoing commands. Can it learn from its changing reserves how much to rely on those actions again? Would this help after a change of motor or of spatial dimension?

The first three [trained policies](hunger-design.md) and their initial transfer results influenced the question. We also examined action probabilities from these three policies on seed 192001. They sometimes give an alternative action almost no probability. If a private learner cannot change an established preference in time, that is part of the result. Keep these three fits separate. Use the five later policies, seeds 187104 through 187108, for estimates. There is no further training of the shared parameters.

## A small private learner

For every action, supply three binary features. Feature `j` says whether this action was taken `j` decisions ago, for lags one, two and three. All are zero for history before birth. Include waiting like any other command. The features use motor identity alone. The body has no address for a cell and no reading of how much food is available. Movement can take a given command to a different place.

Add a weighted sum of these three features to each of the trained immediate controller's action scores before sampling. The three weights start at zero and belong to the individual. They can become positive or negative. Store the features of the action taken minus the probability-weighted average over actions. This is the derivative of log choice probability with respect to the three weights.

At the next decision, measure the change in energy plus the change in integrity, in the original units. Subtract a running baseline, initially zero. Add .8 times this difference times the stored derivative to the weights, bounding the vector norm by eight. Move the baseline one tenth of the way toward the measured change. Apply no update to a newborn or after death. This is an immediate policy gradient on a designed internal measure. It does not optimize a direct signal for survival, returning to a site, or trying a different action. A full store hides further gains and waiting can restore integrity.

Compare four conditions using the same draws.

- **Learn** from the preceding command as described.
- **Frozen** keeps weights at zero throughout life. Its behavior must reproduce the original trained policy.
- **Reverse** changes the sign of both the measurement and its running baseline.
- **Late** credits the same change in reserves to the action one decision earlier than the correct action. Leave the sensory history, baseline and underlying controller intact.

Check the derivative against automatic differentiation, ensure the initial decisions coincide, check that the actual choice is the one stored in associative memory, and replay actions against the physical field. Use no privileged feedback about action quality or the cause of death.

## Physical transfer

Start with the [spatial contact experiment](roaming-design.md). Test a solitary body with four tips in a square of side eight. Use a stationary body and a moving body with 25% replenishment, a stationary body with 50% replenishment, and a stationary body with 25% replenishment and [transport](depletion-design.md). Also give the same controller seven tips on a sphere in a periodic cube of side eight with 512 unit cells. Keep the reach of 1.2, six-band measurements, independent receptor noise, distribution of materials, damage, costs and reserves. Use the adapter's fixed starting basis in the volume. Test both anchored and moving bodies at 25% replenishment. This last comparison changes several features of the body and world together.

Follow each life for 192 decisions. Use four batches of 256 worlds each, seeds 192101–192104. Keep identical starts and draws across interventions within each body and habitat. Count time alive after actions from the first to the last step, including bodies killed at the first contact. Report the first 48 steps as well to distinguish short benefits from extended survival. Track intake, damage, cause of death, directly repeated commands, positive meals from consecutive visits to the same physical cell and the private weights. The organism cannot see these observer measurements.

**Primary contrast.** Subtract frozen time alive from learned time alive over 192 steps on the anchored four-tip body with 25% renewal and no transport. Compare with the late and reversed updates. Show results by fit and body. Average worlds within each fit and give equal weight to the five later fits. Compute pointwise descriptive 95% intervals by resampling these whole fits 32,768 times with seed 192201. The small number of independent training runs limits precision. This is a test of one form of reinforcement in a lifetime. It cannot establish selection for the capacity to learn.
