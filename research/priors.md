# An injury can make an unfamiliar material more attractive

[Artificial Life](../README.md) · [Study 10 in the research log](README.md#10--what-does-the-organism-expect-from-a-new-material) · [Glossary of learning](../GLOSSARY.md#learning)

> Picture four unfamiliar foods. Learning that one is dangerous tells you something about the other three only if their effects are related. Here we change those relationships in the worlds where the simulated animals learn.

A prior encounter with one material changed how an organism responded to another. The direction depended almost entirely on how outcomes were correlated during training. On an identical test scene, previous injury could encourage exploration, have almost no effect, or discourage it.

[Design and predictions](environment-priors.md) · [Per-fit measurements](../results/priors/summary.json) · [Individual choices](../results/priors/ledgers/) · [Controller code](../alife/neural/navigation.py)

![One-contact and four-contact differences across three training laws, with interventions on separate stored states](../results/priors/assignments.png)

## One encounter, three expectations

Every training world has four materials with new random spectra. At first no material looks inherently good or bad. Consequences remain stable during a life. In **balanced** worlds, exactly two materials help. After contacting a harmful one, an unfamiliar one has probability 2/3 of helping. Under **independent** assignments it remains 1/2. In the **clustered** case, half of all worlds have a positive probability of 0.8 per material, the rest 0.2. After a harmful contact a new material has probability 0.32 of helping.

Train separate policies under each law. An individual is never told the law or the hidden outcome. Each trained policy receives the same new scene following a forced first contact and eight blank ticks. The two branches differ in what the first contact did. The second material is new in both. Return motion and the motor sampling draws match. The table shows probability of contact within 14 ticks.

| Training law | After benefit | After injury | Difference | Range across fits | Difference for familiar material |
|---|---:|---:|---:|---:|---:|
| Balanced | .0242 | .9982 | −.9740 | −.9946 to −.8979 | 1.0000 |
| Independent | .9998 | .9967 | .0031 | .0010 to .0049 | .9935 |
| Clustered | 1.0000 | .0273 | .9727 | .9189 to .9985 | .9998 |

The actions are much more decisive than the conditional probabilities. In the independent condition most subjects approach the new material regardless of the first outcome. A near-zero contrast could otherwise have meant avoiding both. Initial propulsion toward the new material changes by −1.236, −.005 and +1.365 respectively on a scale from −1 to 1. This effect is present before another outcome.

**Replay one comparison.** Open the same unfamiliar approach under [balanced](https://26medias.github.io/artificial-life/inspect.html?record=encounter-novel-503.json), [independent](https://26medias.github.io/artificial-life/inspect.html?record=priors-independent-503.json) and [clustered](https://26medias.github.io/artificial-life/inspect.html?record=priors-clustered-503.json) training. Click **New approach** to inspect the first motor decision. The inspection seed differs from the analysis seed. The new surface's eventual effect is held constant across branches to keep the display comparable. The measurement ends at first contact.

## Evidence beyond the latest effect

Would repeating a familiar material have the same influence as discovering a distinct one? Force four contacts. Hold the times and the order of two beneficial and two harmful events fixed. In one branch the benefit repeats on the same material, leaving two distinct harmful materials. In the other branch the injury repeats. Then test a fourth material. Under the balanced law the unobserved sign is completely determined. A controller that counts distinct material effects can exploit the difference in all six orders.

| Training law | Benefit repeats | Injury repeats | Difference | Range across fits |
|---|---:|---:|---:|---:|
| Balanced | .9675 | .7552 | .2124 | −.0007 to .3550 |
| Independent | .9941 | .9969 | −.0028 | −.0055 to −.0006 |
| Clustered | .6852 | .9331 | −.2479 | −.3710 to −.1092 |

Each world contributes the mean paired difference over the six histories. The tiny negative effect under independent assignments is consistent in direction but small in size. The effects in the other groups have the predicted signs on average. The order breakdown changes the interpretation.

| Contact order | ++−− | +−+− | +−−+ | −++− | −+−+ | −−++ |
|---|---:|---:|---:|---:|---:|---:|
| Balanced | .000 | .000 | .201 | .000 | .396 | .678 |
| Independent | −.003 | −.002 | −.003 | −.002 | −.003 | −.003 |
| Clustered | −.596 | −.550 | −.031 | −.298 | −.009 | −.004 |

A plus means benefit. Under balanced training the difference nearly disappears whenever the **final contact hurts**. Under clustered training it largely disappears when the **final contact helps**. One balanced fit, seed 523, has a strong one-contact response but almost no four-contact discrimination. The signs alone cannot explain differences within an order. Recency, whether a recently beneficial cue was recognized and a tendency to approach under uncertainty can all influence the result. The evidence does not establish reliable counting or calibrated inference.

## What state matters?

With an intervention applied throughout the whole history, the balanced group shows the following changes in paired contact differences.

| Intervention | Familiar | New | Four contacts |
|---|---:|---:|---:|
| Intact | 1.000 | −.974 | .212 |
| Remove previous working state | 1.000 | .004 | −.004 |
| Block association reads | −.971 | −.981 | .014 |
| Disable fast plasticity | 1.000 | −.975 | .209 |
| Block regulation | .999 | −.354 | .080 |

Blocking association reads makes a familiar surface elicit much the same movement as an unfamiliar one. The effect of regulatory state on the novel response is larger than in the [earlier site choice test](adaptation.md). Such interventions can change the history leading up to a decision as well as the decision itself.

### Swap parts of two memories

In a fresh sample of 2,048 paired worlds per fit, let both histories unfold normally. Immediately before the test, take the working state from one individual and the other components from its matched twin. Continue with every pathway active. Repeat for all 16 combinations. The [complete tables and contrasts](../results/priors/transplants/summary.json) include interactions, first propulsion and four delays.

The intact column compares two undisturbed histories. Each other column asks how much contact changes when just that component changes donors from injury to benefit, averaged over the eight combinations of other components. Values are changes in probability after eight blank ticks.

| Training | Test | Intact | Associations | Working state | Plastic weights | Regulator |
|---|---|---:|---:|---:|---:|---:|
| Balanced | Familiar | .9998 | .9996 | −.0004 | .0003 | .0000 |
| Balanced | New | −.9670 | .0057 | −.9708 | .0000 | −.0027 |
| Independent | Familiar | .9937 | .9889 | .0013 | .0040 | .0001 |
| Independent | New | .0068 | .0054 | .0002 | .0011 | .0001 |
| Clustered | Familiar | .9995 | .9110 | .0887 | .0351 | .0012 |
| Clustered | New | .9700 | .0093 | .9593 | .0007 | .0016 |

**The same experience leaves two functionally different traces.** Swapping the contents of the associative store largely transfers the response to a familiar surface. Swapping the recurrent state largely transfers the response to an unfamiliar one, in either direction. Under clustered training, changing the working state also affects the familiar response.

These are interventions on particular values of state. Some combinations may be unreachable in a natural history. Interactions mean that these four effects need not add up to the intact difference. For each individual the code verifies that the four main effects *plus* the four three-way contrasts reconstruct the intact difference.

Timing matters. For an unfamiliar surface under balanced training, swapping regulator state after one tick changes contact by −.079. After eight ticks the effect is only −.003, even though blocking regulation throughout the experiment substantially changes the response. Regulation could affect how the working state is established or maintain operating conditions for the network.

| Delay in blank ticks | 1 | 8 | 32 | 96 |
|---|---:|---:|---:|---:|
| Intact difference on new material, balanced | −.937 | −.967 | −.985 | −.988 |
| Independent | .007 | .007 | .007 | .006 |
| Clustered | .978 | .970 | .896 | .196 |

At 96 ticks four clustered fits have small differences between .012 and .063. Seed 509 still shows .857. The duration of that effect is much less reliable across fits than the one after eight ticks. An interval free of stimulation is a limited retention test.

## What happens in a different world?

Return to the free 96-tick habitat. Each cell reports mean gains minus injuries and movement costs on 2,048 new lives per fit. Compare policies **within a column**. The distribution of available rewards changes between columns.

| Trained in | Balanced test | Independent test | Clustered test |
|---|---:|---:|---:|
| Balanced | 1.956 | 1.308 | .572 |
| Independent | 1.902 | 2.002 | 1.928 |
| Clustered | .681 | 1.472 | 2.019 |

The independent group transferred well to both alternatives. The balanced and clustered groups lost most when transferred to the opposite correlation. All groups had a similar ability to use an experienced cue. Their differences concerned what to do about the unknown.

## Reproduction and limits

The first [movement fit](approach.md) motivated the assignment study. A smaller ablation check motivated the factorial follow-up. These were exploratory decisions. See the [design](environment-priors.md) for which observations preceded which comparisons. The five matched fits per law share held-out scenarios. Neither the six orders nor interventions on the same world multiply the number of independent fits. The data describe these training conditions and body. They do not establish a general capacity for statistical inference or a specific emotional state.

Use the published [balanced weights](../results/navigation/policies/) and [additional weights](../results/priors/policies/) to repeat the evaluations. The first evaluation uses seed 701821, the transplants use 718103. CPU also works without the device flags. To fit the additional models from scratch, run the two training lines and omit the path overrides on the evaluation lines after [training the balanced group](approach.md#reproduce).

```bash
python -m alife.experiments.navigation --device cuda --graph --methods hybrid --prior independent --out runs/priors/independent
python -m alife.experiments.navigation --device cuda --graph --methods hybrid --prior clustered --out runs/priors/clustered
python -m alife.experiments.priors --device cuda --controls --base results/navigation/policies --root results/priors/policies
python -m alife.experiments.transplants --device cuda --base results/navigation/policies --root results/priors/policies
```

Recompute published effects from the compressed histories. The plot uses Matplotlib.

```bash
python -m tools.audit_priors
python -m alife.experiments.transplants --audit --out results/priors/transplants
python -m tools.plot_priors
```

[Follow-up on regulatory timing](regulation.md) separates blocking endocrine activity from replaying a signal produced by another experience. The effect depended strongly on the individual training run.

---

**Related experiment** · [Can an internal signal warn of an injury?](appraisal.md)
