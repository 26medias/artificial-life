# Taking energy from a neighbor can pay even when most bodies move away

[Artificial Life](../README.md) · [Study 30 in the research log](README.md#30--can-individuals-learn-when-to-take-energy-from-one-another) · [Glossary of learning](../GLOSSARY.md#learning)

> A pump is a part of this simulated body that can move energy between touching animals. An animal can try it even when nobody is there. The timing of those attempts helps us distinguish a useful habit from a lucky collision.

Six bodies start with identical sensory and motor equipment. Every movement and pump weight is zero. They explore the same patch of replenishing stock. Any body can try to take or give energy when their paths touch. Each learns from its own changes in reserve. There are no assigned hunters, targets or teams.

After 1,024 decisions the average probability of trying to take energy was **51.8%** in contact and **16.2%** when the other body was out of sight. A body with this experience earned more with its pump than with that pump closed, on average. Everyone together would have kept more energy by closing all their pumps.

[Design fixed before the trial](exchange-design.md) · [Local choices](../alife/experiments/exchange_learning.py) · [Experiments and audits](../alife/experiments/evaluate_exchange.py) · [Weights and measurements](../results/exchange/)

![Probability of withdrawing energy, approach direction and reserve differences under three learning conditions](../results/exchange/contact.png)

## What each individual could learn

Each of the six bodies has eight optical rays, a central sampler, eight peripheral probes and its own reserve. Most of the world is outside its senses. The rays record the nearest surface, proximity, relative motion and overlap. Every body has the same appearance and leaves the same chemical trace. Concentrations at the probes reflect both local stock and past movement through the patch. The learner receives no location, identity, grouping or reward for a particular behavior.

A [private actor and critic](../alife/neural/reinforcement.py) choose a movement and a pump command at each tick. Nine movement options cover eight directions and rest. The pump can take, give or remain idle. The two distributions use separate private weights. Both learn from the same prediction error. Intake of local stock is passive. Trying to pump costs .006 even on a miss. On a hit the body moves .055 units across one or more contacts, of which 90% reaches the recipients. A simultaneous withdrawal in the opposite direction is possible.

The movement policy reads differences around the ring in seven channels. These are stock, odor, presence, proximity, radial and lateral velocity, and overlap. It has one weight per relative angular offset and channel, plus a rest weight. This symmetry is designed. The pump and value function use a constant, central and mean peripheral stock and odor, mean presence, maximum proximity, mean radial velocity and any overlap. A dedicated overlap measurement makes it possible to discover a very local contingency. Credit for selecting a partner or predicting a future trajectory would require other tests.

We ran 256 independent worlds per condition. Starts and decision draws are paired. Each condition includes 1,536 lives. The ample starting reserve prevents death or transfer limits from changing who is still available to measure. No organism reproduces. Nothing learned during one life is shared with another.

## Learning changed both decisions

Over the first and last 128 ticks, mean stock intake rose from .01880 to .02670 per body per tick. The frequency of offers fell from 20.9% to 2.35%. Withdrawal attempts also fell, from 39.0% to 27.0%. The fraction of steps with any physical contact barely changed, from 10.3% to 9.84%. To separate changes in the policy from changes in the patch, we put every saved actor in exactly the same measured scenes.

Each of the following pairs has two stationary bodies on a uniform stock field without a trace. We average eight bearings. At distance .20 the membranes overlap. At .33 one move can make contact. At .70 the neighbor is visible. At 1.40 it is outside the optical range.

| Experience | Take at .20 | Take at .33 | Take at .70 | Take at 1.40 | Motion toward body at .33 |
|---|---:|---:|---:|---:|---:|
| Ordinary | 51.85% | 28.95% | 22.75% | 16.20% | −.0717 |
| Sealed pump | 0.89% | 1.05% | 1.34% | 1.84% | −.0324 |
| No image or overlap | 29.60% | 29.60% | 29.60% | 29.60% | .0000 |
| No overlap reading | 37.46% | 35.33% | 28.77% | 20.78% | −.0484 |
| No odor | 56.74% | 30.87% | 23.76% | 16.24% | −.1068 |
| No learning | 33.33% | 33.33% | 33.33% | 33.33% | .0000 |

The difference between contact and out of sight was **36.60 percentage points larger** with an active pump during learning than with a sealed pump. The paired 95% interval was 35.02 to 38.18. Removing the overlap reading reduced this difference within the ordinary learners by 18.96 points [17.19, 20.73]. Even with a sealed pump, movement was biased away from a nearby body. Competition for stock and its local depletion remain possible influences.

### An average can conceal very different lives

![Each individual's movement and withdrawal probability in the same two physical scenes](../results/exchange/individuals.png)

We examined this joint distribution **after** seeing the average response. At contact, the lower and upper quartiles of withdrawal probability were 3.24% and 88.70%. At .33 the correlation between withdrawal probability and approach was +.475 across the 1,536 individuals. Of the 369 individuals with withdrawal probability above one half at that distance, 250 had a mean command toward the other body and 119 away. The overall mean motion was away.

These are descriptive summaries of related observations within worlds. They leave open whether these differences persist in a different population, whether motor and pump weights work especially well together, and whether distinct strategies are stable. A probability above one half here is a descriptive cutoff. A [follow-up](individuality.md) tests all pairings of the learned skills and moves learners to unfamiliar groups.

## Does timing matter?

We moved all six frozen actors together to a fresh field for 256 decisions. Every test pump functioned, including those sealed during learning. Each sensory restriction stayed in place. We chose the focal slot before testing. In every world we replayed its pump commands 64 ticks later, wrapping the last quarter to the start. The command counts and effort stayed identical. We then closed its pump alone, or closed all pumps. All agents followed exactly the same paths, sampled the same stock and had the same contact opportunities across these interventions. Ample reserves and frozen choices made this possible.

All columns below use **net energy per tick multiplied by 1,000**. The first two are personal effects. The last is the mean per body in the group with all pumps active minus all closed.

| Experience | Own timing minus shifted | Own pump minus closed | Group minus all closed |
|---|---:|---:|---:|
| Ordinary | +1.180 | +.819 | −2.018 |
| Sealed pump | +.011 | −.217 | −.213 |
| No image or overlap | +.046 | −.260 | −2.233 |
| No overlap reading | +.776 | +.542 | −2.241 |
| No odor | +1.476 | +1.180 | −2.162 |
| No learning | +.077 | −4.159 | −4.438 |

The ordinary focal body did better than its own shifted commands in 203 of 256 worlds. The mean advantage had a paired interval of [1.014, 1.354]. It did better than closing its own pump in 143 of 256 worlds, with mean advantage [.579, 1.091]. The mean group cost was 2.018 [1.919, 2.117]. All intervals here and above are descriptive 95% percentile intervals from 32,768 paired resamples of **worlds**. The [full report](../results/exchange/summary.json) includes all individual world differences.

The group loss follows directly from the budget. Withdrawal moves energy between bodies, activation costs energy and transfer loses a fraction. Per body the group spent .00171 on activation and lost .00031 in transfer. The personal benefit depends on what an individual learned to do with that mechanism. On these measures disabling the odor channel did at least as well as keeping it. Blocking a measurement during learning and testing changes many subsequent encounters, so this experiment cannot identify what the odor signified.

## Reproduce and audit

```bash
python -m unittest tests.test_factored tests.test_exchange_learning
python -m alife.experiments.evaluate_exchange --out runs/exchange
python -m alife.experiments.evaluate_exchange --out results/exchange --audit
MPLBACKEND=Agg python -m tools.plot_exchange
```

The published experiment used the CPU. The archived files contain the final actor and critic coefficients, per-individual scene responses, per-world learning windows and matched transfer results. The audit recomputes staged responses from the stored actors, checks the physical energy budget and outcome identities, and rebuilds the estimates. Rerunning the simulation additionally checks exact pump replay, positions, fields and contact opportunities at every step. The net measure uses the physical flows. Float32 reserve updates differed from summed flows by less than .00003 per tick when averaged over a life or test.

### A GPU replay failure

A follow-up CUDA test on a small world found a difference of 3.73 × 10⁻⁹ in the final tracer field after exact replay. Several bodies could deposit into the same cell concurrently. The [ordered field update](../FRAMEWORK.md#replay-simultaneous-field-updates) fixes the addition order in this experiment. We kept the exact comparison. The CUDA test and a direct test with colliding sources now pass. Repeating all six CPU conditions with ordered deposits reproduced every archived measurement and weight. This checks repeatability within a backend. It does not establish that the two devices produce the same trajectory.

---

**Related experiment** · [Can a single early exchange change a later habit?](first-exchange.md)
