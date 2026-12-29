# Can selection change what an individual finds reinforcing?

[Artificial Life](../README.md) · [Study 87 in the research log](README.md#87--can-evolution-change-what-counts-as-a-reward) · [Glossary of learning](../GLOSSARY.md#learning)

> A parent that has just provided for a child has less energy and health than a moment ago. If the parent learns from those losses, a successful birth might discourage the very action that made it possible. Could evolution change the lesson?

**Yes, even when every inherited weight starts at zero.** A parent that feeds its newborn loses resources. In 16 of 16 comparisons an inherited weight that could offset that loss rose relative to a copy that could mutate but had no effect. The offset came close to covering the cost in stationary bodies. It more than covered it in moving bodies on the same ground. The consequences for the population were less consistent.

[Design](valuation-design.md) · [Sensing and learning](../alife/neural/motor_history.py) · [Experiment](../alife/experiments/valuation.py) · [Fitted controllers](../results/valuation/policies/) · [Population histories and estimates](../results/valuation/populations/)

![Weights across six censuses, the effect of allowing an inherited offset and the amount remaining after accounting for the cost in both stores.](../results/valuation/valuation.png)

## What a newborn inherits

A [trained controller](hunger.md) uses local spectra, private memories and bodily signals to choose how to feed. Each body can also learn to repeat or avoid recent motor commands. This private update uses the difference between a measured change and its running average. We let three inherited weights determine what change the individual measures.

```text
change = a × change in energy + b × change in integrity + c × total transferred out
```

The first two readings are changes in levels. The last is an amount measured once. A fourth weight serves as an unexpressed marker. Founders start with all four at zero. A child receives the parental weights plus independent mutations and begins with empty memories, no learned motor preferences and fresh regulation. The neural feeding policy stays fixed across generations.

The individual senses the amount it pays. Each successful birth takes five units of energy and five of integrity. No other event in this world produces such a transfer. The reading therefore identifies a successful birth even though the body cannot sense a birth count or the child's fate. We supplied this channel, the learning rule and the [conditions for reproduction](brood.md#where-the-learning-came-from).

## The main comparison

Start twelve founders on each of 64 patches per fit, with 24 places available. Keep each body in place. At each decision missing stock has a 30% chance of returning. Use the immediate neural regulator. Compare populations with all three weights active, with just reserve weights active, and with the private motor update silenced. All four weights still mutate in each condition.

Measure the mean among living bodies in each world at decision 2,048. For extinct worlds keep the last living mean. Give every starting world equal weight within its fit.

| Expressed terms | Energy a | Integrity b | Transfer c | Marker | Decisions with learned weights |
|---|---:|---:|---:|---:|---:|
| All three | .698 | −.192 | .216 | −.026 | 81.97% |
| Reserves only | .687 | −.252 | −.026 | .013 | 81.80% |
| None | .007 | .001 | −.022 | −.004 | 0% |

The planned difference in **c was +.241** with a 95% interval of **[.207, .273]**. It rose from .004 at 64 decisions to .050 at 256 and .148 at 1,024. Giving empty worlds a value of zero at the end yielded +.242 [.199, .281]. The marker difference was −.038 [−.090, .012].

| Fit | Difference | Fit | Difference | Fit | Difference | Fit | Difference |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 187117 | .076 | 187121 | .164 | 187125 | .277 | 187129 | .206 |
| 187118 | .168 | 187122 | .217 | 187126 | .245 | 187130 | .211 |
| 187119 | .242 | 187123 | .341 | 187127 | .316 | 187131 | .306 |
| 187120 | .310 | 187124 | .277 | 187128 | .298 | 187132 | .207 |

Where did the increase come from? Sum the contributions of births, deaths and changes during transmission as in the [earlier population experiment](brood.md#follow-a-gene-through-births-and-deaths). With all three terms active, successful parents contributed +.291 to the mean of c, deaths contributed −.051 and transmission −.024. With only reserves active the same contributions were +.008, −.035 and +.002. Traits pass together. This accounting alone cannot isolate what one weight does to a particular descendant.

## Does the learner count reproduction as a gain?

For every ten units paid the transfer alone contributes `10 × (c − (a + b) / 2)`. At the mean weights of the main population that is **−.37** on the scale of the measured change. It would take c = .253 to exactly cover the loss. With the transfer channel silent, the corresponding effect at that population's own reserve weights was −2.17. Other events in the same decision, the running baseline and past commands also affect the update. A negative integrity weight on its own cannot tell us whether a body seeks injury.

These additional comparisons use the same 16 fitted pairs. The latent regulator adds retention and interactions between concentrations. We changed either the body's ability to move or the replenishment probability. The three weight columns and the amount above full compensation use the fully expressed populations. The increase in c compares full expression with reserves only.

| Regulator | Body and supply | a | b | c | Increase in c | Above full compensation per unit, 95% interval |
|---|---|---:|---:|---:|---:|---:|
| Immediate | Fixed 30% | .698 | −.192 | .216 | .241 | −.037 [−.078, .005] |
| Immediate | Moving 30% | .159 | −.027 | .155 | .146 | +.089 [.038, .139] |
| Immediate | Fixed 50% | .109 | .217 | .102 | .097 | −.061 [−.140, .010] |
| Latent | Fixed 30% | .651 | −.127 | .185 | .177 | −.077 [−.109, −.045] |
| Latent | Moving 30% | .272 | −.090 | .189 | .212 | +.098 [.042, .153] |
| Latent | Fixed 50% | .512 | .135 | .075 | .065 | −.248 [−.295, −.208] |

## Did the populations do better?

In the main comparison, enabling the transfer term accompanied **8.17 more births** per starting world [−11.08, 25.62] and **8.36 more deaths**. The difference in time occupied was +6.42 steps [−28.21, 41.87]. At the end, 74.51% of worlds were occupied versus 75.68%, a difference of −1.17 percentage points [−3.03, .88]. The uncertainty leaves both signs plausible.

Each cell below gives births per starting world followed by the fraction still occupied. Extinctions remain in both measures.

| Regulator | Body and supply | All three | Reserves only | No motor update |
|---|---|---:|---:|---:|
| Immediate | Fixed 30% | 699 / 74.5% | 691 / 75.7% | 394 / 57.3% |
| Immediate | Moving 30% | 679 / 74.0% | 674 / 72.8% | 693 / 78.8% |
| Immediate | Fixed 50% | 1,037 / 100% | 1,041 / 100% | 933 / 100% |
| Latent | Fixed 30% | 654 / 68.8% | 671 / 71.1% | 404 / 52.1% |
| Latent | Moving 30% | 1,005 / 100% | 1,007 / 99.7% | 998 / 99.7% |
| Latent | Fixed 50% | 959 / 100% | 960 / 100% | 954 / 100% |

On the same stationary ground, enabling any motor learning had a much larger association with persistence than allowing the transfer weight alone. On the moving body with immediate regulation, populations with no motor learning persisted most often. The [direct competition experiment](lineage-test.md) takes the surviving genomes to fresh worlds and changes just one part in a rival family.

## Reproduce

The protocol specified the comparison before fitting these sixteen pairs. Each pair uses fresh training and a matched set of population draws for all 18 settings. Each estimate averages within a fit first. The pointwise intervals resample whole pairs 32,768 times. The other settings, alternative summaries and demographic comparisons are exploratory.

Use the [repository environment](../README.md#reproduce). Include the controller files and population records linked above. The first audit checks the saved fits. The second checks the recorded population balances, gene bounds, changes in trait means and summaries. Repeating the simulations also checks every successful transfer and newborn reset.

```bash
python -m unittest tests.test_valuation tests.test_brood tests.test_hunger
python -m alife.experiments.hunger --out results/valuation/policies \
  --modes immediate latent --seeds {187117..187132} --audit
python -m alife.experiments.valuation --out results/valuation/populations --audit
python -m tools.plot_valuation
```

For exact regeneration on the original CUDA setup replace `--audit` in the first command that uses it with `--device cuda --graph --reproduce`. In the second use `--device cuda --capture 4 --reproduce`.

---

**Related experiment** · [Can a family benefit from the way its ancestors valued a meal?](lineage-test.md)
