# Do different forecasts of injury change how a body moves?

[Artificial Life](../README.md) · [Study 46 in the research log](README.md#46--can-we-change-a-decision-by-swapping-what-two-animals-trust) · [Glossary of learning](../GLOSSARY.md#learning)

> An animal can predict injury and still fail to get out of the way. Here we let it move. By exchanging a few numbers between copies we can test whether what it learned to trust actually changes where it goes.

[Design](anticipation-design.md) · [Moving controller](../alife/neural/anticipation.py) · [Training](../alife/experiments/anticipation.py) · [Evaluation](../alife/experiments/evaluate_anticipation.py) · [All results](../results/anticipation/evaluation/summary.json)

A body learned that a fast surface was helpful. Now the same material comes back slowly. Should the body approach? Two individuals can have **the same first contact, three gains and three injuries in the same order, and opposite answers**. The difference is what happened with other materials.

[Watch two histories](https://26medias.github.io/artificial-life/inspect.html?record=anticipation-cues.json) · [Exchange four private scores](https://26medias.github.io/artificial-life/inspect.html?record=anticipation-swap.json)

When material predicted the outcome, the adaptive actor made contact on 99.98% of unfamiliar combinations that its history implied were beneficial, and on .16% of those implying injury. With equal weights on the four comparisons, the corresponding figures were 35.9% and 80.2%. When speed mattered, both actors usually succeeded.

![Contact differences on unseen combinations, private score interventions and net gain over freely moving lives](../results/anticipation/evaluation/anticipation.png)

## From a forecast to a motor request

The [forecast experiment](evidence.md) trained four ways to compare a sensory reading with past contacts. Here the moving actor used them to query up to eight private records at each visible bearing. It could also use working memory, private plastic weights, attention and four internal concentrations. Both sight and touch provided a calibrated speed channel. A [separate experiment](escape-design.md) removes this reading and direct range information.

We trained three actors from the same initial trainable weights in each of eight sets. **Adaptive** used its own history of prediction errors to weight the comparisons. **Fixed** used equal weights and the projection trained under that constraint. **Original** used the earlier hybrid's associative store. Every actor had 14,080 trainable parameters. The first two also had 288 frozen parameters and used 1,824 bytes of private state per individual. The original used 1,168 bytes. Its comparison includes differences in memory and prior training.

The shared motor policies each trained for 1,000 updates with 256 fresh 96-tick lives per update. Half the worlds in expectation made material predictive and the rest used speed. A gain paid one, an injury cost one and each active step cost .004. Auxiliary losses trained sensory reconstruction and the first two drives to report recent outcomes. No target specified a direction, a strategy or the predictive property. The final policy was frozen during testing. Private records, scores, plastic weights and recurrent state could still change.

## A matched test of new combinations

A and B occurred at just one speed each. C and D occurred at both speeds. For one history, the gains and injuries were consistent with material. Exchanging the order of two events involving C and D made the other history consistent with speed. The body had to rest through six contacts and eight empty ticks. Then it was free to move for 14 ticks when A or B returned. We shuffled the six encounters with the same permutation for both branches and tested both assignments of speed and both polarities.

The table shows the probability of touching a surface predicted to help **minus** the probability of touching one predicted to injure, ranging from −1 to +1. A negative score means more contacts with surfaces predicted to injure. Each fit used 1,024 matched worlds. The sign on the returning surface itself was an independent draw shared by both branches and could only be sensed after contact. The test measures action on an expectation. Free lives below measure its actual payoff.

| Controller or intervention | New, material | New, speed | Familiar, material | Familiar, speed |
|---|---:|---:|---:|---:|
| Adaptive | +.9981 | +.9999 | +.9995 | +.9999 |
| Fixed | −.4431 | +.9977 | +.9990 | +.9999 |
| Original | −.2411 | +.9998 | +.8795 | +1.0000 |
| Adaptive, scores cleared | +.7738 | +.3787 | +.9943 | +1.0000 |
| Scores exchanged | −.9561 | −.9973 | +.9474 | +.9999 |
| Recall suppressed | −.1624 | +.3130 | +.0860 | +.3087 |
| Outcome channels exchanged | −.9995 | −.9999 | −.9980 | −.9999 |
| Regulation suppressed | +.9971 | +.9999 | +.9993 | +1.0000 |

With adaptive recall, expected initial motor direction projected toward a new material was +.963 after evidence for benefit and −.616 after evidence for harm. With a speed history it was +.963 and −.638. The response was already visible before the body received a second outcome.

**Changing just the private scores reversed behavior on the new combinations and mostly spared familiar ones.** This intervention retained the individual's own contacts, plastic weights and recurrent state. Exchanging the two output channels of recall reversed both familiar and new responses. Suppressing the four concentrations and their drives on return had little effect. This leaves open a role for regulation during learning or earlier in life.

## Freely chosen encounters

We also ran 2,048 unforced lives per fit and rule. Each lasted 96 ticks. A new surface started toward the organism every 12 ticks among drifting surfaces. In two additional tests, the world reversed every effect after 48 ticks or replaced the aimed releases with independent drift. The ordinary columns show net gain for each predictive rule. The remaining columns weight the rules equally.

| Controller | Material | Speed | Ordinary mean | Reversal | Drift |
|---|---:|---:|---:|---:|---:|
| Adaptive | 1.447 | 2.930 | **2.189** | −.320 | .029 |
| Fixed | .569 | 2.978 | 1.774 | −.172 | .036 |
| Original | .609 | 2.712 | 1.661 | −.150 | −.005 |

| Ordinary worlds | Gains | Injuries | Active ticks | Net |
|---|---:|---:|---:|---:|
| Adaptive | 3.825 | 1.275 | 93.9% | 2.189 |
| Fixed | 3.593 | 1.477 | 89.1% | 1.774 |
| Original | 3.535 | 1.526 | 90.8% | 1.661 |
| Adaptive without recall | 2.575 | 2.165 | 92.8% | .053 |
| Adaptive without regulation | 3.834 | 1.300 | 95.6% | 2.167 |

These interventions lasted the whole life. They can change what the actor encounters. With stable effects the adaptive actor gained .878 more than the fixed actor under the material rule and .047 less under speed. Its advantage disappeared with freely drifting releases. Under reversal it did worse than both alternatives. The [retention experiment](relearning.md) investigates recovery over longer lives.

## Paired estimates

Each interval uses 32,768 paired resamples of training sets with seed 154151, after averaging all correlated trials within a set. These descriptive intervals concern the eight training runs and the shared test worlds. The table includes all three primary comparisons followed by two changes of environment.

| Adaptive minus fixed | Mean | Descriptive 95% interval | Positive sets |
|---|---:|---:|---:|
| New contact score, material | +1.4412 | +1.4006 to +1.4855 | 8/8 |
| New contact score, speed | +.0022 | .0000 to +.0065 | 2/8 with 6 ties |
| Ordinary net gain | +.4152 | +.3682 to +.4618 | 8/8 |
| Net with reversal | −.1483 | −.2273 to −.0621 | 1/8 |
| Net with drift | −.0069 | −.0565 to +.0421 | 4/8 |

A difference between contact scores can reach two because each score is already a difference between probabilities. The predictions concern the particular sensory calibration and two rules used in training. They say little about how an organism would recognize a new kind of danger or whether it experiences fear.

## Reproduce

Use the [framework setup](../README.md#reproduce). The audits load the [24 actors](../results/anticipation/policies/), verify the frozen projections and recompute estimates from first-contact times, initial motor responses and the ledgers of free lives. The last two commands use fresh output directories.

```bash
python -m alife.experiments.anticipation --out results/anticipation/policies --audit
python -m alife.experiments.evaluate_anticipation --root results/anticipation/policies --out results/anticipation/evaluation --audit
python -m examples.record_anticipation
python -m tools.plot_anticipation
python -m alife.experiments.anticipation --out runs/actor-repeat --device cuda --graph
python -m alife.experiments.evaluate_anticipation --root runs/actor-repeat --out runs/actor-eval-repeat --device cuda
```

---

**Related experiment** · [Which animal learns more from the same experience?](sampling.md)
