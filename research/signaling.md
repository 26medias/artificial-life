# A useful scent can mislead a stranger

[Artificial Life](../README.md) · [Study 14 in the research log](README.md#14--can-two-animals-learn-to-communicate-by-smell) · [Glossary of senses](../GLOSSARY.md#senses)

> One simulated animal has sampled a material and another has to choose what to eat. Chemicals can spread between them. The interesting test is whether the second animal can read the trace left by a stranger.

Two bodies can take up one of two materials. Only one has experienced the effect of a material before the choice. With a shared training objective and the bodies one cell apart, **the inexperienced neighbor chose correctly 99.97% of the time** at an emission cost of .008. Substituting an independently trained neighbor reduced this probability to **46.0%**. The pair could use physical traces to act on a new experience. What a trace meant varied even among networks trained for the same world.

![Performance by training condition, a matrix of partner substitutions, and transfer across separation distances](../results/signaling/transfer.png)

## What is learned?

The [experiment](signaling-design.md) gives both individuals the same receptors, a private recurrent state and two regulated internal concentrations. A body can take from one of two sites. It can release a unit of one of two tracers or stay silent. There is no specific action for warning, listening or reporting an outcome. Each local chemical measurement sums arriving material from **both** sources. The network cannot inspect another individual's identity, state, actions or reward. No tracer changes the nutritional value of a resource.

The first contact is compulsory and occurs at a randomly chosen body. Which signature helps, which one touches the body first and which side each signature ends up on are randomized. The opportunity for communication is designed. An actor-critic algorithm adjusted the shared weights offline. The controller then had seven ticks in each fresh world. Within that life its own state, actions and environment could change. Its neural weights stayed fixed.

## Which controllers succeeded?

Use the final checkpoint from each of eight independent training seeds in 16 conditions. Each point is an average over 4,096 test worlds and their twins with the opposite material effects. The table gives the neighbor's mean probability of choosing correctly. Counts in parentheses show how many of eight controllers met the [strong convention criterion](signaling-design.md#replication-plan-after-a-pilot). We include failures in every mean.

| Separation | Price | Shared return | Personal return | Trained with transmission blocked, tested with it open |
|---|---:|---:|---:|---:|
| 1 | .008 | .9997 (8) | .5684 (0) | .5003 (0) |
| 1 | 0 | .9998 (8) | .5757 (0) | .4994 (0) |
| 2 | .008 | .9999 (8) | .5051 (0) | — |
| 2 | 0 | .9998 (8) | .5243 (0) | — |
| 3 | .008 | .9373 (7) | .5033 (0) | .5000 (0) |
| 3 | 0 | .7499 (4) | .5000 (0) | .5000 (0) |

The mean at three cells without a price hides two very different outcomes. Four policies scored at least .999 and four stayed near .5. Three more seeds succeeded in the paid condition. Eight seeds and this fixed training budget give limited evidence about whether price helps acquisition in general. At one cell with personal return and a price, the best fit reached .742. Each gradient used a private return, but the two actors still shared weights. Shared returns change the credit assignment, critic target and reward scale.

### What reaches the neighbor?

With one cell, a price and shared return, the exposed body emitted .985 units per life and the neighbor .234 units. When release was free, the corresponding figures were 4.151 and 3.407. At the trained price the exposed body and neighbor gained .992 and .998 net units on average after subtracting emission costs and excluding compulsory contact. The independent [selection experiment](signal-maintenance.md) includes that first contact in each individual's reproductive account.

| Intervention at test, one cell and paid shared training | Exposed body correct | Neighbor correct |
|---|---:|---:|
| Ordinary chemistry | .99998 | .99975 |
| Block transmission, keep own traces | 1.00000 | .50000 |
| Disable only the exposed body's actuator | .99979 | .50000 |
| Disable only the neighbor's actuator | 1.00000 | .99980 |
| Supply external releases from the opposite branch | .97471 | .00025 |

Blocking transmission or silencing the exposed individual gave a neighbor score of .5 to within one millionth across **all 128 fits**. The opposite-branch score of the neighbor necessarily complements its ordinary score in this paired test. It is a [consistency check](signaling-design.md#a-dependence-between-diagnostics). The exposed body still has direct experience, so the same identity does not apply to its score.

Resetting the recurrent input state at every step in both bodies reduced the neighbor's mean to .509. Zeroing both regulated pools throughout life left .999. These whole-pair interventions affect production as well as reception. A different [experiment](appraisal-design.md) tests what internal concentrations can predict.

### Reading the partner matrix

Rows are exposed individuals. Columns are the neighbors interpreting their traces. The diagonal repeats each controller with a copy. Among the 56 other ordered combinations at one cell with paid shared training, **22 scored below .10** and **17 above .90**. The two directions share controllers and all pairs reuse the same test worlds. The .460 mean is a descriptive transfer score. It gives little sense of how consistently a particular pair can fail.

A physical probe helps explain the variation. With no external emissions, fit 809 selected the positive signature with probability above .9999. Delivering one unit of either tracer at tick one reduced that probability below .0001. Fit 811 started below .001 and changed to above .999 with tracer one, but stayed below .001 with tracer two. In fit 821 the exposed body emitted at tick four in almost every world where the positive signature helped and almost never under the opposite outcome. A single early pulse of either type gave this receiver a probability below .015 of selecting the positive signature. A pulse at one time cannot describe the full convention. The [data](../results/signaling/evaluation/summary.json) include every release frequency by sign and tick.

### Physical limits

Moving the paid one-cell controllers two cells apart gave .768. At three cells they gave .501. Networks trained at three cells scored .924 when moved to one, including the unsuccessful fit. At six cells none could beat chance by tick six. Feedback first arrives at tick one and the physical field advances at most one cell per tick. The same constraint held when the intake time moved to tick three at distance three. Allowing more time can also hurt. Moving the decision from tick six to twelve reduced the paid one-cell score from .9997 to .872.

This experiment establishes a functional signaling pathway under shared training. Individual selection, unsynchronized encounters, plasticity with an unfamiliar partner and durable transmission across generations pose separate questions. See [maintenance](signal-maintenance.md), [evolution from random synapses](origin.md) and [storage in the physical environment](field-memory.md).

## Reproduce

The [protocol](signaling-design.md) specifies the pilot, sampling, physics, objective and binary encoding of the per-world records. The stored results use CUDA for training and evaluation. Verify the saved [action ledgers](../results/signaling/evaluation/) and plot the figure on CPU.

```sh
python -m tools.audit_signaling
python -m tools.plot_signaling
```

Evaluate the [published networks](../results/signaling/policies/) in a new directory or repeat training from the initial seeds. Omit the CUDA and graph flags to use CPU. Optimization can diverge across hardware.

```sh
python -m alife.experiments.evaluate_signaling --root results/signaling/policies --out runs/signaling-replay --device cuda
python -m tools.audit_signaling runs/signaling-replay
python -m alife.experiments.signaling --device cuda --graph --resume
python -m alife.experiments.evaluate_signaling --device cuda
python -m tools.audit_signaling runs/signaling-eval
```

The audit recomputes the primary measurements, verifies the complementary outcomes, checks the physics limits and compares the diagonal of the partner swap with the original pair. Re-execution is necessary to regenerate the additional transfer, substitution and pulse probes.

---

**Related experiment** · [Can a useful scent evolve without a lesson in signaling?](origin.md)
