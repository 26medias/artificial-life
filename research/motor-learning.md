# A body can learn its movements and get stuck using them

[Artificial Life](../README.md) · [Study 26 in the research log](README.md#26--can-an-individual-learn-how-to-use-its-own-body) · [Glossary of learning](../GLOSSARY.md#learning)

> Imagine figuring out which muscle moves you toward food just before the muscle starts pulling the other way. Each animal has to learn its controls from the consequences of its own actions.

[Protocol and accounting correction](motor-learning-design.md) · [Controller](../alife/experiments/motor_learning.py) · [Individual lives and weights](../results/motor/) · [Estimates and all block differences](../results/motor/summary.json)

Each organism starts with a motor mounted at an unknown angle. It can measure local concentrations and feel its reserve change. It has to find out which commands keep it fed. **All 1,024 learners with full retention ended the first 320 ticks gaining energy.** When the motor was turned halfway around without warning, just 12 were gaining energy by the end of the next 320 ticks. Giving learned weights 1% decay per step raised that count to 1,017.

![Net energy trajectories in stable and reversed bodies, followed by survival of fresh bodies with transplanted policies](../results/motor/learning.png)

[Watch the same life branch at tick 320](https://26medias.github.io/artificial-life/inspect.html?record=motor-reversal.json). Use **Full field** for the habitat or **Receptors** for the nine readings from the body. At **Motor turns** the readings still agree. At **First feedback** they differ. The [second recording](https://26medias.github.io/artificial-life/inspect.html?record=motor-retention.json) instead reverses both motors and varies the forgetting rate from birth. Both use a separate inspection seed. In this example even the full-retention learner starts gaining energy again near the end, an uncommon outcome in the study.

## What did each individual learn?

A [ring of sensors](../alife/neural/ring.py) measures the local stock around the body. A movement takes the body to a new cell where it tries to absorb part of the remaining stock. Movement costs energy and depleting one cell can make a return there less useful. Each body can rest or issue one of eight motor commands. It starts with zero action weights, zero value estimates and no information about the mounting. The first action is uniform. There is no shared training phase.

The [learning rule](../alife/neural/reinforcement.py) is programmed. The actor changes the probabilities of actions. The critic predicts future returns. Both update from changes in bodily reserve, adjusted by the change in the discounted prediction. Traces assign credit to recent decisions. The designer supplied a useful symmetry. Each heading applies the same set of weights to a rotation of the receptor array. A movement toward a high reading and a movement away are equally possible at birth. Finding the sign and offset is an individual problem.

At tick 320 each life branches. The organism and its entire environment are identical at the split. In one branch the mounting stays fixed. In the other it turns 180 degrees. The controller receives no flag. The high initial reserve in this assay lets a failing learner continue. In these tables, a positive life took in more energy than it spent over the indicated 80 ticks.

| Movement weights | Kept per update | Before split | Same motor | Reversed | Positive after reversal |
|---|---:|---:|---:|---:|---:|
| Shared across rotations | 100% | +.02523 | +.02678 | −.02476 | 12 / 1,024 |
| Shared | 99.6% | +.02236 | +.02300 | +.01439 | 872 |
| Shared | 99% | +.01857 | +.01880 | +.01854 | 1,017 |
| Shared | 98% | +.01409 | +.01408 | +.01384 | 1,007 |
| Shared | 96% | +.00748 | +.00744 | +.00708 | 901 |
| Separate per heading | 100% | +.01343 | +.02018 | −.02312 | 3 |
| Separate per heading | 99% | +.00042 | +.00125 | −.00030 | 507 |
| No learning | — | −.01058 | −.01060 | −.01072 | 52 |

Entries are net energy per tick over the final 80 ticks before the split or at the end of each branch. At 99% retention the four successive 80-tick means after reversal were −.01506, +.00715, +.01672 and +.01854. Full retention stayed negative throughout. The same decay rule did much less for the 65-parameter actor with separate weights for each heading. The nine-parameter shared actor can use evidence about one orientation to change decisions at every other orientation.

Compared with full retention, 1% decay **cost .00798** energy per tick in the stable branch (95% interval .00760 to .00835) and **gained .04330** after the change (.04282 to .04379). The difference between these effects was .05128 (.05073 to .05186). Intervals are descriptive paired bootstrap percentiles over sixteen blocks of 64 matched independent worlds. All methods, pilot exclusions and seeds are in the [design](motor-learning-design.md).

## Which memory blocked recovery?

We cleared part of each full-retention controller just as the motor changed. This intervention requires knowing when to act. The ordinary organism has no such information.

| What was cleared | Final net per tick | Positive lives | Response toward one high receptor |
|---|---:|---:|---:|
| Nothing | −.02476 | 12 | −.786 |
| Actor and its trace | +.02504 | 1,024 | +.879 |
| Critic, its prediction and trace | −.02533 | 0 | −.842 |
| Both and pending transition | +.02504 | 1,023 | +.879 |

The last column is a separate probe. Show one elevated receptor, freeze updates and project the expected physical movement onto its bearing. Average over eight bearings. A score of +1 means certain motion toward the high reading. This measurement uses the real mounting angle, which is hidden from the controller. With the original mounting and no reset, full retention reached +.941. After reversal its old action preference directed it away from the high reading. The interventions implicate the stored policy. They leave open how much the critic and action sampling contribute to learning that policy in the first place.

## Can the learned actor keep a new body alive?

Copy only the actor weights from the split into a new body. Start in a new field with just 1.65 energy, with no further updates, and allow up to 192 ticks. Compare the same mounting, empty weights and the reversed mounting. Repeat at reduced speed.

**The first survival comparison failed.** Every full-retention actor lasted 192 ticks at both speeds, including all reversed transfers. Even .00184 mean reserve at the end of a reversed transfer at speed .13 was enough to stay alive. The old field could collect only what the body held before feeding. An arbitrarily small intake could keep an exhausted body alive while it paid much less than the maintenance bill. The planned survival difference was exactly zero. Total energy balanced, so conservation alone missed the defect.

The [corrected field](../alife/habitats/basin.py) collects any outstanding cost from incoming energy before testing survival. The large initial reserves in the learning trials prevented this boundary condition. We kept the original results and [repeated the transfer](../results/motor/settled/) with the same frozen actors and world draws.

| Speed | Matched mounting | Empty weights | Reversed mounting | Matched minus reversed, 95% interval |
|---|---:|---:|---:|---:|
| .130 | 192.00 | 153.60 | 67.27 | +124.73 [124.20, 125.24] |
| .075 | 191.92 | 100.59 | 64.05 | +127.87 [127.62, 128.13] |

At speed .13, all matched transfers, 407 empty actors and zero reversed transfers remained alive at the end. The corrected comparison shows that what was learned was useful across new resource fields and a change in speed, and dangerous with the wrong mounting. It followed inspection of the failed test and uses the same data. A fresh replication would strengthen that result.

## Reproduce

Use the [project environment](../README.md#reproduce). The CPU run includes the old accounting only as an experiment-specific comparison. It stores private weights, mounting, energy histories by window and both sets of transfers. Auditing the published archive does not require retraining.

```bash
python -m alife.experiments.evaluate_motor --resume
python -m alife.experiments.evaluate_motor --out results/motor --audit
python -m tools.plot_motor --root runs/motor
```

These organisms have one metabolic need and a very specific motor symmetry. Their policy changes over a lifetime. Neither its initial state nor the forgetting rate evolved in this test. The [population experiment](learning-ecology.md) lets the retention rate pass from parent to offspring while every private actor starts empty.

---

**Related experiment** · [Can an internal signal regulate when a body should forget?](consolidation.md)
