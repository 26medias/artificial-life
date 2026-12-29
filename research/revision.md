# When should a body forget what it learned?

[Artificial Life](../README.md) · [Study 47 in the research log](README.md#47--when-should-an-animal-let-go-of-a-memory) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory)

> A memory of safe food is useful until the same food starts hurting you. In this first test we supply the order of encounters, so a creature’s earlier decisions cannot change what evidence it gets to see.

[Design and pilots](revision-design.md) · [Private memory](../alife/neural/revision.py) · [Weights](../results/revision/policies/) · [Paired forecasts](../results/revision/evaluation/) · [Try one life](../examples/revision.py)

When helpful contacts became harmful and harmful ones became helpful, the best predictor made a sharp adjustment. On average it kept **5.1% of the weight of older contacts** after the first reversed outcome. In the unchanged twin it kept 77.0%. On the next contact, retention was already back up to 74.9%.

This response emerged from training a regulator to improve predictions. The experimenter supplied the experiences, including how often the world changed. A [separate test](relearning-design.md) asks what happens when the organism can steer away from a contact.

![Average forecast loss, fractions retained and the cost of replaying old retentions](../results/revision/evaluation/revision.png)

## Two kinds of memory

A body in [study 45](evidence.md) had four learned ways to compare the same sensory measurements. It stored eight contacts with their effects. Each comparison also had a private score for predicting outcomes correctly. If a familiar material changes its effect, the record of that material can mislead the body even if distinguishing materials is still useful.

We kept each trained projection and gave the body two controls. One sets how much weight older contacts carry. The other scales all the accumulated log scores. Both can drop to zero. The newest contact always enters at full strength. At each contact we first ask for a forecast from a noisy visual measurement. After the feedback arrives, the body can use its tactile reading, forecasts, uncertainty and errors to update the controls.

All three learned variants use a network that reads the last three contact frames and four internal signals. The gradual variant uses the framework's accumulation, decay and inhibition rules. The tied variant uses the same rules with one common fraction for both controls. The immediate variant replaces the signals with their new neural drives on each contact. The network still has access to its previous signals, so this control retains recurrence.

## How often was forgetting useful?

We tested the eight fitted sets on the same 2,048 fresh sequences for each of six conditions. Feedback depended on which material touched the body or which side of a speed threshold the surface was on. After twelve contacts, we kept the rule, reversed all its effects or switched to the other sensory property. Cells show average negative log probability of the actual outcome over the next twelve contacts. Lower is better. A constant half probability gives .693.

| Retention | Material stays | Reverses | Becomes speed | Speed stays | Reverses | Becomes material | All six |
|---|---:|---:|---:|---:|---:|---:|---:|
| Immediate | .136 | .522 | .413 | .065 | .414 | .516 | **.345** |
| Gradual | .170 | .578 | .416 | .089 | .460 | .537 | .375 |
| Surprise rule | .103 | .584 | .470 | .020 | .512 | .626 | .386 |
| Tied | .173 | .667 | .407 | .097 | .565 | .515 | .404 |
| Fixed pair | .274 | .631 | .397 | .122 | .552 | .557 | .422 |
| Keep everything within capacity | .100 | 1.091 | 1.084 | .020 | 1.050 | 1.216 | .760 |

All eight fits selected the same two simple controls on a separate calibration sample. The best fixed pair kept half of the older record weights and three quarters of the log scores. The best surprise rule cleared both whenever the tactile estimate had given the observed outcome less than .1 probability. Both rules are programmed.

**The best choice depends on the cost of a mistake.** Keeping all evidence gave the lowest average error when consequences were stable. The immediate variant had the lowest six-condition average in all eight fits. Its first forecast under a reversal gave the correct outcome only 8.0% probability, averaged over the two starting rules. One contact later that rose to 57.1%, then 65.6%. Even a good reaction to surprise cannot prevent the initial mistake.

| Comparison with gradual regulation | Other loss minus gradual | Descriptive 95% interval |
|---|---:|---:|
| Immediate | −.0306 | −.0443 to −.0174 |
| Tied | +.0289 | +.0074 to +.0527 |
| Fixed pair | +.0471 | +.0333 to +.0604 |
| Surprise rule | +.0109 | −.0028 to +.0243 |
| Keep everything | +.3851 | +.3716 to +.3981 |

Separate controls helped most after reversal. Tying the rates raised error by .089 for materials and .105 for speed after a reversal. On switching to the other cue, the tied variant had slightly lower average error. The gradual version showed no clear overall advantage over the programmed surprise rule.

## Which adjustment helped?

For the gradual regulator we replayed the retention fractions from a twin that sensed identical surfaces in an unchanged world. In the changed world the body experienced all its own outcomes. The intervention replaced only the indicated fractions. If one control remained free it could still react to the new feedback.

| Fractions supplied by the unchanged twin | Added loss on reversal | Added loss on switching cue | All changes and 95% interval |
|---|---:|---:|---:|
| Older records | .144 | .025 | .085 [.062, .106] |
| Accumulated scores | .009 | .017 | .013 [.009, .017] |
| Both | .153 | .042 | .098 [.073, .121] |

The response of record weights accounted for most of the improvement, especially after a reversal. The score response also helped. This test measures the effect of changing retention. It cannot tell whether a regulator inferred which rule had changed, or show that a decaying internal signal is necessary.

## Variation across fits

Each row pairs the same sensory projection and training stream across memory variants. The primary average gives equal weight to unchanged, reversed and switched conditions. Their frequency in another environment can change the ranking.

| Fit | Immediate | Gradual | Tied | Fixed pair | Surprise rule | Keep all |
|---|---:|---:|---:|---:|---:|---:|
| 155011 | .3458 | .3551 | .4299 | .4221 | .3862 | .7602 |
| 155017 | .3450 | .3951 | .4353 | .4222 | .3863 | .7597 |
| 155029 | .3458 | .3518 | .4331 | .4222 | .3860 | .7598 |
| 155037 | .3459 | .3827 | .4082 | .4225 | .3863 | .7598 |
| 155049 | .3439 | .4085 | .4029 | .4220 | .3858 | .7606 |
| 155061 | .3433 | .3797 | .3920 | .4216 | .3854 | .7608 |
| 155071 | .3427 | .3521 | .3701 | .4231 | .3869 | .7593 |
| 155079 | .3437 | .3757 | .3608 | .4215 | .3854 | .7610 |

The [summary](../results/revision/evaluation/summary.json) contains unrounded values, all contrasts and marginal percentile intervals from 32,768 paired resamples of eight fits. They describe variation over these fits with common test lives. The estimates omit uncertainty about the world design, timing and choice of contact distribution.

## Reproduce

Run from the project root with the [CPU installation](../FRAMEWORK.md#run-a-first-experiment). The first pair of commands shows the same single life with two futures. The audit recomputes the calibrated controls and the complete paired evaluation from the trained weights.

```bash
python -m examples.revision
python -m examples.revision --change stable
python -m alife.experiments.revision --out results/revision/policies --audit
python -m alife.experiments.evaluate_revision --root results/revision/policies --out results/revision/evaluation --audit
python -m unittest tests.test_revision tests.test_evaluate_revision
```

To retrain, use `python -m alife.experiments.revision` and `python -m alife.experiments.evaluate_revision`. These commands use the published adaptive sensory projections and place results in `runs/revision` and `runs/revision-eval`. The [plot](../tools/plot_revision.py) accepts `--root runs/revision-eval` with the plotting dependencies installed.

---

**Related experiment** · [Does forgetting still help when the animal picks its own meals?](relearning.md)
