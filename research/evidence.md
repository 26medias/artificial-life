# Six contacts changed which sensory cue predicted injury

[Artificial Life](../README.md) · [Study 45 in the research log](README.md#45--is-it-the-color-or-the-speed-that-predicts-injury) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory)

> Something that looked bright and moved fast caused an injury. Which detail should the animal pay attention to next time? Here each animal can keep track of how well different clues predicted the outcomes of its own encounters.

[Design and pilot](evidence-design.md) · [Fitted projections](../results/evidence/policies/) · [All forecasts by fit and condition](../results/evidence/evaluation/) · [One pair of lives](../examples/evidence.py)

A fast surface helped two individuals on their first contact. Six contacts later they saw that same surface moving slowly. In a [worked example](../examples/evidence.py), one gave it a **96%** chance of helping again. The other gave it **1.3%**. Their projections, current visual readings, earlier gains and injuries were identical. Two encounters in the middle of their lives had occurred in a different order.

![Probabilities for two conflicting cues, after exchanging records of predictive success and during a reversal](../results/evidence/evaluation/forecasts.png)

## Where the difference came from

The [earlier moving body](motion.md#does-it-discover-which-rule-applies) often kept using speed after appearance became the better explanation. Here we isolated what it takes to predict a contact outcome. The experiment supplies each encounter. There is no movement, reward for avoidance or opportunity to select a partner.

Each individual can compare its visual readings to the last eight contacts in four ways. Each comparison, called a head, uses a learned embedding to decide how similar a new measurement is to each memory. Before recording a contact, every head gets to predict the outcome using the current tactile measurements and existing records. Each adds the log probability it assigned to the outcome to its own score. Heads that predicted well now have more influence when the organism sees another surface.

The algorithm for accumulating and combining these scores is programmed. The projection from a sensory measurement to the embeddings was trained on random 12-contact sequences with outcome feedback. Each life has its own scores and events. Nothing tells the network whether speed or appearance determines the consequences in a given life.

## New combinations distinguish the explanations

Here are two example histories. The sign in the left column indicates the effect of contact. Half the tests reversed every sign. We also exchanged which speed was fast and which was slow, and shuffled the events with a common permutation across each pair.

| Effect | Appearance predicts the outcome | Speed predicts the outcome |
|---|---|---|
| Gain | A fast | A fast |
| Injury | B slow | B slow |
| Gain | C fast | C fast |
| Gain | C slow | D fast |
| Injury | D fast | C slow |
| Injury | D slow | D slow |

On **A slow** and **B fast**, following the wrong cue reverses both predictions. The table below gives the mean probability assigned to the correct outcome. A constant half is an uninformed forecast. These are probabilities, so .955 need not mean 95.5% of guesses were correct.

| Forecast method | New, appearance | New, speed | Familiar, appearance | Familiar, speed |
|---|---:|---:|---:|---:|
| Adaptive scores | .955 | .987 | .956 | .987 |
| Equal weights during training and testing | .444 | .706 | .870 | .969 |
| One comparison of the same total width | .464 | .613 | .950 | .963 |
| Adaptive, clear scores before query | .647 | .515 | .809 | .972 |
| Adaptive, exchange scores before query | .338 | .045 | .663 | .957 |

The first three learners began with the same projection weights. Each has 288 trainable parameters. The single head has all 32 embedding coordinates. The others divide them into four groups of eight. Giving every head a fixed share throughout training led to a different projection than clearing the scores of an already trained adaptive learner.

**All eight fits improved under both laws** relative to separately trained equal weights. Mean improvement was .5117 for appearance and .2809 for speed. Paired 95% bootstrap intervals over fits were [.5088, .5149] and [.2775, .2849]. Keeping the original order gave .955 and .987 for the adaptive method. The intervals describe variation across these fits on the same test set.

| Training seed | Adaptive appearance | Fixed appearance | Adaptive speed | Fixed speed |
|---|---:|---:|---:|---:|
| 153011 | .9553 | .4460 | .9866 | .7063 |
| 153017 | .9554 | .4509 | .9866 | .6940 |
| 153029 | .9556 | .4359 | .9866 | .7121 |
| 153037 | .9553 | .4412 | .9866 | .7009 |
| 153049 | .9556 | .4450 | .9866 | .7078 |
| 153061 | .9554 | .4466 | .9866 | .7057 |
| 153071 | .9554 | .4399 | .9866 | .7106 |
| 153079 | .9552 | .4437 | .9866 | .7086 |

The exchange changed just four numbers. Each body kept its own contact readings and outcomes. The drop in correct probability shows that the scores matter causally. The asymmetry has a physical explanation. In the appearance history some slow encounters helped and others hurt. In the speed history, the only remembered encounter with A was beneficial. A learner relying on appearance alone has a very strong reason to be wrong on A slow in that second history.

## High confidence after an unexpected switch

In fresh sequences, materials and speeds occurred at random. There was one consequence rule per sequence. On the thirteenth contact we either kept every sign the same or reversed all of them without warning. Nothing like this reversal occurred in training.

| Active cue and method | Probability at 12 | First after reversal | Sixth after reversal | Last at 24 | Mean log loss after reversal |
|---|---:|---:|---:|---:|---:|
| Appearance, adaptive | .923 | .076 | .589 | .914 | 1.095 |
| Appearance, fixed | .723 | .277 | .559 | .717 | .798 |
| Speed, adaptive | .980 | .018 | .620 | .979 | 1.051 |
| Speed, fixed | .823 | .179 | .585 | .814 | .832 |

Under the stable appearance law adaptive log loss over events 2–24 was .185 against .417 with fixed weights. Under speed it was .082 against .265. Lower is better. **The advantage reversed over the twelve events following a switch.** A confident error incurs a substantial penalty. Both groups recovered as new contacts replaced old ones. The reversal changed which outcomes to expect while keeping the same sensory property predictive. Discovering that the relevant property itself has changed is a separate question.

## Limits and reproduction

The measurements include a common calibration for continuous speed at sight and touch. The laws are simple, balanced and familiar from training. The forced histories contain unusually strong clues. This experiment establishes a change in prediction. Whether a body can turn that into useful avoidance depends on the motor, availability of experience and consequences of mistakes. It gives no direct evidence of a subjective emotion.

Each paired test uses 2,048 new worlds and each random stream test uses 4,096. [The evaluation](../alife/experiments/evaluate_evidence.py) rebuilds the queries using the same contact schedules as the earlier physical assay. The archive contains measurements for each fit, order, sign, speed assignment and event. Individual inputs can be regenerated from the seeds. [Tests](../tests/test_evidence.py) compare stepwise computation to vectorized training, change current and future outcomes to test for leakage, and check that the two branches match in physical events and outcome sequence.

```bash
python -m examples.evidence
python -m alife.experiments.evaluate_evidence --root results/evidence/policies --out results/evidence/evaluation --audit
python -m unittest tests.test_evidence
python -m alife.experiments.evidence
python -m alife.experiments.evaluate_evidence
python -m tools.plot_evidence --root runs/evidence-eval
```

The first three commands use the published CPU fits. The last three train from scratch in `runs`, evaluate and plot. Plotting requires Matplotlib. The exact audit uses the recorded software environment and two CPU threads.

---

**Related experiment** · [Can we change a decision by swapping what two animals trust?](anticipation.md)
