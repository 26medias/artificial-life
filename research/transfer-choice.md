# Can a rule for choosing how to feed transfer to a different body?

[Artificial Life](../README.md) · [Study 68 in the research log](README.md#68--can-a-rule-learned-by-a-stationary-feeder-guide-a-moving-animal) · [Glossary of learning](../GLOSSARY.md#learning)

> A rooted animal picks a feeding valve. A moving animal picks a steering skill. Both can remember which option they just used and how much they ate. That common experience lets us try the same decision rule in two very different bodies.

A stationary organism opens a valve every tick. A moving one chooses a steering network every 32 ticks. We trained a rule for choosing a valve, froze the weights and tried it in the moving body. The two bodies share a way to report which option they used and how much they ate. They have different senses, motors, worlds and numbers of options.

**The network with accumulating signals lost 21.18 food units to the mobile body's private learner.** A simpler network using three recent decisions beat the best fixed motor by 3.85 units. The first network could often use new evidence once it got some. In a separate test, 785 of 1,536 bodies went twelve decisions without trying a newly useful motor.

[Transfer design](transfer-choice-design.md) · [Imposed trial design](trial-choice-design.md) · [Run the same rule in both bodies](../FRAMEWORK.md#move-the-selector-into-another-body) · [Replay a delayed choice](https://26medias.github.io/artificial-life/inspect.html?record=choice-report.json)

![Intake from two learned rules and simpler controls, with the effect of changing the feedback scale](../results/transfer-choice/transfer-choice.png)

## What moved between bodies?

Each [selector](../alife/neural/choices.py) scores every option with the same small neural network. At each decision the network gets a bit indicating whether this option was used last time and the whole body's preceding intake. It reads three frames. The **pool** network drives four concentrations per option with feedback, accumulation, inhibition and decay. The **direct** version scores the current secretion with the concentration feedback removed. The scores become probabilities through a softmax. The selector receives no description of the options, alternative outcomes or signal that the world has changed.

Offline reinforcement learning used 320 batches of 256 stationary lives, 48 steps each. The body sensed every concentration at eight inlets. Three fixed filters each opened the inlet richest in a different band. Only one band contributed intake above background. It changed with probability .04 per tick. A new body had to work out which filter helped from its own selections and outcomes. Both networks started every test life with blank private state.

The [stationary test](../alife/habitats/inlets.py) gave each rule the same 1,024 fresh flows for 80 steps per setting and training pair. Mean intake per tick follows. The observer's ceiling is what a body could collect by always choosing a port richest in the usable band. Different filters can select the same port.

| Flow | Pools | Direct | Private actor | Moving mean | Random | Constant report¹ | Ceiling |
|---|---:|---:|---:|---:|---:|---:|---:|
| Three bands, training distribution | 1.571 | 1.579 | 1.403 | 1.561 | 1.182 | 1.183 | 1.779 |
| Two bands | 1.621 | 1.638 | 1.503 | 1.619 | 1.330 | 1.332 | 1.778 |
| Five bands | 1.487 | 1.475 | 1.288 | 1.469 | 1.062 | 1.062 | 1.778 |
| Three bands, stable | 1.709 | 1.682 | 1.605 | 1.718 | 1.181 | 1.180 | 1.778 |
| Three bands, .18 change probability | 1.358 | 1.386 | 1.250 | 1.336 | 1.183 | 1.182 | 1.778 |

¹ The pool selector still knew what it did. It received a reading of one after every choice. The moving mean control updated only the selected option, halfway toward its last outcome. The [private actor and critic](bouts.md) learned separate preferences during each life.

With three bands the pool selector gave the matching filter 74.8% probability against 33.3% for random. With five bands it gave the matching filter 65.1% against 20%. Both learned networks handled changes in the number of options. Tracking a simple mean for each choice was competitive.

## Change the senses, motors and timing

The moving body has a panorama and local ground sensors. It can use either of [two trained steering networks](abrasion.md). One was selected where pushing a disk exposes food. The other was selected with a smooth disk. The active motor responds to the scene every tick. The selector receives mean intake over the last 32 ticks divided by .03. No part of the moving body entered selector training.

Each fit ran 256 starts in each order. After 20 bouts the physical effect of pushing the disk changed. The body continued for 60 more bouts. We preserved the disk, ground depletion, motion, private state and random schedule. The table gives lifetime intake and the percentage of the last ten bouts using the rough-trained motor.

| Selector | Scraping stops | Scraping starts | Mean intake | Late use after stop | Late use after start |
|---|---:|---:|---:|---:|---:|
| Pools | 102.25 | 121.35 | 111.80 | 7.9% | 51.3% |
| Direct | 98.61 | 187.17 | 142.89 | 32.5% | 100.0% |
| Private actor | 89.97 | 176.00 | 132.98 | 29.1% | 95.6% |
| Moving mean | 100.52 | 178.84 | 139.68 | 16.4% | 100.0% |
| Random | 74.52 | 117.72 | 96.12 | 49.6% | 49.6% |
| Pools, constant report | 75.82 | 123.72 | 99.77 | 50.2% | 50.2% |
| Pools, half reading | 96.66 | 185.18 | 140.92 | 37.8% | 99.9% |
| Pools, double reading | 85.91 | 98.58 | 92.25 | .8% | 28.4% |
| Always rough | 91.30 | 186.78 | 139.04 | 100% | 100% |
| Always smooth | 64.85 | 64.57 | 64.71 | 0% | 0% |

The primary contrast was pools minus private actor. When scraping stopped, the pool network gained **12.28** [10.85, 13.43]. When scraping started, it lost **54.65** [13.57, 91.61]. Equal weighting gave **−21.18** [−39.05, −1.05]. Relative to the direct network it lost 31.09 units [10.97, 48.86].

The rough-trained motor won the fixed comparison for every pair in both orders. Averaged across orders, the direct network beat it by 3.36 to 4.43 units per follow-up pair and beat the moving mean by 2.34 to 3.98. This is a small but consistent transfer advantage in this setting. Dividing reported intake by two also let all seven pool selectors approach the direct network's intake. Doubling it hurt the average. Both scale tests were specified in advance. The original unit remains the primary result.

![Use of a rough-trained motor over time in two change orders and the response to one imposed trial with different reports](../results/transfer-choice/trial.png)

Before scraping started, the pool network used the rough-trained motor on 9.6% of the previous ten bouts. It used it on 26.4% of the first ten after the change. For the direct network these numbers were 33.2% and 89.1%. When scraping stopped, both went from nearly exclusive use to less than half in the first ten bouts. Continued use spends time on a weaker motor when scraping is ineffective. It also creates chances to find out when scraping starts working again.

## Can the body use evidence it fails to gather?

After seeing the first two transfer results, we specified a [separate experiment](trial-choice-design.md). We used new CPU worlds, kept the first two pairs separate and tested the six remaining pairs with the original feedback units. After 20 smooth bouts, let scraping start and follow the next 12 bouts.

- Left alone, **785 of 1,536** bodies never used the rough-trained motor during those 12 opportunities. The fraction was 51.1% [17.9%, 82.8%]. Two pairs account for 496 of those 785 bodies.
- Erase only the concentrations before the first new choice, leaving recent frames and the pending meal intact. **10 of 1,536** went without a trial. Erase only the recent frames instead and **974 of 1,536** went without one. Both interventions can produce unusual combinations of private signals. Neither supplies a direction to steer.
- Impose the rough-trained motor for the first bout. Make two copies that experience the same trial and collect the same food. At the next choice one reads the actual intake, averaging 2.252 units. The other reads the intake of a third copy that performed that trial on a disk that stayed smooth, averaging .607 units. The body keeps its actual food.

The accurate reading raised the probability of using the rough-trained motor again from **5.21% to 69.58%**. The paired change was +64.37 percentage points [49.63, 79.90]. It was positive for every follow-up life. The accurate branch earned 18.54 additional food units [13.46, 21.66] over the remaining eleven bouts. Comparing the accurate trial with no intervention gave 15.38 more units [9.43, 20.84] over all twelve, including the trial. That comparison includes changes to the body's trajectory.

[Inspect the first development world](https://26medias.github.io/artificial-life/inspect.html?record=choice-report.json). At tick 672 both copies still pick the same motor despite different reports of the same meal. At tick 704 the latest readings match, yet the choices differ. The [recording guide](../FRAMEWORK.md#inspect-a-delayed-consequence) lists the shared draws. The altered reading can affect both recent frames and concentrations.

## Where the averages came from

Each row pairs a selector fit with one independent pair of steering networks in order, starting at 176101. The first five numbers are mobile food over both orders. The final columns give the fraction without a trial and the immediate probability change after the imposed trial in the separate test.

| Fit | Pools | Private | Difference | Direct | Half reading | No trial, out of 256 | Report effect, points |
|---|---:|---:|---:|---:|---:|---:|---:|
| 178101 | 86.37 | 132.37 | −46.00 | 142.70 | 141.07 | 247 | +32.63 |
| 178102 | 84.76 | 132.51 | −47.75 | 142.44 | 141.25 | 254 | +28.59 |
| 178103 | 136.97 | 132.16 | +4.82 | 142.25 | 139.59 | 63 | +85.04 |
| 178104 | 87.14 | 133.18 | −46.04 | 142.15 | 140.87 | 250 | +49.18 |
| 178105 | 142.26 | 133.55 | +8.71 | 143.26 | 140.99 | 2 | +66.16 |
| 178106 | 86.85 | 132.98 | −46.13 | 143.20 | 141.27 | 246 | +52.45 |
| 178107 | 141.63 | 133.07 | +8.56 | 142.88 | 141.42 | 7 | +93.01 |
| 178108 | 102.99 | 133.45 | −30.46 | 144.03 | 141.03 | 217 | +40.40 |

For transfer, 178101 uses the development steering networks. For the trial experiment, 178101 and 178102 informed the design. Intervals are descriptive pointwise 95% percentiles from 32,768 resamples of the remaining seven or six whole pairings. Fits share body designs and tests. We cannot attribute differences between rows solely to the selector because the steering networks and worlds also varied.

The transferable part is a rule for learning from an option and its outcome. The motors, the scalar report and the timescale are supplied. The organism never sees the alternative outcome in ordinary operation. A favorable response to an imposed trial leaves open how an organism could discover when to run such a trial itself.

## Reproduce

[Training](../alife/experiments/transfer_choice.py) · [Fitted selectors](../results/transfer-choice/policies/) · [Transfer estimates](../results/transfer-choice/evaluation/summary.json) · [Trial estimates](../results/transfer-choice/trial/summary.json)

Audit the stored fits, actions, curves and estimates using the [CPU environment](../README.md#reproduce).

```bash
python -m alife.experiments.transfer_choice --out results/transfer-choice/policies --audit
python -m alife.experiments.evaluate_transfer_choice --out results/transfer-choice/evaluation --root results/transfer-choice/policies --audit
python -m alife.experiments.trial_choice --out results/transfer-choice/trial --root results/transfer-choice/policies --audit
python -m tools.plot_transfer_choice
python -m examples.record_choice
python -m unittest tests.test_choices tests.test_repertoire tests.test_transfer_choice tests.test_trial_choice
```

Replace `--audit` with `--reproduce` to rerun both CPU training and the imposed trials. Use `--device cuda --capture 4 --reproduce` for the transfer evaluation. The CPU training rerun matched every saved curve and fitted network. Repeating the imposed trials matched all archived results. A second CUDA evaluation of both body types matched every stored transfer measurement and summary. CPU and CUDA have different random sequences. A new set can be written separately under `runs/transfer-choice/` with these commands.

```bash
python -m alife.experiments.transfer_choice
python -m alife.experiments.evaluate_transfer_choice --device cuda --capture 4
python -m alife.experiments.trial_choice
```

---

**Related experiment** · [Could a stationary feeder teach a moving animal to explore?](mobile-trials.md)
