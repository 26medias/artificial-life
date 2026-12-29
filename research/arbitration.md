# Can a body learn when to use an acquired sensory link?

[Artificial Life](../README.md) · [Study 64 in the research log](README.md#64--can-an-animal-learn-when-to-trust-its-nose) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory)

> One part of a brain uses odors to recall what happened in daylight. Another proposes a move without making that link. A third part decides how much each proposal counts. Does it learn when an otherwise useful skill is unreliable?

A connection learned between sight and smell [helped an isolated body avoid injury](twilight.md) and [cost a lineage time alive](daylight.md) in a crowd. We gave each body two proposals for action and let a small network learn how much weight to put on the proposal that used the connection.

**A learned mixture beat the best single fixed mixture for all seven follow-up motors across the two training habitats.** Four internal concentrations carried a measurable memory of a crowd. A simpler gate with no such concentrations performed about as well. Both made costly mistakes when encounters changed.

[Training and testing](arbitration-design.md) · [Memory experiment](arbitration-memory-design.md) · [Competition](inherited-arbitration-design.md) · [Inspect a choice](https://26medias.github.io/artificial-life/inspect.html?record=arbitration-injury.json)

![Gate weights in four habitats and net returns compared with fixed mixtures and ignoring the acquired link](../results/arbitration/arbitration.png)

## One body, two proposals

Each body sees a panorama in daylight and samples local chemical mixtures day and night. Its chemical channels are wired in a new order at birth. One copy of a trained motor learns 54 private connections from paired sensory scenes. The second keeps those connections at zero. Both can remember odors encountered in darkness. Both propose probabilities for rest and eight directions on the **same actual trajectory**. They agree throughout the first day.

A [gate](../alife/neural/arbitration.py) assigns weight `w` to the first distribution and `1 − w` to the second. A single draw from the mixture controls the body. A gate can ignore the link for a while without erasing it. Weight measures influence only when the two proposals disagree.

- The gate reads three frames of [15 local measurements](../alife/experiments/arbitration.py). These summarize contact, motion, fatigue, the chemical field, recall and the two proposals. There is no clock, habitat label or ground truth about a surface's effects.
- The **pool gate** uses feedback from four concentrations, a neural secretion rule and fixed accumulation, decay and inhibition. The **direct gate** reads current secretion, with concentration feedback disabled. Both receive recent frames and signals from recurrent motors.
- Offline reinforcement learning trained both gates across 400 batches of short lives with the starting motor frozen. The reward counted the individual's gains minus injuries and .016 per movement. Each habitat contributed half the loss. Neither the sensory wiring nor the map acquired by one body passes to another.

## Does one gate work in both habitats?

Every test starts in worlds held out from training. In 4,096 isolated worlds per motor, approaching materials are aimed near the body. In 256 crowded worlds per motor, bodies compete for contact with drifting materials. We measure the 48 decisions after 48 daylight decisions. Sum net gain and time alive within each habitat and motor, divide, then give each habitat equal weight. Scores below are per 1,000 living decisions. Negative values indicate a net cost.

| Rule | Aimed | Crowd | Equal average |
|---|---:|---:|---:|
| Ignore the link | −.013 | −2.849 | −1.431 |
| Weight .25 | 1.053 | −4.161 | −1.554 |
| Weight .50 | 1.581 | −5.295 | −1.857 |
| Weight .75 | 2.193 | −5.989 | −1.898 |
| Always use the link | 2.689 | −6.728 | −2.019 |
| Separate mean for each habitat | 1.886 | −3.569 | −.842 |
| Direct gate | 2.362 | −3.143 | −.390 |
| Pool gate | 2.531 | −3.185 | −.327 |

We gave the fixed controls hindsight. For each motor, choose the best of the five constants on the same two test habitats. Six follow-up motors favored zero and one favored .25. The pool gate gained **1.098** over this control [.867, 1.317] and the direct gate gained **1.035** [.666, 1.333]. Their difference was .063 [−.283, .427], positive in four of seven pairs. The direct gate for motor 167079 almost ignored the link in both habitats.

The pool gate put mean weight .597 on the acquired link when materials approached and .142 in a crowd. The separate-mean control used .599 and .139 on average, estimated per motor on independent lives. The experimenter gave it the identity of the habitat. Allowing the gate to vary within habitats added .515 [.325, .669] over this control. Each pure policy still won in one habitat on average. The benefit came from using one policy across two different settings.

## What failed to transfer?

When the aimed launches became free drift, the pool gate **increased** its mean weight to .868. It moved 149 times per 1,000 decisions against 58 when ignoring the link. Gains were rare. Net return fell from −.912 with the link ignored to −2.173 with the gate.

When the effects of all materials reversed at dusk, the gate gave nearly its ordinary weight to the link, .606. Net return fell from +1.258 with the link ignored to −9.006 with the gate. All seven motors lost to ignoring the link under both changes. The direct gate scored −2.036 in drift and −7.755 after reversal. These failures limit what we can infer about monitoring the reliability of a learned association.

## How long does a previous setting matter?

![A donor's concentrations affect upcoming action probabilities even with identical future sensory input. The right panel shows time lived in separate competitions.](../results/arbitration/memory.png)

At dusk, take an isolated recipient and two donors of the same age, one isolated and one from a crowd. Exchange the gate's concentrations, its three recent summaries or both. Replay the same future inputs to the gate, holding both motor histories fixed. We did this for 2,048 recipients per fitted gate. The measurement below is the change from a crowded to an isolated donor, averaged over the other part of the state when it stays fixed.

| State changed | Weight change over first 12 steps | Mean absolute change | Change in action distribution¹ |
|---|---:|---:|---:|
| Concentrations only | +.0799 | .1080 | .0584 |
| Recent frames only | +.0286 | .0442 | .0245 |
| Both together | +.1085 | .1448 | .0787 |
| Both in direct gate | +.0223 | .0396 | .0204 |

¹ Total variation distance. For each decision this equals the absolute weight change times the distance between the two proposed distributions.

The concentration effect was positive in all seven fits, with interval [.0386, .1250]. It fell from .161 on the first decision to .033 at decision 12 and .002 at decision 48. Direct gate concentrations had exactly zero effect. By the third shared input, every donor effect on that gate had disappeared.

Next, let the two complete donor states control the body. Over the night, isolated donors led to 16.25 more moves, .458 fewer injuries and .195 fewer gains per 1,000 decisions. Additional effort cost .260. The net difference was **+.003** [−.137, .136]. A persistent signal changed movement with little average change in return.

[An avoided injury](https://26medias.github.io/artificial-life/inspect.html?record=arbitration-injury.json) and [a missed gain](https://26medias.github.io/artificial-life/inspect.html?record=arbitration-gain.json) show both possibilities. We chose these separate examples for illustration. The [recording procedure](../FRAMEWORK.md#trace-a-single-change-in-action) also checks what would have happened if the experimenter independently forced the disputed command.

## Does inheriting the gate help?

Now let eight founders live together in 128 new crowded worlds per motor. Each starts with four individuals of each type. Repeat with types exchanged between founders. Children inherit which rule they use. Their concentrations, sensory wiring, contact records and acquired links start afresh. There is no mutation, further gate training or charge for running two networks. Selection acts on the existing alternatives.

At tick 768, compute the fraction of all time lived in each world attributable to the pool lineage, including time before death or extinction. Average worlds and assignments within motor. A share of 50% means that the two lineages contributed equal time on average.

| Opponent | Pool share | 95% interval | Pool moves¹ | Opponent moves¹ |
|---|---:|---:|---:|---:|
| Ignore the link, primary | 49.52% | 48.65–50.33 | 286 | 280 |
| Always use the link | 52.85% | 51.80–54.30 | 286 | 450 |
| Crowded habitat mean | 50.56% | 50.32–50.82 | 286 | 306 |
| Direct gate | 50.15% | 49.61–50.70 | 287 | 284 |

¹ Moves per 1,000 living decisions in darkness across eight nights.

The pool lineage gained time against unrestricted use of the link and against the calibrated constant for all seven follow-up motors. The primary comparison gives no clear evidence of an advantage over ignoring the link. This matters for interpreting the short return experiment. A policy can improve performance averaged over two habitats while offering little to a lineage that always lives in one of them.

## Starting motors and uncertainty

The first row is the development motor. All other averages in this report use the seven remaining motors with equal weight. The first contrast compares the pool gate with the best constant across both training habitats. The second measures the signed concentration transplant effect over the first twelve night decisions. The last two columns show the pool lineage's time share.

| Motor | Best constant | Net difference | Concentration effect | Against ignoring | Against full use |
|---|---:|---:|---:|---:|---:|
| 167011, development | 0 | +.717 | +.0808 | 49.95% | 52.55% |
| 167017 | 0 | +1.497 | +.1034 | 48.86% | 53.83% |
| 167029 | .25 | +1.480 | +.1164 | 47.72% | 51.68% |
| 167037 | 0 | +1.140 | +.1894 | 50.17% | 56.84% |
| 167049 | 0 | +1.076 | +.0021 | 48.33% | 52.04% |
| 167061 | 0 | +.511 | +.0423 | 50.47% | 52.09% |
| 167071 | 0 | +1.055 | +.0249 | 51.05% | 51.47% |
| 167079 | 0 | +.928 | +.0806 | 50.02% | 52.03% |

Intervals are descriptive pointwise 95% percentiles from 32,768 matched resamples of whole motors. Each motor has one trained gate of each kind. The intervals combine differences in starting motor, gate training and test worlds. These controls establish an effect of prior experience on a learned decision. They do not establish a unique benefit of the extra concentrations, a particular emotion or an evolutionary origin for the gate.

## Reproduce

[Gate fits](../results/arbitration/gates/) · [Return estimates](../results/arbitration/evaluation/summary.json) · [Memory estimates](../results/arbitration/memory/summary.json) · [Lineage estimates](../results/arbitration/competition/summary.json)

Use the [CPU environment](../README.md#reproduce) to validate the fits and recalculate the estimates and both figures from archived trajectories and counts.

```bash
python -m alife.experiments.arbitration --out results/arbitration/gates --audit
python -m alife.experiments.evaluate_arbitration --out results/arbitration/evaluation --gates results/arbitration/gates --audit
python -m alife.experiments.inherited_arbitration --out results/arbitration/competition --source results/arbitration/evaluation --gates results/arbitration/gates --audit
python -m alife.experiments.arbitration_memory --out results/arbitration/memory --gates results/arbitration/gates --audit
python -m tools.plot_arbitration
python -m unittest tests.test_arbitration tests.test_evaluate_arbitration tests.test_arbitration_memory tests.test_inherited_arbitration
```

On CUDA, replace `--audit` in the three measurement commands with `--device cuda --reproduce` to rerun the saved gates and compare every result. Use the commands below for a fresh run in `runs/`. The independent crowd calibration from evaluation is required for competition. Device and library changes may affect trajectories.

```bash
python -m alife.experiments.arbitration --device cuda --graph
python -m alife.experiments.evaluate_arbitration --device cuda
python -m alife.experiments.arbitration_memory --device cuda
python -m alife.experiments.inherited_arbitration --device cuda
```

A CPU audit recalculated all three sets of estimates from the stored results. Replaying the frozen gates on CUDA matched the archived test trajectories, competition counts and memory interventions for every motor. These checks reuse the same fits and draws.

---

**Related experiment** · [Can a daytime animal use its memories after dark?](nocturnal.md)
