# What limits the evolution of a lookalike?

[Artificial Life](../README.md) · [Study 38 in the research log](README.md#38--why-did-lookalikes-evolve-in-only-some-populations) · [Glossary of evolution](../GLOSSARY.md#evolution)

> In this population a useful marking can bring a harmful organism into contact with an animal. To distinguish luck at the start from later evolution, we can give the same founders more time or give their offspring more ways to differ.

A [previous experiment](resemblance.md) let physical contact with a trained navigator determine the chance of leaving offspring. Some populations evolved markings that resembled surfaces the navigator had learned to approach. Most did not. Were they unlucky on the first encounter, short of time, or short of variation?

**Extra generations helped only when offspring could acquire new markings.** With exact inheritance, 16 of 160 populations made frequent contact after 128 generations. The same 16 did so after 512 generations. With the original mutation size, the count rose from 54 to 88. A larger mutation size raised it from 101 to 151, with a loss of precision among populations already able to make contact.

[Design](discovery-design.md) · [Selection and replay](../alife/experiments/discovery.py) · [Ancestry tracker](../alife/analysis/ancestry.py) · [Population results](../results/discovery/summary.json)

![Time to frequent contact, response in fresh lives and consequences of a single reproductive advantage](../results/discovery/discovery.png)

## Contact and inheritance

Each population starts with 32 random six-channel markings. Each individual approaches a fresh navigator that just encountered two beneficial surfaces with the same fixed marking. Touching the navigator gives the individual reproductive weight 1.1. Otherwise it has weight .1. We draw 32 parents with replacement. The approaching individuals inherit a visible vector and a separate hidden vector. All movement paths of the approaching surfaces are supplied. The navigator learns from contact within life. Its shared neural parameters were fitted earlier and do not change.

Each genetic comparison uses the same founder vectors, observer, placement, movement draws and parent quantiles. The original mutation adds Gaussian noise of standard deviation .045 per component, then normalizes. The larger mutation doubles that displacement scale. With exact copying every offspring gets a bit-for-bit copy of both vectors from its parent.

Two measures of contact are useful. The left panel above records when at least 16 of the 32 individuals first made contact in one generation. The center panel shows an independent physical test. Each descendant at the checkpoint gets four new encounters. A population qualifies as **frequent** when more than 64 of its 128 test encounters end in contact. The threshold came from the split in the earlier experiment. It describes those data and is exploratory here.

| Inheritance | Generations | Ever had contact | Ever reached 16 | Frequent in new lives | Overall test rate | Mean similarity |
|---|---:|---:|---:|---:|---:|---:|
| Exact copy | 128 | 77 | 16 | 16 | 9.65% | .139 |
| Exact copy | 512 | 127 | 16 | 16 | 9.59% | .134 |
| Original | 128 | 102 | 53 | 54 | 30.42% | .281 |
| Original | 512 | 145 | 88 | 88 | 49.63% | .439 |
| Double | 128 | 125 | 102 | 101 | 46.33% | .549 |
| Double | 512 | 159 | 153 | 151 | 69.23% | .865 |

All counts are out of 160. Each of five navigation fits accounts for 32 populations. In the original condition extending selection increased the fraction with frequent contact by **21.25 percentage points** more than in the exact-copy condition, with paired interval [15.00, 28.13]. For all test encounters together, the corresponding change was +19.27 points [13.42, 24.91].

## How much does the first opportunity matter?

With exact copying every population that ever reached 16 contacts had at least one contact in its founder generation. All 16 reached the threshold within three more generations. By generation 512, every population had only one surviving founder line. An isolated lucky contact remained possible even where the same appearance rarely worked.

Under ordinary mutation, 58 of the 88 populations that reached 16 contacts did so within four generations of the first contact. The median delay was three generations. The longest delay was 463 generations. More than one route to success was possible.

To test the first opportunity directly, return to the original 128-generation histories. At the first generation in each population where anyone made contact, allow the ordinary physical outcomes but sample all parents with equal probability for that generation only. Then resume normal selection. Every population keeps its random streams. The 58 without a single contact were unchanged.

| At generation 128 | Ordinary selection | First advantage removed | Ordinary minus removed, points |
|---|---:|---:|---:|
| Populations retaining any descendants of the first successful members | 73 / 160 | 32 / 160 | +25.63 [20.63, 31.25] |
| Mean share of the population from these members | 40.31% | 19.24% | +21.07 [16.19, 27.23] |
| Frequent in new lives | 54 / 160 | 48 / 160 | +3.75 [−.63, 7.50] |
| Overall test contact | 30.42% | 27.28% | +3.15 [−.67, 6.50] |

The reproductive opportunity mattered for ancestry. The smaller effect on later contact is less certain. Both branches reached frequent contact in 45 populations. Nine qualified only under ordinary selection, and three qualified only when the first advantage was removed. When multiple individuals succeeded at the first event, we tracked descendants of all of them together.

## What did more variation cost?

At double mutation, 99 populations retained frequent contact, 52 gained it and two lost it between the two checkpoints. All 54 populations that already qualified under ordinary mutation at 128 still qualified at 512, along with 34 newcomers. At 512, 86 populations qualified under both mutation sizes. Within these 86, average contact was 90.49% with the original mutation and 73.29% with double mutation.

This last comparison conditions on successes in both groups. The unconditioned test rate still favored the larger mutation size by 19.60 percentage points [13.40, 25.80] at generation 512. The study tested only three mutation sizes in a single six-dimensional appearance space, with a stable reference and an imposed 11-fold ratio of reproductive weights. It cannot identify a generally optimal mutation rate.

Intervals are descriptive 95% percentiles over 32,768 paired resamples of five observer indices. Each comparison keeps the set of populations within an index together. The original 128 generations and their test lives were reproduced exactly on the same equipment. They are shared with the [original experiment](resemblance.md), so the follow-up is a controlled extension of those particular histories.

## Reproduce and check

Use the [original selection and test archives](../results/resemblance/) with the [framework installation](../FRAMEWORK.md). Full physical replay requires compatible device arithmetic and random draws. The original run used CUDA. CPU reconstruction uses the saved binary contact records.

```bash
python -m unittest tests.test_discovery
python -m alife.experiments.discovery --device cuda --graph
python -m alife.experiments.evaluate_discovery --out runs/discovery
python -m alife.experiments.evaluate_discovery --out results/discovery --audit
python -m tools.plot_discovery --root runs/discovery
```

The [audit](../alife/experiments/evaluate_discovery.py) checks the source archives, repeats parent choice and mutation, traces the first successful members and original founders, compares the recovered genes, checks dates against the full contact histories and reconstructs all paired estimates. The chart also checks the cumulative curves against both checkpoint counts. NumPy and Matplotlib are needed only for the plot.

---

**Related experiment** · [Does an inviting disguise work in a crowd?](crowd.md)
