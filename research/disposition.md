# Can a newborn respond to a danger that only its ancestors encountered?

[Artificial Life](../README.md) · [Study 105 in the research log](README.md#105--can-a-newborn-avoid-something-that-hurt-its-ancestors) · [Glossary of evolution](../GLOSSARY.md#evolution)

> Before a newborn has its first meal, we can watch its reaction to a material its ancestors encountered. Children inherit connections between appearance and movement. Each starts with an empty record of personal experiences.

**A small inherited difference appeared in both sets of worlds. One personal encounter was much more influential.** Before any contact, newborns in vulnerable bodies touched a formerly safe material more often than a formerly harmful one. Compared with an independently mutating set of silent connections from the same family, the gap was **7.19 percentage points** across founding worlds and **4.50 points** in a repeat on fresh ground. The same seven trained brains contributed to both results.

[Design and failed habitat calibration](disposition-design.md) · [Family histories](../results/disposition/populations/) · [Newborn decisions](../results/disposition/evaluation/) · [Control investigation](disposition-check.md) · [Replication](../results/disposition-check/) · [Enter a related live population](https://26medias.github.io/artificial-life/nursery.html)

![The contact gap was larger with expressed weights in stable worlds in both runs. An arbitrary grouping changed direction. Personal experience reversed the sign when it contradicted ancestral outcomes.](../results/disposition/disposition.png)

## What can a newborn inherit?

Give a body the frozen [visual controller](risk.md) that already learned to manage energy and injury in earlier training. Its eye reads six channels at each of 64 bearings, including light from neighbors. Each life starts with empty contact memory and zero regulatory concentrations. After a contact the body can remember a material and what happened to it. It sees no label for a surface or its effect.

We add **18 weights** connecting the visible spectrum to the same three inputs used by personal recall. Every founder starts with all weights zero. At birth each weight has a 1/18 chance of changing by a Gaussian increment of standard deviation .16, limited to [−1.5, 1.5]. A silent matrix starts at zero and changes by independent draws on exactly the same family tree. Only the expressed matrix affects decisions during evolution. The silent matrix can hitchhike with successful families, but its own values cannot affect a decision.

The new wiring, inheritance, mutation, associative memory and reproductive costs are designed. No rule says which surface to avoid or how to rank families. The host calculates which individuals reach a meal first and survive to reproduce. The attachment of a particular outcome to a particular material is new in each world.

## Let families live and die

Twelve founders share a periodic square, with space for sixteen individuals. A replenishing population of drifting surfaces supplies energy. A surface can also cause injury. In **stable histories**, two of four materials cause injury throughout life and across generations. In **random histories**, each surface gets a separate independent draw for injury, unrelated to appearance. We retain a grouping of two materials in these worlds only for a control test. It does not determine outcomes during evolution.

The [initial calibration failed](disposition-design.md#the-first-habitat-check-failed). Even the largest supply left only 31 of 48 worlds occupied at step 2,048. Lowering the energy threshold for offering to reproduce from 22 to 18 let 42 of 48 remain occupied with 144 surface slots. We used those values throughout. A birth still costs 12 units and transfers those units to a child with uninjured tissue.

Each row below includes 672 founding worlds, 96 per follow-up policy. The last three counts refer to the census after 2,048 decisions. Mean generation is weighted by the number of bodies still alive, with founders at zero.

| Histories | Births | Occupied worlds | Donors | Founding families left | Mean generation |
|---|---:|---:|---:|---:|---:|
| Original, stable | 882,869 | 558 | 8,239 | 559 | 102.86 |
| Original, random | 878,391 | 552 | 8,095 | 552 | 107.24 |
| Fresh, stable | 888,876 | 560 | 8,287 | 560 | 103.70 |
| Fresh, random | 877,161 | 551 | 8,097 | 551 | 107.87 |

Nearly every surviving world contained descendants of just one founder. The 32,718 living donors therefore provide far fewer independent observations than their number suggests. We keep pairs of histories together within each of the seven policy fits.

## The first approach

Take every donor and grow new copies in isolation with its expressed weights, its silent weights or zeros. No personal state crosses into a copy. Test each of the four materials in four approaches, each with a separate fresh life. The geometry, sensor noise and random decisions by time match within a donor and repetition. A vulnerable body has full energy and only six integrity. A hungry body has eight energy and full integrity. Count contact within eight moves, including a fatal touch.

The **gap** is contact with formerly safe materials minus contact with formerly harmful ones. In random histories this is an arbitrary grouping. Compute the gap separately with expressed weights and the silent copy, then subtract the silent gap. Average donors within worlds. A world that lost all its donors contributes zero to this difference. This is the primary measure for vulnerable bodies and stable histories. Each policy's 96 worlds get equal weight within that policy. We then average the seven policies equally.

| Policy | Stable, original | Stable, fresh | Arbitrary, original | Arbitrary, fresh |
|---|---:|---:|---:|---:|
| 197017 | +2.85 | +3.29 | −1.02 | +1.12 |
| 197029 | +21.16 | +9.23 | −0.28 | +3.48 |
| 197037 | +3.88 | +4.06 | −0.48 | +0.21 |
| 197049 | +9.35 | +10.73 | −4.17 | +7.20 |
| 197061 | +5.07 | +0.40 | −1.24 | −2.87 |
| 197071 | +7.63 | +2.44 | −1.21 | +4.11 |
| 197079 | +0.39 | +1.35 | −2.61 | −0.36 |
| **Mean, points** | **+7.19** | **+4.50** | **−1.57** | **+1.84** |

| Contrast, percentage points per founding world | Original histories | Fresh histories |
|---|---:|---:|
| Stable, expressed minus silent | +7.19 [3.26, 12.45] | +4.50 [2.01, 7.34] |
| Arbitrary, expressed minus silent | −1.57 [−2.60, −0.74] | +1.84 [−0.38, 4.24] |
| Stable minus arbitrary | +8.76 [4.75, 13.79] | +2.66 [0.96, 4.11] |
| Stable, expressed minus zero | +6.58 [3.46, 10.67] | +4.16 [2.19, 6.49] |
| Stable, expressed minus silent in hungry bodies | +2.27 [0.49, 5.23] | −0.51 [−2.49, 0.65] |

Estimates use unrounded quantities. Brackets show pointwise descriptive 95% intervals from 32,768 paired resamples of seven entire fits. A new set of worlds checks variation in population histories and encounters. It does not double the number of fitted controllers. We excluded 197011, used for development, throughout. The hungry comparison changed sign in the repeat.

## Why the negative control matters

Every originally arbitrary gap difference was negative. That made a possible information leak worth investigating. We [planned three checks after seeing the anomaly](disposition-check.md).

1. Recompute the contacts independently. Hold those responses fixed and reassign two of the four materials in every random-history world. In 9,093 of 65,536 [reassignments](../results/disposition-check/shuffle.json) the magnitude of the pooled mean was at least as large. The two-sided Monte Carlo estimate with a one-count correction is .139. This checks arbitrary groupings conditional on the observed behavior. The fit interval above resamples brains with their original groupings. They address different questions.
2. Reverse the unused labels in the actual random-history worlds. All eight runs including development produced identical population events, mutations, censuses and commands through first contact. Delivery of a consequence at contact cannot change which command preceded it.
3. Repeat both histories on fresh worlds. The arbitrary comparison crossed zero and the stable contrast stayed positive but became smaller.

The results argue against direct use of the labels. They also show that the original difference between stable and random histories overstates what repeated in fresh worlds. We retain the original control and the less favorable repeat.

## One experience can reverse the inherited tendency

Now include only worlds with living donors from **stable** histories. Treat these rates as conditional on survival. The first two numbers apply to a newborn's first sight of the material. For the final two, force one contact earlier in the life, restore reserves and give seven decisions of rest. Then compare the same return after a harmless meal or an injurious meal. Current needs are matched.

| Vulnerable copies | First, safe | First, harmful | Return after meal | Return after injury |
|---|---:|---:|---:|---:|
| Original, expressed | 31.87% | 23.90% | 71.93% | 15.87% |
| Original, silent | 23.75% | 24.51% | 66.86% | 13.66% |
| Original, zero | 17.07% | 17.12% | 76.18% | 8.64% |
| Fresh, expressed | 31.32% | 25.98% | 72.83% | 16.02% |
| Fresh, silent | 24.75% | 24.88% | 66.43% | 13.85% |
| Fresh, zero | 17.58% | 17.35% | 76.21% | 8.71% |

Relative to zero, the expressed weights raised contact with **both** kinds of material. The rise was greater for the safe pair. Calling this inherited fear would obscure that distinction.

In the original expressed copies the gap between ancestral groups was +62.32 points if the personal encounter agreed with the ancestral outcome. Contradict it and the gap was −49.80 points. The corresponding fresh results were +60.80 and −52.83. The private record can dominate an inherited difference in these tests. An inherited response in isolated copies may still hurt a family competing in a shared world. In [contests between relatives](home-ground.md), reversing which colors predicted injury cost the inherited family about three percentage points of its share of time alive.

## Reproduce

The archive audits rebuild each genotype from [the parent links and mutations](../FRAMEWORK.md#rebuild-every-parent-link-and-mutation). They check each population's events and accounts and reconstruct newborn contacts from the motor record. We repeated both sets of population and newborn runs on the original GPU.

```bash
python -m unittest tests.test_nursery tests.test_pedigree tests.test_disposition tests.test_newborn tests.test_label_check
python -m alife.experiments.nursery --out results/disposition/calibration --audit
python -m alife.experiments.nursery --out results/disposition/threshold-18 --birth-at 18 --audit
python -m alife.experiments.disposition --out results/disposition/populations --audit
python -m alife.experiments.evaluate_disposition --out results/disposition/evaluation --audit
for check in shuffle fresh assay
do
  python -m alife.experiments.label_check "$check" --out results/disposition-check --audit
done
python -m tools.plot_disposition
```

For exact replay use `--reproduce` in place of `--audit` on the original stack. Use `--device cuda --capture 4` for populations and `--device cuda` for newborn assays. The label shuffle runs on CPU. For the separate reversal check and a fresh set of archives use the commands below.

```bash
python -m alife.experiments.label_check reverse --device cuda --capture 4
python -m alife.experiments.disposition --device cuda --capture 4
python -m alife.experiments.evaluate_disposition --populations runs/disposition/populations --device cuda
python -m alife.experiments.label_check fresh --device cuda --capture 4
python -m alife.experiments.label_check assay --device cuda
```

---

**Related experiment** · [Does an inherited response help a family compete on familiar ground?](home-ground.md)
