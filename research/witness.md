# Can a body learn what to avoid by seeing another body get hurt?

[Artificial Life](../README.md) · [Study 101 in the research log](README.md#101--can-a-creature-learn-what-to-avoid-by-watching-a-neighbor-get-hurt) · [Glossary of learning](../GLOSSARY.md#learning)

> A creature sees something touch a neighbor. If the neighbor is hurt its appearance changes. Later the observer can take or refuse the same material before it has any personal experience of the consequences.

**Yes, under a specific arrangement.** An observer watched two unfamiliar materials reach other bodies. It had never touched either one. When a material later reached the observer, it opened with probability **96.40%** if the earlier recipient stayed intact and **2.60%** if the recipient was hurt. Changing the earlier approach paths by .18 units reduced that gap from 93.80 percentage points to **7.50**.

[Run the trained observers](https://26medias.github.io/artificial-life/witness.html) · [Design and development history](witness-design.md) · [Every fit and intervention](../results/witness/comparison.json)

![In each of eleven new fits the effect of an earlier injury was large with paired training and variable with independent training. Moving the incoming paths or erasing memory removes most of the difference.](../results/witness/witness.png)

## Two lives with the same last image

A disc moves away from the observer toward a passive feeder. Another disc does the same on the far side. One causes damage when absorbed. Its recipient loses 80% of its integrity and reflects 80% less light. The other stays intact. The assignment is random and independent of appearance. The two recipients have their own random coatings. Three additional surfaces reflect light in the background.

Two copies of the observer get the same starting geometry, materials, coatings, sensor errors and motor draws. Change which material causes damage. After four images the scene disappears. Three frames of sensor noise follow. Then the same material approaches both observers from the same new bearing. The first sees a material that left its earlier recipient intact. The second sees one that hurt its recipient. All 384 final readings are identical across the copies.

The aperture can open on every step. Only opening at the last step admits a disc. A helpful contact gives +1, a damaging one gives −1 and closing gives zero. Neither observer has ever experienced a consequence until the decision we measure. We average the probability of opening in the first copy minus that in the second. With equal numbers of safe and harmful offers, half the gap is the expected net gain per offer. We also keep every sampled choice and its actual consequence.

## How the observer remembers

Each of 64 rays returns six noisy reflectances from the nearest surface or noise alone. A [neural encoder](../alife/neural/encoding.py) turns those six numbers into eight. The decoder trains on reconstruction. The observer receives no list of bodies, contact signal from a feeder, motion vector, injury label or clock.

At every ray a [writer](../alife/neural/transitions.py) compares the preceding code with the new one. It proposes a four-number value and a strength. All rays compete with a silent option. Each update uses the earlier code as the key. The resulting 12 × 4 matrix belongs to this individual. Its previous contents decay by 3% per step. Current codes query the matrix before any write. A [neural motor](../alife/neural/aperture.py) combines the resulting values and current codes across the eye to set one probability of opening.

We supplied a way to associate a sensation with what follows it. Training fitted the maps from sensations to keys, writes and actions. A new observer starts with these fixed weights and empty memory. It acquires a new association during its own short life. There was no reproduction or selection.

## Training rarely worked this well with independent scenes

The first [development run](witness-design.md#development-with-independent-scenes) learned to reconstruct the optical field. None of its 2,048 test choices changed when the early injury changed. We tried a different way of drawing a training batch. That change worked in development. We kept both methods for all eleven fresh starts.

| Training method | Open after intact | Open after injury | Gap in percentage points, 95% interval | Sampled gain per offer |
|---|---:|---:|---:|---:|
| 256 independent scenes | 59.60% | 38.35% | 21.25 [3.37, 41.90] | .1075 |
| 128 matched pairs | 96.40% | 2.60% | 93.80 [93.39, 94.16] | .4690 |

The increase with pairing was **72.55 points** [51.65, 90.55]. The smallest paired gap was 92.46 points and the largest was 94.81. Independent training produced two large effects of 82.57 and 87.28 points, two intermediate effects of 33.22 and 28.75 and seven below two points. Six of those seven had zero sampled net gain. The [individual fits](../results/witness/evaluation/summary.json) matter more than a single average here.

Each matched training pair shared its layout and random draws. The simulator gave the two copies opposite assignments of damage. Both could open, both could refuse or they could disagree. Each network saw only one life at a time and received only its own chosen outcome. If two identical decisions to open would increase or decrease opening indiscriminately, the opposite returns can cancel that part of the update.

This sampling procedure uses information available to the experimenter. It also halves the diversity of layouts per update. We have not isolated which change matters. Both methods used 1,500 updates of 256 individuals, identical starting weights, the same optimizer and the same [action, entropy and reconstruction losses](../alife/learning/witness.py). No reward favored observing another body.

## What can break the effect?

Each row changes one thing after paired training. Intervals describe the gap in percentage points. A negative gap means the observer is more willing to take a harmful material.

| Test | Open after intact | Open after injury | Gap and 95% interval |
|---|---:|---:|---:|
| Normal | 96.40% | 2.60% | 93.80 [93.39, 94.16] |
| Hide the optical change | 99.93% | 99.93% | 0 exactly |
| Erase the matrix before the offer | >99.99% | >99.99% | 0 exactly |
| Swap the matrices | 2.60% | 96.40% | −93.80 [−94.16, −93.39] |
| Dim the intact body instead | 2.60% | 96.40% | −93.80 [−94.16, −93.39] |
| Give the earlier discs unrelated appearances | 88.91% | 89.08% | −0.17 [−0.87, 0.50] |
| Rotate the visible recipients after contact | 99.75% | 99.79% | −0.04 [−0.11, 0.01] |
| Shift the paths sideways by .18 | 94.71% | 87.21% | 7.50 [6.18, 8.91] |
| Wait 15 frames instead of three | 99.28% | 31.61% | 67.67 [54.94, 77.63] |
| Sample 32 directions | 95.81% | 4.47% | 91.34 [90.73, 91.87] |
| Sample 128 directions | 96.71% | 1.59% | 95.12 [94.75, 95.46] |

Exchanging just the matrix reversed the response. Hiding the earlier change made the two decisions identical. In either history the trained observer usually opened when the relevant evidence was missing. A longer delay mainly increased harmful openings.

The aligned geometry makes a shortcut possible. A single ray can see a material and then the dark surface exposed when it disappears. An association between those two readings could be enough. Moving the paths or changing the recipients' bearings disrupted the effect even though damage still occurred. We have evidence for a useful association across time. This experiment cannot establish whether a body recognized another individual or understood its injury. [A follow-up](neighborhood.md) separates the two events across different rays.

## Inspect a life

[Start with the first held-out pair of the first follow-up fit](https://26medias.github.io/artificial-life/witness.html). At frame 3 find the recipient marked R in each history. Advance to frame 8. Both retinal images match and the memories differ. In [the exchange](https://26medias.github.io/artificial-life/witness.html?arm=exchange&frame=8), the observer accepts the damaging offer and refuses the helpful one. [Switch to independent training](https://26medias.github.io/artificial-life/witness.html?training=independent) and both refuse this particular draw.

The inspector uses the first 16 test pairs of each fit, including development. They were taken in archive order. The [exporter](../tools/record_witness.py) checks optical reconstruction and decisions against the original engine. Colors, markers and object numbers help a person interpret a scene. Only noisy spectra enter the [browser controller](../docs/witness-brain.js). A [test](../tests/witness.test.cjs) compares both training methods, both histories and eight settings against all 6,144 corresponding archived commands. Every choice agreed. The largest absolute probability difference was below .000003 on Node 24. Free changes to the dimming level produce new predictions. They are outside the study estimates.

## Reproduce

Each of 237102–237112 initialized one matched comparison of training methods. Both were evaluated on eight batches of 256 new pairs using the fit seed plus 1,000. The primary measure was the paired training gap with normal optics. We averaged within each fit and resampled the eleven complete starts 32,768 times with seed 238201 for descriptive pointwise 95% intervals. The other comparisons are secondary. We excluded 237101 from every interval and average above.

Audit the weights, individual choices, interventions and aggregate estimates on CPU from a full checkout.

```bash
python -m tools.compare_witness --audit
python -m unittest tests.test_witness
node --test tests/witness.test.cjs
python -m tools.plot_witness
```

Train and evaluate in a new directory. Use a matching CUDA device and software stack to reproduce the original random streams. For exact checks against the supplied archives, change `p` to `results/witness` and add `--reproduce` to the four training and evaluation commands.

```bash
p=runs/witness
python -m alife.experiments.witness --device cuda --graph --out "$p/policies"
python -m alife.experiments.witness --device cuda --graph --paired --out "$p/paired/policies"
python -m alife.experiments.evaluate_witness --device cuda --policies "$p/policies" --out "$p/evaluation"
python -m alife.experiments.evaluate_witness --device cuda --paired --policies "$p/paired/policies" --out "$p/paired/evaluation"
python -m tools.compare_witness --root "$p"
python -m tools.record_witness --root "$p" --device cuda --out runs/witness-reading
```

All 24 training runs and evaluations reproduced on the original RTX 3080. The exports also reproduced. To audit the published scenes on that device run `python -m tools.record_witness --device cuda --audit`. To test the inspector locally, serve `docs` on port 8703 and run `python tools/check_witness.py` with Playwright and Chrome installed.

---

**Related experiment** · [Can an eye connect a meal with an injury a little to the side?](neighborhood.md)
