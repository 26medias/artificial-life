# A learned preference can select for lookalikes

[Artificial Life](../README.md) · [Study 37 in the research log](README.md#37--can-a-harmful-organism-evolve-to-look-inviting) · [Glossary of evolution](../GLOSSARY.md#evolution)

> A creature approaches a familiar marking because it previously led to a gain. A second kind of creature can profit from those encounters. Here its descendants can inherit changes to how they look.

A navigator encounters two beneficial surfaces. After contact with them, it tends to withdraw from a new appearance. A third, harmful surface has an inherited marking. If it makes contact, it has a better chance of leaving descendants.

After 128 generations, the descendants made contact in **30.42%** of fresh lives. Descendants from random parent sampling made contact in **.25%**. When the first two surfaces carried a different population's marking, that gap almost vanished.

This is a restricted form of mimicry. No reproductive weight referred to resemblance. The experiment supplied the sequence of encounters, the movement of the surfaces and a strong advantage for making contact. The changing appearance arose through selection on the consequences of a trained navigator's private experience.

[Design and comparisons](resemblance-design.md) · [Selection](../alife/experiments/select_resemblance.py) · [Transfer](../alife/experiments/evaluate_resemblance.py) · [Per-population results](../results/resemblance/evaluation/summary.json)

![Similarity trajectories, 160 population outcomes and responses to a different reference, memory or navigator](../results/resemblance/selection.png)

## The average hides two outcomes

Each dot in the center panel is a population of 32. For each individual of generation 128 we tested four new encounters, using a fresh navigator every time. Of the 160 populations that evolved around a stable beneficial marking, **54 had more than half their encounters end in contact**. In 103 populations there were no contacts in those tests.

The 54 populations with mean physical similarity above .8 accounted for 99.8% of successful contacts. The cutoff describes the separation in these observations. It was chosen after seeing the distribution. Such populations occurred with all five trained observers, in 16, 12, 9, 5 and 12 of their 32 populations respectively. A strong response within a successful population is compatible with a modest average change in appearance.

## Follow one individual

[Inspect a high-contact population](https://26medias.github.io/artificial-life/inspect.html?record=resemblance-frequent.json). Choose **Third surface**, then **Recall by bearing** and **0°**. At tick 28 the two navigators have identical histories. Each sees a surface approaching from the right. Recall at that bearing is +.812 for the selected marking and zero for the neutral marking. Step forward to watch the first navigator approach and the second turn away.

[Compare a population without a single contact during selection](https://26medias.github.io/artificial-life/inspect.html?record=resemblance-rare.json). All parent weights were equal throughout, so these matching draws produced identical lives. Both examples use the first eligible population on each side of the 50% threshold for fit 503, member zero and a separate CPU seed. The [recording code](../examples/record_resemblance.py) makes both pairs with `python -m examples.record_resemblance`.

## How one lifetime affects another population

Every navigator starts life with empty private memory. Its shared weights come from [earlier training](approach.md) on moving surfaces. Each one has three chances to make contact, 14 ticks apart. Each surface approaches on a randomly offset path and can disappear without touching. Two surfaces carry the same reference marking. The third carries an individual's inherited marking. Optical measurements are noisy and a contact provides a tactile measurement.

In each population, sample 32 parents with replacement. Each individual has reproductive weight .1 plus one for contact with its navigator. Every offspring inherits a visible six-dimensional unit vector and an independent hidden vector from the same parent. Add Gaussian noise with standard deviation .045 per component and normalize. Only the visible vector can affect the navigator. Neither population can read the contact history of previous generations.

The evolutionary process acts on the approaching surfaces. They travel on programmed paths and have no decisions to make. The navigator can learn during life. It does not reproduce in this study.

## What changed in the inherited markings?

Measure cosine similarity to each population's original random reference. A value of 1 means identical directions. Two independent markings average zero. In the changing condition the reference used for encounters is drawn anew each generation. The comparison still measures resemblance to the original reference. The hidden vector has the same inheritance and mutation rules as the visible one.

| Encounter history | Visible similarity at 128 | Hidden similarity | Initial contact rate | Contact in last 16 generations |
|---|---:|---:|---:|---:|
| Stable beneficial marking | .281 | .014 | .35% | 29.69% |
| Changing beneficial marking | .024 | .005 | .39% | .43% |
| Stable, erase before third surface | .012 | .022 | 98.42% | 98.67% |
| Stable harmful marking | −.028 | .008 | 99.26% | 99.45% |
| Uniform parent sampling | −.010 | .015 | — | — |

For visible markings the primary stable-minus-changing difference was +.257 [.133, .360]. For the invisible marker it was +.009 [−.022, .042]. The visible difference had the same sign in all five fits. The hidden marker can hitchhike with a parent's visible marking. Its mean is a control for a directional change shared across populations.

Why does erasure give so much contact? The navigator generally approaches an unfamiliar surface at the start of life. Clearing its private state and pending contact measurements just before the third release restores that tendency. After two beneficial exposures the navigator has usually had two gains (1.989 per life in the last 16 generations). It now tends to avoid a different surface. After two *harmful* exposures, it has usually sustained one injury (.995 per life) and often goes toward a new appearance. The [training prior](priors.md) helps explain why appearance matters more under one history.

## Change the experience in fresh lives

Use all 5,120 selected and 5,120 neutral descendants, including populations with no earlier contact. In each test the navigator gets two opportunities to encounter the same beneficial surface before meeting the descendant. Change one factor at a time. The measured event is contact with that third surface. Every such contact injures the navigator.

| Test | Selected | Neutral | Difference in percentage points |
|---|---:|---:|---:|
| Original reference | 30.42% | .25% | +30.17 [19.50, 39.13] |
| Another population's reference | .33% | .22% | +.11 [−.02, .24] |
| Clear private state | 98.51% | 98.52% | −.01 [−.08, .03] |
| Another trained observer | 27.10% | .27% | +26.83 [19.05, 33.03] |
| Faster surfaces | 30.46% | .28% | +30.18 [19.65, 39.16] |

The primary interaction was **+30.06 percentage points [19.52, 38.94]**. This compares the selected advantage with the original reference against that with the exchanged reference. The first motor response to the third surface also changed. Expected movement toward it averaged +.048 for selected markings and −.320 for neutral ones. With a foreign reference both means were about −.319.

The five original fit indices are the units for the 32,768 paired bootstrap resamples. Brackets are descriptive 95% intervals conditional on the populations and trials. The alternate observers rotate the same five networks, making those rows interdependent. Selection and testing use the same type of three-release life. Neither a field of freely moving neighbors nor an observer that evolves in response has been tested here. No inference about intent follows.

## Reproduce

Use the [framework installation](../FRAMEWORK.md) with the archived navigators. The original physical trials used CUDA. Parent choice, mutation and ancestry calculations use CPU draws.

```bash
python -m unittest tests.test_resemblance tests.test_evaluate_resemblance
python -m alife.experiments.select_resemblance --device cuda --graph
python -m alife.experiments.evaluate_resemblance --device cuda
python -m alife.experiments.evaluate_resemblance --source results/resemblance/selection --out results/resemblance/evaluation --audit
python -m tools.plot_resemblance --root runs/resemblance/evaluation
```

The [selection archive](../results/resemblance/selection/) records every contact used for selection. The CPU audit reconstructs the genetic trajectories from those contacts, compares all final inherited vectors, checks the observer and source hashes and recalculates the paired summary. It does not repeat the physical encounters. The [test archive](../results/resemblance/evaluation/) includes the separate observations in fresh lives. Plotting requires Matplotlib and NumPy.

[Which populations eventually evolved similar markings?](discovery.md)

---

**Related experiment** · [Why did lookalikes evolve in only some populations?](discovery.md)
