# Learning from a resource another individual has used

[Artificial Life](../README.md) · [Study 40 in the research log](README.md#40--can-you-learn-what-to-eat-before-your-first-meal) · [Glossary of learning](../GLOSSARY.md#learning)

> Imagine watching a stranger empty several bowls. You can see how much is left but have never tasted the food. What do you try first when the bowls have all been refilled and rearranged?

One individual eats. A second can sense how much material remains, but has yet to taste anything. We refill every site and shuffle the positions before the second individual's first meal. **The observer gave helpful materials a 99.72% probability of being chosen. Hiding the earlier changes in supply reduced it to 49.99%.**

The result was easy for several controllers to achieve. A programmed rule that remembered one marking scored 99.94%. A harder test came when what helped the first individual hurt the second. The observer's new memory then made it slow to learn from its own injuries.

[Protocol and pilot](observation-design.md) · [Shared habitat](../alife/habitats/shared_patch.py) · [Field memory](../alife/neural/field_memory.py) · [Trained controllers](../results/observation/policies/) · [Measurements](../results/observation/evaluation/)

![How the first body learns, how earlier supply readings affect the next body, and how replacing memory changes the choice](../results/observation/observation.png)

## Where does the information come from?

A world has four materials with random optical signatures. Two materials help each body. Both bodies measure all sites. Neither knows the assignment, which changes between worlds. Each has a different ordering of the sites on every tick and independent sensory noise. A meal removes exactly the same amount of material whether it helps or hurts. The details of renewal, sampling and access are [specified by the habitat](observation-design.md#what-can-either-individual-sense).

The first consumer has a [previously trained neural policy](adaptation.md). It receives feedback when it eats. Its first choice was beneficial in 50.07% of worlds. By meal three it reached 98.61% and by meal eight, 99.48%. Materials that helped it repeatedly lost stock. This consumer had never been trained to influence another individual.

The observer measures the amount left at each site. It cannot sample until the other body has stopped. It sees no action, outcome, identity, hidden effect or signal from the first body. After nine observations every site is full again. The observer can now eat four times and receive feedback of its own.

We trained three kinds of observer from scratch using their own intake. The training procedure also rewarded accuracy in predicting their own feedback. Every tested individual started with its trained parameters and empty private state. No reward favored following another's choices.

- **Field memory** adds a 12 × 4 matrix to the existing hybrid. It can learn to store information about any location before making an active choice. It uses a learned encoder, a reconstruction loss and a learned allocation of writes. It has 7,889 parameters and 1,062 bytes of private state.
- The **hybrid** has recurrent state, neural regulation, records of requested sites and personal feedback, and a private matrix updated from those requests. It has 6,737 parameters and 870 private bytes.
- The **recurrent** model has 6,730 parameters and 161 private bytes. It uses a recurrent network without separate regulatory or associative modules.

The field model has additional parameters and a different training loss. A comparison of scores alone cannot isolate the effect of its matrix.

## Which observations matter?

The table shows the probability assigned to beneficial sites at the first meal. The last row switches to six materials, of which three help. All other rows keep the same four materials and initial draws across conditions within a fit.

| Change to an observer's experience | Field memory | Hybrid | Recurrent |
|---|---:|---:|---:|
| Ordinary supply readings | **99.72%** | 99.37% | 99.06% |
| Supply always looks full before eating | 49.99% | 50.04% | 50.06% |
| Only the final depleted frame shows supply | 58.01% | 72.63% | 82.98% |
| Hide only that final frame's amount | 96.91% | 98.80% | 98.30% |
| First consumer has opposite needs | .28% | .65% | .86% |
| First consumer draws at random | 50.00% | 49.98% | 50.21% |
| Different first consumer with independent training | 99.71% | 99.34% | 99.08% |
| Clear all private state before the first meal | 49.99% | 50.04% | 49.80% |
| Wait 16 extra ticks observing full stores | 51.58% | 90.69% | 69.79% |
| Six materials, ordinary timing | 98.01% | 98.93% | 97.60% |

For field memory, seeing supply changes added **49.73 percentage points** [49.68, 49.77] to the primary outcome. Actual first meals were beneficial in 99.73% of worlds with the ordinary history. Reversing only what helped the first consumer drove the observer's choices in the wrong direction. The sign of the information depended on the two bodies sharing needs.

One late observation contained enough information. A fixed rule that stored the spectrum at the least full site in the final depleted frame, then chose the closest match, succeeded in 99.94% of worlds. It also failed when the first body had the opposite needs, scoring .07%. We added this comparator after the pilot. Showing a trained policy only the last supply frame changes the distribution of its earlier experience. Its poorer performance there cannot establish a minimum number of observations.

## Which memory carries the preference?

We ran a second life with opposite effects for the first consumer. Before the observer could eat, we exchanged parts of its private state between the two lives. All current inputs were identical.

| State from the opposite history | Probability of a helpful first meal |
|---|---:|
| None | 99.72% |
| Only the 48 values in the field matrix | .38% |
| All private state except the matrix | 99.63% |
| Entire private state | .28% |

Replacing the matrix alone reduced the probability by 99.34 points [99.25, 99.44]. The complementary replacement reduced it by .08 points [.03, .15]. This identifies a route for the preference in these fits. The state combinations produced by the swaps can be unusual.

## Why did the preference disappear during the wait?

The memory update retains 96% of the old matrix before writing. During the delay, the observer saw new views of the same materials at full stock. Its success fell toward chance. We ran an [exploratory follow-up](observation-design.md#exploratory-follow-up-after-the-main-measurements) after seeing the results above.

![Probability of benefit over a delay, then the price of forgetting correct and misleading preferences](../results/observation/memory.png)

| Matrix during 16 additional observations | First choice probability |
|---|---:|
| Ordinary updates | 51.58% |
| Allow decay, block new writes | 85.76% |
| Keep the original matrix fixed | 99.74% |
| Update normally, restore the earlier matrix at the end | 99.56% |

Blocking writes while preserving passive decay improved the result by 34.18 points [29.38, 38.89]. Under ordinary updates the mean matrix norm changed from 1.73 to 1.49. Its mean cosine similarity to the original fell to .48. Further observations changed what the matrix contained. Restoring it after the delay recovered most of the performance even though all other state had continued to change.

## Can an injury correct a misleading preference?

When the first consumer had opposite needs, the field model's actual success rose from .23% on its first meal to only **37.96%** on meal four. The original hybrid reached **97.18%** and the recurrent policy reached **94.04%** on meal four.

We kept every first choice and its consequence. Clearing just the field matrix once after this meal raised fourth-meal success to 75.86%, a gain of 37.90 points [19.98, 55.83]. Clearing it before every remaining choice raised success to 80.85%. Keeping the matrix and blocking the observer's own feedback left performance at .45%. When both bodies had the same needs, clearing the matrix once **cost** 18.55 points [13.71, 25.86] at meal four.

The observer learned from an indirect physical trace left by another consumer. That finding requires no assumption about social intent or identifying another individual. The regular order of access, rapidly learning first consumer and shared consequences during training made this cue especially reliable. We did not test transmission down a chain, reproduction or free access to competing stores here.

## Reproduce

The [training code](../alife/experiments/observation.py) uses the [same local measurements and settlement](../alife/learning/observation.py) as the two-body simulator. Tests compare the choices, feedback and private state of the two implementations. The six training seeds use 4,096 new worlds each. For each contrast the analysis averages within a fit and resamples the six paired means 32,768 times with seed 143137. The 95% percentile intervals describe variation over these fits. All use the same main first consumer. The one alternate consumer is a transfer check.

Run `python -m examples.observation` for a short [two-body comparison](../examples/observation.py) on CPU.

With the [framework installed](../FRAMEWORK.md), run the physical tests and regenerate the experiments.

```bash
python -m unittest tests.test_observation tests.test_observe_trials
python -m alife.experiments.observation --device cuda --graph
python -m alife.experiments.evaluate_observation --device cuda
python -m alife.experiments.observation_memory --device cuda
python -m tools.plot_observation --root runs/observation
```

To check the published measurements on CPU, use the commands below. The [first analysis](../alife/experiments/evaluate_observation.py) scores the archived material choices against the hidden assignments and recomputes aggregate estimates from the saved probabilities. The [follow-up](../alife/experiments/observation_memory.py) verifies the earlier results, first choices, decay curves and later choices from [paired records](../results/observation/memory/). A full rerun of the physical histories uses the original CUDA random streams. The plot requires NumPy and Matplotlib.

```bash
python -m alife.experiments.evaluate_observation --root results/observation/policies --out results/observation/evaluation --audit
python -m alife.experiments.observation_memory --root results/observation --out results/observation/memory --audit
```

---

**Related experiment** · [How far can a food preference travel?](chains.md)
