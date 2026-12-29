# Does the ability to learn a link between senses help a lineage persist?

[Artificial Life](../README.md) · [Study 63 in the research log](README.md#63--does-learning-to-connect-sight-and-smell-help-a-family-survive) · [Glossary of evolution](../GLOSSARY.md#evolution)

> Imagine learning to recognize a meal by smell during the day and relying on that skill at night. In a crowd, a mix of different odors can be misleading. Families with and without this ability compete over several days.

**In these populations it hurt.** Each newborn could learn which smells went with which sights. Those bodies used the link and recalled outcomes above chance in a separate test. In competition with equally equipped bodies whose linking synapses stayed at zero, their lineages took **46.5% of time lived** (95% interval 45.5–47.6%). They lost ground with each of seven follow-up motors.

An individual that recognized a helpful or harmful surface in isolation could still struggle in a crowd. In the population, the learners moved more often at night and gained little extra material. Much of their world was also unfamiliar. At first dusk they had touched only 1.61 of their world's four materials on average.

[Competition design](daylight-design.md) · [First-dusk tests](daylight-probe-design.md) · [Organism and habitat](../FRAMEWORK.md#put-sight-and-smell-into-a-shared-habitat) · [Competition estimates](../results/daylight/summary.json) · [Probe results](../results/daylight/probe/summary.json) · [Contact histories](../results/daylight/contacts/summary.json)

![Outcome recall for familiar and unfamiliar materials, night activity and the declining share of time lived by each learning lineage](../results/daylight/daylight.png)

## What changed since the individual trials?

In [short individual lives](twilight.md), learning a link between two sensory arrays prevented injuries at night. The benefit reversed when all materials drifted freely. Here forty surface slots move independently of the bodies. Residents compete for individual surfaces, block light, emit chemicals, age, reproduce and die. Each world begins with eight founders and can support sixteen residents. Eight 48-tick days alternate with eight 48-tick nights. A life can last at most 250 ticks.

- **Designed biology.** Each body sees 64 directions in light. Eight sites always sample nine chemical channels from a common field. Each drifting material emits one unit per tick. Each living resident contributes .05 units, including its own odor. The field retains seven releases. Vision and smell each use a pooled history of four frames. Movement uses vision in light and smell otherwise.
- **Earlier training.** The recurrent motor, neural regulator and four decaying internal concentrations come from [learning to move by sight](nocturnal.md). The weights stay fixed here. Each body recalls up to eight contacts, storing its measured scene from the preceding decision with the outcome.
- **Individual experience.** The order of smell channels is randomized afresh at birth. A learner begins with 54 zero synapses. A local prediction rule changes them in response to coincident sights and smells, without using the outcome. A smell can then point to a visual memory. Both lineages can directly remember smells encountered after dark.
- **Inheritance.** The difference between lineages is the ability to form this link, with no added maintenance charge. A child gets its parent's type and empty memories. Its wiring and acquired weights are private. Types do not mutate. This measures selection among supplied alternatives.

## Follow the lineages

Each comparison uses 128 worlds per starting motor with four founders of each type. Repeat with the assignment of types to founders exchanged. At every census, divide the difference in accumulated time lived by the sum in that world. Average over assignments, worlds and then starting motors. The share in the table equals half that normalized difference plus one half. Extinct populations remain in all calculations.

| Opponent and conditions | First dusk | One night | Two nights | Four nights | Eight nights | 95% interval at the end |
|---|---:|---:|---:|---:|---:|---:|
| Zero learning | 50.0% | 49.9% | 48.8% | 47.6% | 46.5% | 45.5–47.6% |
| Scrambled prediction | 50.0% | 49.9% | 49.0% | 47.9% | 46.8% | 46.4–47.3% |
| Zero learning, only the latest release | 50.0% | 50.0% | 48.9% | 47.7% | 46.1% | 45.1–46.9% |

The primary normalized difference was −.0693 (−.0898 to −.0486). Cycling the six predicted visual coordinates by one in the competing lineage kept the length of each prediction but changed where it pointed. Even against this control, the ordinary learner lost ground. Shortening the chemical history to one tick gave no clear improvement in the learning advantage. All conditions reproduced the same first-day counts before the link could affect movement.

In the primary comparison each learning lineage averaged 2,560 resident ticks and 7.71 births per world. Its competitor averaged 2,939 ticks and 9.10 births. At the last census, only the learning type remained in 23.8% of worlds, only the other type in 35.3%, both in 18.2% and neither in 22.7%.

**Does the same result hold without a rival type?** With only learners, worlds averaged 5,257 resident ticks. With no links they averaged 5,775. Extinction rose from 20.0% to 27.8% with learning, a difference of 7.8 percentage points (+5.4 to +10.6). These are separate populations using the same environmental schedules.

## What did the link change?

At dusk we copied each learner's inputs and erased its 54 synapses for one decision. The active population continued unchanged. Across 49,871 such decisions, the mean share of cases in which the most likely action changed was 30.8% (28.3–33.1%). The mean total variation between the two action distributions was .322. Erasing a zero map had exactly zero effect.

| Per 1,000 decisions at night in mixed populations | Learner | No link | Difference and 95% interval |
|---|---:|---:|---:|
| Active moves | 450.19 | 276.91 | +173.28 [+161.31, +188.30] |
| Gains | 18.75 | 18.63 | +.12 [−.46, +.71] |
| Injuries | 17.91 | 18.35 | −.44 [−.93, +.11] |

At .016 per move the extra steps cost about 2.77 energy units per 1,000 decisions. Injuries affect health separately. The lineages also encountered different states as they lived. In a [follow-up with new worlds](night-cost.md), making movement free for everyone after dark raised the learners' share from 46.66% to 50.58%. Separate tests changed the probability of moving and the choice of direction.

## Test recognition with one material at a time

We ran a fresh set of worlds for one day, with every resident capable of learning. At the first dusk we copied all 8,298 living bodies across the seven follow-up controllers. For each copy we presented the same isolated approach with each of the four materials in turn. The source was close enough to touch a resting body. Some movements could avoid it. We used four chemical frames from the artificial approach and kept the real body state, pending feedback and earlier neural activity. The test did not teach the body anything.

**The predicted spectrum was closest to the correct material 46.7% of the time**, against 25% for a tie across four materials. Correct identity and correct recall of the effect are different outcomes. The next table scores the sign of the recalled effect, giving half credit for a tie. It also uses the nine action probabilities and exact contact geometry to compute expected contact. Each row uses the same bodies and scenes.

| Change in the copy | Correct sign | Contact with helpful material | Contact with harmful material | Expected net |
|---|---:|---:|---:|---:|
| Own link and records | 53.95% | 84.4% | 77.8% | +.0283 |
| Erase link | 50.00% | 99.6% | 99.6% | −.0001 |
| Scramble prediction | 50.18% | 98.5% | 98.5% | −.0002 |
| Supply exact visual query | 58.92% | 96.1% | 86.0% | +.0480 |
| Supply all four correct records | 65.11% | 89.9% | 78.2% | +.0542 |
| Supply both | 100% | 100.0% | 22.6% | +.3752 |

The last three rows use privileged information only in this diagnostic. Supplying the true visual query improved recall by 4.98 percentage points (+4.62 to +5.33). Supplying a complete set of four records added 11.16 points (+10.63 to +11.77). These effects interact. Adding them would understate what changed when both were supplied.

Expected net gives equal weight to two helpful and two harmful materials and subtracts the movement cost. That single-step score rewards avoided injury. The living population has a health reserve, healing, continued motion and competition for a changing stock. A successful choice in this probe does not establish a survival benefit.

## Missing experience or mistaken records?

After seeing the perfect-library result, we replayed each life and reconstructed its contacts. The original record sequence, including any pending contact at dusk, matched the real private store exactly. We then replaced entries in copies of the store. The learned sensory map stayed fixed.

| Contents of the store | All materials | Previously touched | Never touched |
|---|---:|---:|---:|
| Original pooled scenes | 53.95% | 78.9% | 37.1% |
| Same writes, texture measured at the skin | 54.62% | 80.0% | 37.5% |
| One exact record per material touched | 54.79% | 80.3% | 37.6% |
| One exact record per material in the world | 65.11% | 66.2% | 64.4% |

Replacing the scene at each write with the idealized texture measured at touch added .67 percentage points (+.50 to +.89). The skin receives a mixture if two contacts happen together. Adding one perfect record for each **unexperienced** material to the distinct encountered records added 10.32 points (+9.90 to +10.82). Adding records also reduced accuracy on familiar materials. Additional entries can compete when addressing is imprecise.

Of the 8,298 bodies, 1,307 had never touched a material and only 265 had encountered all four. Exposure depends on behavior and survival. The tests include the world's whole catalog, including materials a particular organism may never have seen nearby. Each world has exactly two positive and two negative effects. The results on unfamiliar materials cannot be interpreted as independent guesses about unconstrained outcomes.

## Every motor

Values are the share of time lived against each competitor and the percent correct in the separate recall probe. The first motor was used for development. Intervals above come from 32,768 matched resamples of the other seven motors. They describe uncertainty across these fits, with no claim of simultaneous coverage across endpoints.

| Motor | Zero learning | Scrambled | Brief trail | Recall, all | Touched | Untouched |
|---|---:|---:|---:|---:|---:|---:|
| 167011 | 47.90 | 49.46 | 46.89 | 53.5 | 77.3 | 36.3 |
| 167017 | 47.71 | 47.09 | 45.72 | 54.4 | 79.1 | 38.1 |
| 167029 | 48.46 | 47.39 | 47.84 | 54.3 | 79.1 | 37.0 |
| 167037 | 45.42 | 46.29 | 43.78 | 53.2 | 78.3 | 36.5 |
| 167049 | 48.07 | 46.89 | 47.02 | 54.0 | 78.9 | 37.0 |
| 167061 | 44.49 | 46.07 | 45.31 | 53.5 | 78.8 | 36.6 |
| 167071 | 45.74 | 47.80 | 46.14 | 53.8 | 78.6 | 37.3 |
| 167079 | 45.85 | 46.09 | 46.58 | 54.5 | 79.7 | 37.5 |

## Reproduce

Install the [framework](../README.md#reproduce). The CPU audits check the saved measurements, training provenance, paired conditions, energy and population counts, probe controls, contact histories and estimates. The largest absolute energy discrepancy for a lineage was below .000004.

```bash
python -m unittest tests.test_daylight tests.test_daylight_probe
python -m alife.experiments.daylight --out results/daylight --audit
python -m alife.experiments.daylight_probe --out results/daylight/probe --audit
python -m alife.experiments.daylight_records --source results/daylight/probe --out results/daylight/contacts --audit
```

For fresh runs the following commands use the archived visual motors. Run all three on the same backend. The contact reconstruction requires the exact original worlds. The recorded simulations used PyTorch 2.7.1 on CUDA. CPU runs have different random streams.

```bash
python -m alife.experiments.daylight --device cuda
python -m alife.experiments.daylight_probe --device cuda
python -m alife.experiments.daylight_records --device cuda
python -m pip install -r requirements-figures.txt
python -m tools.plot_daylight --root runs/daylight
```

Add `--reproduce` to either of the first two simulation commands to replay against existing output. [The population code](../alife/experiments/daylight.py) keeps all mortality and reproduction checks in the main run. [The recognition probe](../alife/experiments/daylight_probe.py) and [coverage diagnostic](../alife/experiments/daylight_records.py) are separate.

---

**Related experiment** · [Can an animal learn when to trust its nose?](arbitration.md)
