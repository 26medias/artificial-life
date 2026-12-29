# A body can remember through its surroundings

[Artificial Life](../README.md) · [Study 17 in the research log](README.md#17--can-a-creature-use-its-own-scent-as-a-reminder) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory)

> Even in an empty world, a creature can change what it will smell next. To separate a memory in the brain from one in the surroundings we can give that creature the smells left by a different version of its own life.

After experience, a private neural state held much of what a body needed for the next decision. Its own chemical releases also mattered. In 48 populations held out for this intervention, exchanging the **last scent reading** between otherwise identical lives with opposite outcomes reduced the chance of beneficial intake from .846 to .731. Replaying the **entire scent history** from the other life reduced it to .404.

[Design](field-memory-design.md) · [Evolved populations](origin.md) · [Per-trial records](../results/field-memory/) · [Analysis code](../alife/experiments/field_memory.py)

![Consequences of changing activity, final concentration or the full chemical history](../results/field-memory/exchange.png)

## Keep the physical experience and swap its traces

These were the individuals [evolved in chemical isolation](origin.md) for 3,000 generations. During this study they could smell only themselves. The consequence of first contact varied at random between lives. At tick six the two alternatives appeared, long after the one tick of feedback had disappeared. No receptor could read the body's running energy balance. A different private activation or a different local concentration of the two tracers could still affect the decision.

We kept the genome, port orientations, initial surface and exposed body identical between twins. We changed which material had helped. The tests include every combination of these factors for all 128 final pairs in each population. The score is the exposed body's fraction of beneficial intakes. The first 16 populations motivated the intervention. We reserved the other 48 for this test.

| Intervention | First 16 | Held-out 48 |
|---|---:|---:|
| Intact | .857 | .846 |
| Exchange the eight activations before the last decision | .276 | .269 |
| Exchange the final scent reading | .724 | .731 |
| Exchange both | .143 | .154 |
| Zero the activations before the last decision | .605 | .541 |
| Zero the last scent reading | .825 | .778 |
| Replay the opposite scent history, preserving actual contact | .328 | .404 |
| Supply zero scent throughout | .559 | .600 |

Exchanging everything that differs reproduces the other twin's decision. As a result the paired success scores complement one another exactly. The two exchanges of one component are complements too. We check these identities at trial level. Erasing a component may place the controller in an unfamiliar state, so exchanging it and setting it to zero answer different questions.

The average loss from a full replay was .442, compared with .115 from a single reading. It was larger in 42 of 48 populations. A body's own local field can therefore help shape what it later remembers internally. The replay fixes **every** reading even if an intervened individual changes what it emits. [Exchanging actual deposits once and resuming normal interaction](persistence.md) tests whether deposits have to persist for this effect.

## Different populations found different solutions

Two populations lost more from exchanging the final scent than from exchanging neural activity. The graph shows three extremes, chosen after measuring all 48. These illustrate variation and cannot estimate its prevalence.

- **101051, population 3** scored .918. Exchanging the last scent reduced it to .149. Exchanging only the private activation left .851.
- **101027, population 4** scored .930. It still scored .949 when the last scent was wrong. Substituting every scent reduced it to .072. Changing only the private activation gave .051. The earlier chemical experience was important even though the terminal reading alone had almost no adverse effect.
- **101021, population 2** scored .986. Exchanging only the neural state brought it to .015. Exchanging only the final reading left .985.

We have yet to test whether the same mechanisms transfer to a moving body with dispersed receptors. These comparisons address information carried by the field in a world with fixed positions, timing and no competing external deposits. They do not show that the bodies intend to write or retrieve a record.

## Reproduce the private memory tests

```bash
python -m alife.experiments.field_memory --root results/origin/policies
python -m alife.experiments.field_memory --audit --out results/field-memory
python -m unittest tests.test_field_memory
python -m tools.plot_field_memory
```

The first command replays all interventions from the archived genotypes. The second reconstructs the measurements from one byte of binary outcomes per trial, indexed by population, environment and pair. [The summary](../results/field-memory/summary.json) lists the bit order and all population averages. The plot requires NumPy and Matplotlib.

[Experimental design for switching sensory access across generations](field-memory-design.md#change-the-paths-available-during-evolution)

## Does a private trace become useful to a neighbor?

In a second experiment we changed which pathways worked **during evolution**. The [design](field-memory-design.md) crossed two parent arrangements with four sensory conditions. All 512 fresh populations retained the same input dimensions, initial genomes within an index, energy costs, mutation process and lottery. The receptor received only the summed concentration that reached its location. No channel identified the source.

When neither partner had ever smelled the other, the history of self-sensing made a difference. After opening both pathways, a previously unexposed neighbor gained **15.63 percentage points** on average if its population had evolved with access to its own scent, compared with neither path. The difference was positive at 62 of 64 matched indices. The 95% percentile interval was 13.11 to 18.21 points. Each index averages the differences within the two parent arrangements. We resampled these 64 values, preserving the common draws.

![Neighbor intake under newly opened pathways, matched changes and performance by the exposed individual at home](../results/channels/pathways.png)

| Parent arrangement | Paths during evolution | Exposed at home | Neighbor at home | Exposed with both paths | Neighbor with both paths |
|---|---|---:|---:|---:|---:|
| Independent | Neither | .784 | .500 | .583 | .504 |
| Independent | Own only | .908 | .500 | .808 | .694 |
| Independent | Other only | .730 | .576 | .684 | .560 |
| Independent | Both | .845 | .740 | .845 | .740 |
| Siblings | Neither | .764 | .500 | .583 | .505 |
| Siblings | Own only | .833 | .500 | .710 | .628 |
| Siblings | Other only | .845 | .819 | .716 | .678 |
| Siblings | Both | .869 | .823 | .869 | .823 |

At home, a population receives only the paths that were available during selection. The last two columns let both individuals sense all local deposits. All cells are means across 64 populations. The [population-level estimates and comparisons](../results/channels/evaluation/summary.json) preserve the dispersion behind them.

### A cue can help one body and disrupt the other

After own-only evolution, opening both paths reduced success for the exposed individual. It also let an unexposed partner benefit from the first individual's trace. Silencing only that unexposed body raised its own success still further, from .694 to .761 for independent draws and from .628 to .711 for siblings. One possible explanation is interference from its own emissions. These interventions change the other individual's behavior as well as the mixture at the receiver.

Swapping partners within the same population gave .695 and .623 in these two treatments. Swapping across populations gave .478 and .459. Increasing the distance from one cell to three brought performance down to .528 and .519. The useful cue was local and dependent on the partner. A trained sender with a fixed code was unnecessary.

### Another individual can also close a feedback loop

Among siblings evolved with **only the partner path**, the unexposed body scored .819 at home. The initially exposed body scored .845. Both bodies scored much lower when neither could receive a signal, .500 and .566 respectively. Something in the partner's emissions helped even the individual with firsthand information. The [directed exchange design](return-design.md) asks whether information about the outcome traveled out through the neighbor and back. A constant release that simply changes neural dynamics would be a different explanation.

The behavior arose under a particular model of fast asexual turnover with no overlapping generations. Independently sampled parents can have common ancestors. Differences between the parent treatments also reflect different effective numbers of parents. Neither treatment establishes an intention to inform.

### Reproduce the pathway comparison

```bash
python -m alife.experiments.evaluate_channels --audit --out results/channels/evaluation
python -m alife.experiments.evaluate_channels --root results/channels/policies --out runs/recheck-channels
python -m alife.experiments.channels --resume
python -m alife.experiments.evaluate_channels
python -m tools.plot_channels
```

The [512 final populations](../results/channels/policies/) contain 131,072 individual controllers. The [trial records](../results/channels/evaluation/) use the [same bit order and release codes](origin.md#reproduce) as the original selection study. The audit also checks that the original founder outcomes match across all treatments within a block.

---

**Related experiment** · [How long can a trace outside the body matter?](persistence.md)
