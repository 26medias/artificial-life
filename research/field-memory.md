# A body can remember through its surroundings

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

The average loss from a full replay was .442, compared with .115 from a single reading. It was larger in 42 of 48 populations. A body's own local field can therefore help shape what it later remembers internally. The replay fixes **every** reading even if an intervened individual changes what it emits. [Exchanging actual deposits once and resuming normal interaction](persistence-design.md) tests whether deposits have to persist for this effect.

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
