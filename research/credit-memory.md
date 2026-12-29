# How long does one sensation affect learning?

[Artificial Life](../README.md) · [Study 35 in the research log](README.md#35--does-a-sensation-matter-after-it-leaves-short-term-memory) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory)

> A creature can learn from a gain of energy by adjusting how it moves or how it pumps. Here a fleeting sensation can influence that decision through a longer-lasting internal signal, even when the sensation itself is gone.

A creature moves while trying to exchange energy. When its reserves change, it must decide which action to reinforce. A [trained regulator](credit-design.md) reads three recent sensory frames and four internal signals. **Changing one frame still altered the decision after that frame had left the input history.** Restoring the original concentrations removed the difference. Both effects are measurable on recorded lives.

In new worlds, imitating the regulator with a table of eight probabilities cost 13.3% of early net energy. A simpler rule based on touch and recent pump use came closer. These are different tests. Several aspects of the policy change when a table replaces the network. We cannot assign that 13.3% to memory alone.

[Design and predictions](credit-memory-design.md) · [Code](../alife/experiments/credit_memory.py) · [Results by fit](../results/credit-memory/summary.json)

![Effects of replacing one reading, one frame and the whole regulator](../results/credit-memory/memory.png)

## Follow one changed frame

Record 128 decisions by six individuals in each of 128 new worlds. For every eligible time and body, substitute the sensory frame of the same slot in the next world at that time. Keep the original history and replay all subsequent frames unchanged. Each substitution is a separate experiment. There are 85,248 origins per fit. Measure the absolute change in the proposed probability of reinforcing the pump instead of the movement policy.

Both networks have three input frames and a recurrent connection. In the leaky network, secretion changes four bounded concentrations with explicit retention and inhibition. In the direct network, the four outputs become the next recurrent inputs immediately. Both use the same parameter count. Values below average over eight separately trained networks in each condition and are in percentage points.

| Decisions since replacement | 0 | 1 | 2 | 3 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Leaky | 8.70 | 12.39 | 4.66 | 1.846 | .846 | .180 | .055 |
| Direct | 10.86 | 11.26 | .103 | .0016 | <.001 | <.001 | <.001 |

The largest mean effect came one decision later for both systems. At lag 3, the input window again contains only original frames. Restoring the four concentrations just before this update gave **zero** maximum proposal error at lags 3 through 16 in all 16 fits. A [generic replay tool](../alife/analysis/impulses.py) runs this test. The downstream learner and physical movement stay outside the replay.

Which parts of the frame mattered at the moment of replacement? Substituting surface presence and proximity changed the leaky proposal by 4.38 points, touch by 2.18, relative motion by 1.94 and stock by 1.93. The direct proposal changed by 9.88 points for touch and less than half a point for each other input group. Each model was measured along its own trajectories. Individual substitutions can break correlations between sensations. They measure sensitivity under a specified intervention.

## Let the creatures move again

For each leaky fit, make a small imitation. Record the mean proposed probability for each combination of three readings. Does any receptor indicate touch now? Did the pump act at the previous decision? Did energy increase? Every combination occurred at least 462 times per fit. Test the imitation on new trajectories of the original regulator. Its mean absolute error was 16.87 percentage points. The deterministic rule based on touch alone had 19.35 points of error.

Now let six copies of each alternative interact and keep learning. They all start with empty private weights. They may change their path, the available resources and one another's experience. We show net energy per tick multiplied by 1,000. Inertia .55 retains 55% of previous velocity each tick. The networks were trained without inertia.

| Rule | First 128 | All 256 | With inertia, first 128 | With inertia, all 256 |
|---|---:|---:|---:|---:|
| Leaky | 4.570 | 6.295 | −.162 | 1.355 |
| Direct | 4.403 | 5.801 | −.459 | .923 |
| Pump on touch | 3.942 | 5.321 | −.761 | .554 |
| Pump on touch after use | 4.330 | 5.792 | −.012 | 1.301 |
| Table | 3.961 | 5.701 | −.594 | .932 |
| More likely entry in table | 3.984 | 5.347 | −.741 | .549 |

The two touch rules choose which block to **reinforce**. Neither controls the pump itself. The table keeps the stochastic update. Taking the more likely entry removes that randomness.

The primary change from replacing leaky regulation with the table was **−.609** per tick in these units, with a paired 95% interval of **[−.808, −.420]**. All eight fits lost ground. The change for the direct network was −.167 [−.369, +.013]. With inertia, the touch-and-use rule beat six of eight leaky fits early, a mean change of +.150 [−.006, +.289]. A carefully chosen short rule remains a serious competitor.

These are descriptive intervals over 32,768 paired resamples of training indices, conditional on the 256 evaluation worlds. The smaller test here uses a different seed and CPU trajectories. All lives were funded. The experiment supplies the two choices of action, their private update rule and the constraint of reinforcing one at a time. Shared regulation was trained offline. No individuals reproduced. There is no evidence here for a named emotion or a general need for these specific dynamics.

## Reproduce

From the repository root, use the [16 archived controllers](../results/credit/policies/) with the CPU installation in the [framework guide](../FRAMEWORK.md).

```bash
python -m alife.experiments.credit_memory --out runs/credit-memory
python -m alife.experiments.credit_memory --out results/credit-memory --audit
python -m tools.plot_credit_memory --root runs/credit-memory
```

The first command repeats all interventions. The audit validates the training references, measurement ranges and controls in the archived files and rebuilds the summary. Plotting also requires Matplotlib and NumPy. The [test suite](../tests/test_credit_memory.py) checks alignment, repeated direct interventions and the simple comparators.

---

**Related experiment** · [Which lesson should a creature learn from a good meal?](credit.md)
