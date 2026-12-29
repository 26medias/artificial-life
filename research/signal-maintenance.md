# Who keeps the ability to emit?

[Artificial Life](../README.md) · [Study 15 in the research log](README.md#15--who-keeps-paying-to-leave-a-scent) · [Glossary of evolution](../GLOSSARY.md#evolution)

> Releasing a chemical trace costs the sender energy. A neighbor can benefit without paying. We let newborns inherit the ability to release a trace, then change how often neighbors are related.

An organism that could release a trace often helped its neighbor. With independent parent draws, paying for release reduced the frequency of the ability by **8.09 percentage points** relative to free release. Placing two offspring of the same parent together in just one in ten draws changed the outcome. After 384 generations, 96.2% of the population could still emit, up from 50% at the start.

![Fraction able to release over time and at generation 384, by price and parent placement](../results/maintenance/selection.png)

## What changed across generations?

In the [learning experiment](signaling-design.md) two identical controllers optimized a shared return. Here we took **all eight** fitted networks from one condition, one cell apart with a price of .008 per unit. The first fit informed the [design](signal-maintenance-design.md). We froze each network and varied a single inherited trait. A carrier can release a chemical. A noncarrier can still smell, think, attempt release and consume. Each new generation starts with fresh bodies and no memories or chemicals.

Everyone begins with three units of energy. The initial contact, final intake and emissions determine each individual's own reproductive weight. Every population has 512 individuals. The next pair consists of two independent draws from the parent pool unless a placement draw forces the two to have the same parent. Independent draws can also coincide. No body can sense parentage.

### What does an emission buy?

In 8,192 paired worlds per fit, the initial contact revealed which of two materials helped. The exposed body chose the beneficial material on over 99.9% of trials in **each** of the four combinations of release abilities. The other body had no contact of its own before the decision.

| Who could emit? | Neighbor chose correctly | Mean units emitted by exposed body | Mean units emitted by neighbor |
|---|---:|---:|---:|
| Neither | 50.00% | 0 | 0 |
| Neighbor only | 50.00% | 0 | 0.136 |
| Exposed body only | 99.98% | 0.989 | 0 |
| Both | 99.98% | 0.986 | 0.239 |

This asymmetry matters. A noncarrier paired with a carrier could still use the information and avoid paying for its own releases. In the individual account calculation at 50% carriers and independent placement, all eight policies gave a carrier less expected energy, averaging −.00459 units. At .10 forced pairing the average difference was +.04536. Now a carrier was more likely to be next to someone who could inform it. With chemical transmission blocked, this increase disappeared.

## Measuring demographic uncertainty

We drew complete joint histories from the paired worlds, with replacement. This preserves the dependence between the two individuals' actions and costs. Each fit has a finite bank of experiences. Reuse is appropriate here because the pair and field reset after one interaction. A persistent habitat would require a different calculation.

The initial 128 populations per fit shared demographic draws across fits. With equal parental weights and independent draws the final mean was .539, despite an expectation of .5. Repeating the same draws across eight controllers does little to resolve that discrepancy. We ran [a separate replication](signal-maintenance-design.md#replication-of-the-parent-lottery) using eight new blocks of 128 populations per fit. We kept the experience banks fixed.

| Fraction able to emit at generation 384 | Independent parent draws | 10% forced same parent |
|---|---:|---:|
| Trained price .008 | .413 | .962 |
| Free | .494 | .974 |
| Equal reproductive weights | .510 | .510 |

At the trained price, the increase due to placement was .549, with a descriptive 95% interval of [.529, .569]. The eight separate fit averages ranged from .531 to .567 for this difference. Under independent placement the difference between paid and free was −.081 [−.088, −.074] and the difference between paid and equal weights was −.097 [−.110, −.084]. Intervals resample the 1,024 paired population indices after averaging fits at each index. They describe demographic variation conditional on these controllers and their history banks. They cannot quantify how other controllers might learn.

### The first experiment covered a wider range

| Price or control | Independent | 1% same parent | 10% | 100% |
|---|---:|---:|---:|---:|
| Free | .537 | .633 | .984 | 1.000 |
| .008 | .459 | .558 | .976 | 1.000 |
| .08 | .039 | .057 | .565 | 1.000 |
| .008, transmission blocked | .473 | .478 | .463 | .530 |
| Equal weights | .539 | .538 | .527 | .556 |

At ten times the price and 10% forced pairing, final means ranged from .327 to .745 across controllers. Variation in release counts matters when the benefit and cost nearly cancel. At the trained price and 1% forced pairing the large-population calculation favored carriers in only five of eight fits. We cannot infer a universal threshold. All averages include populations where the trait disappeared or reached fixation.

The result concerns the maintenance of an ability in already trained brains. No new synapses evolved here. There was no mutation, changing population size, mating preference or inference of relatedness. In a [separate experiment](origin.md) we let the neural circuits themselves evolve from random founders.

## Reproduce

From the repository root with the [project dependencies](../README.md) installed, the following commands use the [published weights](../results/signaling/policies/), recompute the histories and draw the figure.

```sh
python -m alife.experiments.maintenance --out runs/maintenance
python -m alife.experiments.lottery --root runs/maintenance --out runs/maintenance/replication
python -m tools.plot_maintenance --root runs/maintenance
```

To verify the [initial data](../results/maintenance/) and [new blocks](../results/maintenance/replication/) without rerunning selection, use these commands.

```sh
python -m alife.experiments.maintenance --audit --out results/maintenance
python -m alife.experiments.lottery --audit --out results/maintenance/replication
```

The first audit reconstructs the mean-field trajectories and every generation's census from the compressed histories. The second recalculates contrasts and resampling intervals from the stored counts every 64 generations. [Tests](../tests/test_signal_maintenance.py) compare sampled histories with direct simulation.

---

**Related experiment** · [Can a useful scent evolve without a lesson in signaling?](origin.md)
