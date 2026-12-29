# Does seeing other bodies during learning help a lineage compete?

[Artificial Life](../README.md) · [Study 56 in the research log](README.md#56--does-training-with-visible-neighbors-help-in-a-crowd) · [Glossary of evolution](../GLOSSARY.md#evolution)

> Neighbors can be moving shapes or dark gaps that block the view. We can train brains in either kind of crowd and then let families compete. An advantage could come from being used to the view at test.

**The specific advantage of seeing neighbors was uncertain.** In mixed populations, lineages trained with visible neighbors accounted for **52.3% of time lived** against lineages trained with neighbors that blocked light. Four of seven follow-up pairs favored visible training and three favored dark training. The interval included an even split.

The clearer result concerned training in a population. Against its earlier version trained only in isolation, the community-trained policy took **58.7% of time lived** and won in all seven follow-up pairs. The later policy received extra training. This comparison cannot separate the additional practice from the change of environment.

[Protocol and pilots](residents-design.md) · [Learning in a population](../FRAMEWORK.md#learn-from-a-population-as-it-lives) · [Fitted policies](../results/residents/policies/) · [Competition estimates](../results/residents/evaluation/summary.json) · [Training and label checks](../results/residents/evaluation/checks.json)

![Return through training, the movement of seven fresh actors and the share of time lived by four competing pairs of policies](../results/residents/evaluation/residents.png)

## Training in a living population

There are eight founders, space for sixteen residents and forty drifting surface slots. Bodies see a local image of six spectral bands on 64 rays. Other bodies can obscure surfaces. Contact changes energy and health. Residents can reproduce, starve, die of injury or age out. They have no direct readout of a neighbor's identity, position, energy or action. The [habitat and life cycle](competition-design.md) also determine the cost of locomotion and the energy transferred at birth.

For each starting eye, we trained four motors inside these populations for 500 updates. Each update used 12 new worlds of 96 ticks. Three motors started from the same [previously trained actor](escape.md). One started with its original random motor weights. All four kept the fitted image encoder fixed.

| Name | What reaches a ray that meets a resident first | Movement training before the population |
|---|---|---|
| Visible | Six bands of reflected light | 1,000 updates alone |
| Dark | Six zeros, with the resident still blocking the ray | Same |
| Transparent | The measurement from beyond the resident | Same |
| Fresh | Same optics as visible | None |
| Isolated | Ordinary optics at evaluation | Only the 1,000 earlier updates |

A motor learned from gains minus injuries and movement costs. Two secretions were trained to report recent outcomes. Neither social proximity nor births provided a reward. We stopped action credit at death so that a newborn could not affect the previous occupant's training target. In the last 25 updates, the following averages include all seven follow-up fits.

| Training | Gain per 1,000 decisions | Injury per 1,000 | Active movements | Net per 1,000 | Occupied slots | Births per world | Deaths per world |
|---|---:|---:|---:|---:|---:|---:|---:|
| Visible | 24.99 | 18.21 | 26.9% | +2.49 | 61.9% | 4.54 | .0019 |
| Dark | 25.04 | 17.98 | 25.6% | +2.98 | 62.2% | 4.66 | .0019 |
| Transparent | 25.06 | 18.46 | 23.8% | +2.79 | 62.4% | 4.75 | .0010 |
| Fresh | 24.03 | 18.79 | 21.8% | +1.75 | 61.0% | 4.26 | .0033 |

Very few residents died within the short training windows. Death and replacement were common during the longer competition. Fresh policies nearly stopped moving early in training. By the last window six moved on at least 10% of decisions, while one moved on only .61%. We kept the last weights for every run.

## Competition

Freeze the trained motors and let offspring inherit their parent's controller. Each child starts with empty private memory. Give every resident ordinary visible optics. For each fit and opponent, start 128 new worlds with four founders per lineage and repeat with their initial assignments exchanged. Follow each for 1,000 ticks. A resident alive for one tick contributes one unit of time to its lineage. Extinct populations remain in the calculation.

| Opponent of the visible-trained lineage | Share of time lived | 95% interval | Positive pairs | Mean births, visible vs opponent |
|---|---:|---:|---:|---:|
| Dark | 52.26% | 49.52–55.22% | 4/7 | 16.84 vs 14.64 |
| Transparent | 53.28% | 48.77–58.56% | 5/7 | 17.60 vs 14.27 |
| Fresh | 57.22% | 50.75–64.18% | 6/7 | 18.77 vs 12.25 |
| Isolated | 58.74% | 56.79–60.58% | 7/7 | 20.00 vs 11.62 |

The planned primary statistic is the difference in time lived divided by the total within a world, then averaged over assignments, worlds and fits. Its value against dark training was +.045 (−.010 to +.104). The table converts each value to a share by adding one and dividing by two. These shares weight worlds equally. The 95% intervals use 32,768 matched resamples of seven starting actors, keeping all conditions and worlds within a fit together.

The isolated comparison grew over time. The normalized advantage was +.011 at 125 ticks, +.028 at 250, +.087 at 500 and +.175 at 1,000. At the last count, only the visible-trained lineage remained in 45.6% of worlds, only the isolated lineage in 18.6%, both in 28.1% and neither in 7.6%.

## What if every resident uses the same policy?

The next table gives means per world over 1,000 ticks with ordinary optics. The competition outcome need not predict the productivity of a population using only that policy.

| Actor | Time lived | Births | Deaths | Active moves | Gains | Injuries | Extinct |
|---|---:|---:|---:|---:|---:|---:|---:|
| Visible | 8,780 | 31.62 | 32.72 | 3,039 | 186.68 | 126.30 | 7.9% |
| Dark | 8,652 | 30.80 | 32.16 | 2,612 | 178.42 | 124.73 | 9.7% |
| Transparent | 8,556 | 30.26 | 31.78 | 2,363 | 172.86 | 122.45 | 9.5% |
| Fresh | 7,943 | 27.36 | 29.97 | 2,498 | 161.03 | 116.74 | 18.6% |
| Isolated | 8,413 | 29.16 | 31.41 | 2,167 | 168.17 | 136.29 | 9.8% |

The difference in time lived between populations using visible training and those using only the isolated motor was +367 (−127 to +817). The competitive advantage does not establish a corresponding population benefit.

When residents blocked light, the visible-trained policy produced 8,621 resident ticks and the dark-trained one 8,900. With transparent residents those totals were 8,361 for the visible-trained policy and 8,772 for the transparent-trained one. Removing visible neighbors by making them transparent cost the visible-trained policy 419 ticks (+97 to +729). This changes occlusion too. The experiment cannot establish recognition of peers, flocking or cooperation.

### Did the labels themselves create an advantage?

In single-policy worlds both lineages share a controller. The normalized label advantages ranged from +.011 to +.021. The interval over seven fits for the fresh policy alone narrowly excluded zero. We followed this up by conditioning on the two founder sets in each of the 896 worlds and randomly exchanging their names. The [check](../alife/experiments/check_residents.py) uses one random orientation per world across all five policies.

In 65,536 relabelings, 43.1% yielded an absolute gap at least as large somewhere among the five controls. That imbalance is plausible under random assignment. The main mixed comparisons already repeat the simulation with the assignments exchanged. All 136 archived evaluations passed the lineage, birth, death and energy checks. The largest absolute lineage energy discrepancy was below .000005.

## Every training pair

Positive values favor the visible-trained motor. The first starting actor was used in development and is reported separately from the estimates above.

| Seed | Against dark | Transparent | Fresh | Isolated |
|---|---:|---:|---:|---:|
| 164011, pilot source | +.071 | −.110 | +.007 | +.323 |
| 164017 | +.052 | +.308 | +.384 | +.236 |
| 164029 | −.017 | +.035 | −.102 | +.096 |
| 164037 | +.115 | +.005 | +.049 | +.121 |
| 164049 | +.182 | +.215 | +.169 | +.217 |
| 164061 | −.043 | −.065 | +.057 | +.224 |
| 164071 | −.037 | +.033 | +.438 | +.192 |
| 164079 | +.064 | −.071 | +.016 | +.137 |

All competitors saw other bodies during evaluation. That could favor the controller trained with the same optics. A [follow-up](specialization.md) repeated population training three times per starting actor and tested both optical conditions. All 21 follow-up pairs shifted in favor of the visible-trained lineage when the test changed from dark to visible neighbors. The original runs remain separate.

## Reproduce

Use the [CPU setup](../README.md#reproduce) to validate every final checkpoint, reconstruct the estimates, check the neutral labels and render the figure.

```bash
python -m alife.experiments.residents --out results/residents/policies --audit
python -m alife.experiments.evaluate_residents --root results/residents/policies --out results/residents/evaluation --audit
python -m alife.experiments.check_residents --audit
python -m tools.plot_residents
python -m unittest tests.test_residents tests.test_evaluate_residents
```

With CUDA available, the following commands train and evaluate a new set in `runs/`. The audit above validates stored evidence. Training again can yield numerical differences.

```bash
python -m alife.experiments.residents --device cuda --graph --resume
python -m alife.experiments.evaluate_residents --device cuda --resume
```

---

**Related experiment** · [Can animals form an apparent flock without ever meeting?](neighbors.md)
