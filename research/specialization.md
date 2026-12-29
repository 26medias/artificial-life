# Does a lineage benefit from training with the same optics it will use?

[Artificial Life](../README.md) · [Study 56 in the research log](README.md#56--does-training-with-visible-neighbors-help-in-a-crowd) · [Glossary of evolution](../GLOSSARY.md#evolution)

> Neighbors can be moving shapes or dark gaps that block the view. We can train brains in either kind of crowd and then let families compete. An advantage could come from being used to the view at test.

**All 21 follow-up pairs shifted in the predicted direction.** With visible neighbors, the lineage trained to see them took 53.80% of time lived. With neighbors that blocked light but reflected none, the same lineage took 48.47%. The shift averaged **5.33 percentage points** (95% interval 4.10 to 6.60). The effect grew over the course of a competition.

[Original study](residents.md) · [Follow-up design](specialization-design.md) · [Training histories](../results/specialization/policies/) · [Competition measurements](../results/specialization/evaluation/) · [Estimates](../results/specialization/evaluation/summary.json)

![Visible-trained lineages gain share across seven starting brains and three training histories per brain when residents reflect light](../results/specialization/specialization.png)

## Why repeat the competition?

In the [first experiment](residents.md), all residents could see each other during evaluation. Four of seven comparisons favored visible training. Every lineage trained to see neighbors also had a familiar view at test. To distinguish training with visible surfaces from training under familiar conditions, we gave the same competitors **both kinds of test**.

We started from the same eight fitted eyes and actors as before. Each got three fresh training histories. Within each history, copies trained for 500 updates in matched worlds with one optical difference. In the visible condition each body reflected light across six bands. In the dark condition, rays hitting another body returned zero in every band. Either body blocked light coming from behind it. Both populations could still see other materials. We kept the last controller of all 48 runs.

Every competition started with four founders of each lineage. Children inherited a fixed controller and started with empty private memory. Residents shared resources, could reproduce and could die. Both lineages experienced the same test optics, even when their training histories differed. We ran each pair in 128 fresh worlds, exchanged founding positions, and tested both optical conditions from the same starts. This gave 12,288 runs of 1,000 steps. The training process did not reward group movement, births or the share of time lived.

## How large was the change?

Each individual contributes one unit of time per decision while alive. Let V and D be the totals accumulated by the two lineages within one world. The planned measure was (V − D) / (V + D). We averaged over both assignments, worlds and three training histories per starting actor. The table also gives the share V / (V + D) for ease of interpretation.

| Test | Normalized advantage | Visible-trained share | 95% interval for share |
|---|---:|---:|---:|
| Visible peers | +.0760 | 53.80% | 52.58–55.03% |
| Dark peers | −.0306 | 48.47% | 47.04–49.86% |
| Equal weight on each test | +.0227 | 51.13% | 49.91–52.24% |

The planned difference between the first two rows was **+.1066** on the normalized scale (+.0819 to +.1321). The corresponding shift in share grew from 0.16 points after 125 decisions to 0.70 after 250, 2.46 after 500 and 5.33 after 1,000.

| Starting actor | Visible test | Dark test | Mean shift, points | Round 1 | Round 2 | Round 3 |
|---|---:|---:|---:|---:|---:|---:|
| 164011, development | 50.54% | 50.37% | +0.17 | +0.17 | +1.50 | −1.17 |
| 164017 | 56.74% | 49.67% | +7.06 | +3.35 | +6.86 | +10.98 |
| 164029 | 54.58% | 46.42% | +8.16 | +3.72 | +19.19 | +1.58 |
| 164037 | 54.32% | 51.23% | +3.10 | +3.60 | +4.52 | +1.17 |
| 164049 | 53.67% | 48.53% | +5.15 | +6.19 | +2.78 | +6.48 |
| 164061 | 52.74% | 47.80% | +4.94 | +2.30 | +7.11 | +5.41 |
| 164071 | 50.93% | 45.44% | +5.49 | +4.58 | +5.51 | +6.38 |
| 164079 | 53.60% | 50.21% | +3.40 | +2.99 | +3.33 | +3.88 |

Intervals resample the seven starting actors after development 32,768 times, retaining all related fits and matched tests together. These are descriptive pointwise intervals. Rounds reuse starting weights. The 21 positive shifts show consistency over training histories, with considerable variation in magnitude. The original competitors are excluded from these estimates.

**A shift does not require a change of winner.** For actor 164037 the visible-trained family held over half the time in both tests. For 164071 it lost share on average across the two tests. Across all follow-up pairs it won 18 of 21 with visible peers and 10 of 21 with dark peers. Giving the two environments equal weight left an uncertain overall advantage.

This is specialization through training. The results cannot tell us whether a body identified another resident, learned to handle occlusion or simply moved differently when the contrast of an image changed. They also cannot establish cooperation or learning across generations.

## Reproduce

The CPU checks load the starting actors and every fitted checkpoint. They verify founder assignments, reconstruct the outcome from the population histories and repeat the paired estimates.

```bash
python -m alife.experiments.specialization --out results/specialization/policies --audit
python -m alife.experiments.evaluate_specialization --root results/specialization/policies --out results/specialization/evaluation --audit
python -m tools.plot_specialization
python -m unittest tests.test_specialization tests.test_evaluate_specialization
```

To train again on CUDA, use the commands below. The second command also accepts `--reproduce` in place of `--resume` to compare trajectories against an existing run on the same device.

```bash
python -m alife.experiments.specialization --device cuda --graph --resume
python -m alife.experiments.evaluate_specialization --device cuda --resume
```

---

**Related experiment** · [Can animals form an apparent flock without ever meeting?](neighbors.md)
