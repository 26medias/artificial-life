# Neighbors moved in the same direction while leaving space between them

[Artificial Life](../README.md) · [Study 42 in the research log](README.md#42--would-hunted-animals-stick-together-in-safety) · [Glossary of evolution](../GLOSSARY.md#evolution)

> Both the hunter and the fourteen smaller animals in this world steer by sight. We first select the hunter, then let groups of prey face it. To call a group a flock, we want to see it stay close, agree on a direction and travel that way for a while.

[Study design](hunt-design.md) · [Short reach replay](https://26medias.github.io/artificial-life/inspect.html?record=optics-short.json) · [Long reach replay](https://26medias.github.io/artificial-life/inspect.html?record=optics-long.json) · [Training](../results/hunt/policies/) · [Primary trials](../results/hunt/evaluation/) · [Contact sensitivity](../results/hunt/strict/)

**Peer vision prolonged survival against a learned pursuer. Close collective travel was almost absent after selection.** Against an opponent with a short visual range, the selected groups had .980 mean heading agreement in the absence of danger. The average nearest neighbor was .701 units away. The test for close spacing required less than .35.

![Agreement and spacing in the absence of danger, survival effects of masking and transfer to new pursuers](../results/hunt/evaluation/pursuit.png)

## How would they move without the pursuer?

The [earlier pursuer](coordination.md) was programmed to turn toward the nearest detectable body. Here every body steers from its own 24 optical rays. The larger body first evolved 40 steering weights against random groups. We then fixed those weights and separately selected two new groups of 14 for time alive. In one, every member could see its peers. In the other, peers obscured the scene as usual but returned blank readings. The larger body saw normally in both. The searches had no objective for spacing, heading, number of neighbors or choice of target.

We tested movement separately in the same square **without a pursuer**, preserving the census and removing a shared reason to flee. For each of the last 96 ticks of a 192-tick trial, three conditions had to coincide.

1. Heading agreement above .90, measured by the magnitude of the mean unit heading.
2. Mean nearest distance below .35, a little over two body diameters.
3. Sustained translation above .80, measured by the magnitude of the mean unit heading over all 14 bodies and the last 16 ticks.

| Controller | Agreement | Nearest distance | Fraction in largest group | Ticks meeting all three |
|---|---:|---:|---:|---:|
| Selected against short reach | .980 | .701 | .168 | 4 of 196,608 |
| Selected against long reach | .812 | .751 | .148 | 0 |
| Short reach, peer motions scrambled | .283 | .615 | .219 | 0 |
| Long reach, peer motions scrambled | .246 | .652 | .199 | 0 |
| Peers masked or straight motion | .233 | .538 | .313 | 0 |
| Initial distribution | .301 | .443 | .523 | 6,881 |
| Random ranks | .483 | .542 | .378 | 24,456 |

Each denominator is eight fits × 256 worlds × 96 measured ticks. Ticks within a world are strongly dependent. The group size measure connects neighbors closer than .65 and reports the share in the largest connected component. Neither selected group ever had 75% of its members connected during measurement. Without a pursuer or visible peers the optical controller requests zero turn, so both masked treatments have the same motion as straight propulsion with noise.

The overall result for **random ranks** came from one of the eight controllers. Fit 147097, produced by selecting candidates at random, met all three criteria on 99.51% of ticks. It also met the 75% connectivity criterion on 82.26%. It averaged 94.55 ticks alive against its short-range opponent, compared with 161.00 after survival selection. Against the long-range opponent the corresponding numbers were 70.96 and 158.48. This control establishes that the architecture can produce such movement without a fitness advantage. It does not isolate the effect of grouping on capture.

## Which observations helped survival?

The separate lethal test included the trained pursuer. We count one tick for each individual alive after the move. Contact can remove at most one body per tick, followed by six ticks of cooldown. The end column counts the fraction of bodies left after 192 ticks.

| Peer information | Short reach, ticks | Short reach, end | Long reach, ticks | Long reach, end |
|---|---:|---:|---:|---:|
| Normal | 160.08 | 74.2% | 156.90 | 65.4% |
| Independently trained with peers masked | 153.27 | 64.8% | 154.47 | 61.6% |
| Mask peers only during testing | 151.70 | 64.9% | 147.27 | 54.3% |
| Scramble peer motion only during testing | 150.83 | 63.2% | 155.20 | 63.2% |
| Random ranks | 106.64 | 26.2% | 95.76 | 15.1% |
| Initial distribution | 99.17 | 19.2% | 85.97 | 8.3% |
| Straight with noise | 98.77 | 18.6% | 85.27 | 4.7% |

With vision, relative to independent training with peers masked, survival increased by **6.81 ticks** for short reach (paired 95% interval 5.96 to 7.65) and **2.43 ticks** for long reach (.94 to 3.68). Masking peers only at test time cost 8.38 and 9.63 ticks respectively. A group trained from the start without those signals could compensate. Disturbing the apparent direction of peer motion cost 9.25 and 1.71 ticks. This points to a stronger dependence on peer motion against the short-range opponent. It also changes future positions and encounters.

| Fit seed | Short agreement | Short distance | Short advantage | Long agreement | Long distance | Long advantage |
|---|---:|---:|---:|---:|---:|---:|
| 147011 | .988 | .641 | +6.94 | .967 | .790 | +4.93 |
| 147023 | .981 | .660 | +7.87 | .938 | .804 | +1.54 |
| 147031 | .986 | .697 | +7.86 | .945 | .806 | +2.59 |
| 147047 | .972 | .739 | +6.93 | .942 | .745 | +3.97 |
| 147053 | .983 | .754 | +5.67 | .901 | .740 | +1.91 |
| 147071 | .981 | .554 | +5.45 | .456 | .652 | +3.89 |
| 147083 | .979 | .783 | +5.03 | .809 | .784 | −2.09 |
| 147097 | .969 | .783 | +8.71 | .538 | .685 | +2.71 |

Advantages use the independently trained masked comparison. Against a different trained pursuer, the next in seed order, the advantages were 6.93 and 2.82 ticks. A pursuer moving straight with noise left little room for improvement. With that opponent the sighted groups averaged 187.26 and 187.23 ticks alive and the advantages fell to .48 and .22. Opponents are reused across transfer tests. The paired intervals in this report resample eight fit indices 32,768 times, holding the evaluation worlds fixed.

## Contact resolution and limits

With four collision corrections the random-rank controls still overlapped by more than 10% of a diameter on 2.18% of body observations. We therefore repeated the evaluation with twelve corrections and new starts. The corresponding overlap fell below .001%. In the one random-rank group with strong close travel, 99.00% of ticks still met the three criteria. In the two sighted treatments the counts were nine ticks and zero, with none meeting the additional connectivity condition. Advantages in lifetime were 7.24 ticks (6.46 to 7.99) and 1.83 ticks (.17 to 3.47).

The short-range result shows sustained movement with directional agreement and wide spacing. Other definitions of flocking may include it. The narrower test here asks for cohesion as well. This experiment uses group selection on identical policies, one frozen opponent per fit and fixed motor abilities. No individual adjusts its weights in a lifetime. Neither the advantage of vision nor the success of one clonal group establishes an individual selection pressure for alignment. An intervention preserving spacing while disturbing agreement would help separate the two.

## Reproduce

[Eye and steering](../alife/neural/steering.py) · [World](../alife/habitats/predation.py) · [Training loop](../alife/experiments/hunt.py) · [Tests and controls](../alife/experiments/evaluate_hunt.py) · [Inspect one turn](../FRAMEWORK.md#inspect-the-rays-that-affected-a-turn)

```bash
python -m alife.experiments.hunt --out results/hunt/policies --audit
python -m alife.experiments.evaluate_hunt --root results/hunt/policies --out results/hunt/evaluation --audit
python -m alife.experiments.evaluate_hunt --root results/hunt/policies --out results/hunt/strict --strict --audit
python -m tools.plot_hunt
```

The CPU audits verify settings, training histories, matched opponents and weights, rebuild joint conditions from the recorded tick flags and recalculate lifetimes and all estimates. The figure uses Matplotlib. To rerun simulations on an accelerator, use the commands below.

```bash
python -m alife.experiments.hunt --device cuda --graph
python -m alife.experiments.evaluate_hunt --device cuda
python -m alife.experiments.evaluate_hunt --device cuda --strict --out runs/hunt-strict
```

The [archived trials](../results/hunt/evaluation/summary.json) contain the results for every policy and comparison. The optional CUDA graph covers training only. CPU simulation is available without the device and graph options. Floating point differences can change trajectories after enough contacts.

---

**Related experiment** · [What makes a flock form?](pressures.md)
