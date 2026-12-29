# Who benefits from seeing other individuals?

[Artificial Life](../README.md) · [Study 18 in the research log](README.md#18--does-seeing-a-neighbor-help-if-it-cant-see-you) · [Glossary of evolution](../GLOSSARY.md#evolution)

> In a chase, one animal might survive at the expense of the rest. Each simulated animal here gets its own chance to reproduce. We can then change whether it sees the neighbors and whether they see one another.

[Design and follow-up](dispersal-design.md) · [Final genomes and selection histories](../results/dispersal/policies/) · [Movement and survival](../results/dispersal/evaluation/) · [Individual interventions](../results/dispersal/focal/)

**Individuals selected for their own time alive evolved coordinated movement.** In some populations, bodies traveled in the same direction while staying well apart. In others, they clustered with different headings. Who grew up together changed which pattern was common. Seeing peers could help one individual, help its companions, or cost time alive. The answer depended on the way they were attacked and which other bodies could see them.

![Each population's spacing and agreement, and the effect of peer vision on a whole group or an individual](../results/dispersal/competition.png)

## How relatives met

The [previous experiment](coordination.md) selected a shared controller for a whole group. Here each individual has its own 40 inherited neural parameters. A panoramic eye measures nearby surfaces through occluded rays. A reflection-symmetric network controls turning. Every body propels itself forward at a fixed speed with motor noise. The pursuing hazard is programmed to turn toward a nearby body. A direct strike captures the closest body in contact. Under interference, more bodies in the forward cone can make the strike fail.

A population contains 32 arenas of 14 bodies. After 128 ticks, every individual's chance to become a parent is proportional to its time alive. Draw 32 parents with replacement and give each 14 children with independent mutations. Either keep each litter in one arena or shuffle all 448 newborns across arenas. All bodies have the same optical appearance. The controller receives no kin identity, preferred distance, heading target or training signal about groups. There is no private learning in this experiment.

We ran 512 generations in 32 populations for each combination of attack, placement and ordinary or masked vision, plus 32 populations per placement with reproduction independent of survival. This gives 320 selection histories. In sighted populations about 30.6 distinct parents contributed per generation in both placements. The fraction of pairs in one arena sharing their immediate parent was 100% with intact litters and about 3.2% after shuffling. All 128 sighted, survival-selected populations traced back to one founder per population by the final cohort. Even dispersed companions can be distant relatives.

## What appeared without the pursuer?

Freeze every newborn's final weights and remove the hazard in fresh arenas. Measure spontaneous motion during the last 96 of 192 ticks. Agreement is the magnitude of the mean unit heading. Translation also averages over time, so a group that continually turns can have high agreement and low translation. The largest connected fraction uses center distances below .65.

| Selection | Litter placement | Agreement | Translation | Nearest distance | Largest connected fraction |
|---|---|---:|---:|---:|---:|
| Direct | Together | .846 | .798 | .764 | .140 |
| Direct | Dispersed | .705 | .642 | .732 | .152 |
| Interference | Together | .349 | .264 | .317 | .685 |
| Interference | Dispersed | .729 | .668 | .715 | .165 |
| Equal parent weights | Together | .444 | .373 | .440 | .510 |
| Equal parent weights | Dispersed | .459 | .386 | .378 | .621 |
| Masked peer readings | Either | .241 | .234 | .539 | .310 |

Keeping litters together increased heading agreement under direct strikes by .141 [95% interval .020, .260]. Under interference it reduced nearest distance by .398 [.307, .481]. Reassigning the same final individuals to new groups at test time changed mean agreement by less than .009 and survival by less than .08 ticks in each of the four selected treatments. The difference primarily reflects the history of selection. A familiar group was unnecessary for these movements.

Averages hide considerable variation. Using the [previous study's descriptive thresholds](coordination.md#how-much-of-the-movement-is-already-possible-without-training), 20 of 32 direct populations raised together averaged agreement above .90. Under interference and intact litters, 23 of 32 averaged nearest distance below .35. None of the 128 sighted populations met both thresholds. Two of the close groups had agreement between .66 and .78. This leaves room for a range of movement patterns. It provides no general test for everything people call flocking.

## Did the pattern prolong life?

Use the same genomes in fresh lethal trials. Entries give mean post-step ticks alive out of 192. Each population contributes the mean of 256 arenas. The masked intervention removes peer readings but preserves occlusion. The separately selected masked comparison has always lived without these readings. The randomized velocity condition displays a fresh independent direction for each peer on every tick, preserving its speed.

| Attack and placement | Usual | Mask now | Random velocity | Selected masked | Usual minus selected masked, 95% interval |
|---|---:|---:|---:|---:|---:|
| Direct, together | 109.32 | 101.88 | 105.84 | 102.98 | +6.33 [3.85, 9.22] |
| Direct, dispersed | 108.20 | 103.75 | 105.51 | 106.34 | +1.86 [−.40, 4.18] |
| Interference, together | 114.01 | 101.83 | 114.48 | 115.83 | −1.82 [−3.66, .17] |
| Interference, dispersed | 112.51 | 117.25 | 110.43 | 118.24 | −5.73 [−7.52, −3.91] |

Direct groups raised together benefited from seeing peers even compared with independently evolved masked groups, in 29 of 32 pairs. Disrupting apparent velocity cost 3.48 ticks [2.80, 4.12] and reduced agreement to .269. That intervention changes the entire subsequent course of movement. It cannot establish the survival value of alignment alone.

Under interference with intact litters, removing vision acutely cost 12.18 ticks, yet the independently selected masked control lived slightly longer on average. Under interference with dispersed litters, even an acute mask **helped**. A behavior can evolve and come to depend on a cue without outperforming a different strategy that developed without that cue. Despite the geometry differences, the direct survival difference between litter placements was only +1.12 ticks [−1.06, 3.27] and the interference difference +1.50 [−.63, 3.63].

## What if only one individual's vision changes?

With four overlap corrections per step, 7.14% of bodies sampled under interference with intact litters overlapped a neighbor by more than 10% of a diameter. We repeated evaluation with twelve corrections and fresh starts. The fraction dropped to zero in these observations. Overlap beyond 1% dropped from 39.30% to 4.81%. Nearest distance remained close at .320, versus .714 after dispersal. Direct agreement was .847 and .706. The close pattern survives stricter contact handling. Selection itself used the original solver.

For each arena we chose a random focal body and ran four copies of the world. We independently changed its access to peer signals and that of the other thirteen bodies. The table shows the effect of **giving the focal body peer vision** on its own survival. The last column gives the effect on each companion when all companions can see peers. The initial bodies, their weights and all draws stayed fixed within each comparison.

| Attack and placement | Companions see peers | Companions masked | Difference between effects, 95% interval | Effect per sighted companion |
|---|---:|---:|---:|---:|
| Direct, together | +5.72 | +4.94 | +.79 [−2.13, 3.75] | +1.19 |
| Direct, dispersed | +3.22 | +3.92 | −.70 [−4.19, 2.81] | +.77 |
| Interference, together | +7.40 | −2.90 | +10.30 [4.58, 16.04] | +.49 |
| Interference, dispersed | −.19 | +.90 | −1.09 [−3.68, 1.51] | +.46 |

Under interference with intact litters the sign depended on the companions. The focal effect was +7.40 [2.18, 12.83] with sighted companions and −2.90 [−5.31, −.59] with masked companions. The difference between effects was already +7.71 [4.27, 11.14] at 128 ticks, the duration used for selection. In an [exploratory breakdown](../results/dispersal/diagnostics.json) using the original no-hazard trials, the 23 closely spaced populations averaged an interaction of +15.11 ticks at 192. The other nine averaged −2.00. We chose this breakdown after seeing the data.

The stronger solver also reproduced a cost of masking the full group under this pressure (+12.12 ticks for ordinary vision), while the independently selected masked groups lived 2.35 ticks longer [.29, 4.22]. The focal intervention changes which signals are available during one life. It leaves the selected genes in place. Testing whether a new inherited variant could spread requires a separate experiment.

## Reproduce

The [design](dispersal-design.md) gives settings and seeds. Intervals use 32,768 paired bootstrap draws of the 32 population indices per treatment. They describe variation conditional on this body, controller, arena and shared test scenarios. The experimental comparison across placements changes relatedness across an entire history of selection. It gives no evidence of conscious kin recognition, reciprocal intent or learned social norms.

After [installation](../README.md#reproduce), the first three commands run the search and tests on CUDA. The last two verify and plot the published archive on CPU.

```bash
python -m alife.experiments.dispersal --device cuda --resume
python -m alife.experiments.evaluate_dispersal --device cuda --resume
python -m alife.experiments.focal_vision --device cuda --resume
python -m tools.audit_dispersal
python -m tools.plot_dispersal
```

---

**Related experiment** · [Does seeing others help most when they can see you too?](companions.md)
