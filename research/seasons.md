# Can the timing of change select for forgetting?

[Artificial Life](../README.md) · [Study 50 in the research log](README.md#50--can-a-changing-world-favor-offspring-that-forget-faster) · [Glossary of evolution](../GLOSSARY.md#evolution)

> In a stable world it can pay to keep old lessons. When useful materials become harmful at regular intervals, newer experience might matter more. Here children inherit how much weight old evidence carries and start with no experiences of their own.

[Design](seasons-design.md) · [Community](../alife/habitats/seasons.py) · [Inheritance and censuses](../alife/experiments/seasons.py) · [All estimates](../results/seasons/summary.json)

A newborn inherited two numbers and started with an empty memory. One number controlled how much influence old contacts retained after each new contact. The other controlled how much of the body's previous success at predicting outcomes it carried forward.

Starting at a population mean of .50, **retention of old contact weights rose to .596 under stable conditions and fell to .436 under repeated reversals**. All seven follow-up groups of worlds showed a positive difference after accounting for drift in a control population. The result for prediction scores was smaller and less specific to the kind of change.

![Mean inherited retention over 2048 ticks and paired contrasts after removing the difference in populations with fixed expression](../results/seasons/seasons.png)

## A shared world with no scheduled encounters

Nine founders competed for drifting surfaces. Each body could see occluded neighbors and surfaces through the same panoramic sensor. It could move freely. The first body to touch a surface received its effect. A gain added energy, an injury reduced health and moving cost energy. Every body had a finite lifespan. Survivors could reproduce by transferring energy to a child if there was space.

Each world started with either material or speed predicting a surface's effect. One copy remained stable. In a second copy all signs reversed every 128 ticks. In a third, the predictive cue switched between the two properties at that interval. The controller could only discover a change through its consequences.

For each trained [movement controller](anticipation.md) we randomized all three traits independently among founders. Each trait took all nine values from zero through one. The third number was an unused marker. Children inherited their parent's values with independent .1 chances of increasing and .1 chances of decreasing each value by one eighth, clamped at the endpoints. The weights of the shared networks remained fixed. The [retention mechanism](revision.md) uses the two fractions at each experienced contact. A parent's private records, prediction scores, plastic weights and internal concentrations never pass to its offspring.

## The control matters

In a second set of worlds, offspring inherited and mutated all the same traits while both expressed retention rates stayed at .5. If one founder was lucky, its descendants could still change the population mean. Even these silent populations showed a difference of −.024 in contact retention between stable and reversing conditions.

| World | Contact retention | Score retention | Neutral marker | Occupied at tick 2,048 |
|---|---:|---:|---:|---:|
| Stable | .596 | .558 | .502 | 885/896 |
| Signs reverse | .436 | .509 | .490 | 896/896 |
| Predictive cue switches | .538 | .508 | .513 | 895/896 |
| Stable, expression fixed | .487 | .493 | .511 | 880/896 |
| Signs reverse, expression fixed | .512 | .503 | .505 | 895/896 |
| Cue switches, expression fixed | .498 | .502 | .512 | 892/896 |

Each cell gives the mean over worlds of the last living population's mean, including worlds that went extinct. In 449 of the 896 initial worlds speed governed the first contact outcomes. Material governed the others. Each starting world was repeated with all six treatments. Every resident shared the same learned actor in a world, so differences in the population came from the inherited rates, exposure, history and chance.

## Which traits shifted?

Subtract the trait mean under change from the stable mean, then subtract the same difference with expression held constant. Positive values indicate a larger increase under stability. The two planned main comparisons are bold.

| Change and trait | Expressed difference | Silent difference | Adjusted | Descriptive 95% interval | Positive sets |
|---|---:|---:|---:|---:|---:|
| **Reversal, contacts** | +.160 | −.024 | **+.184** | +.169 to +.203 | 7/7 |
| Reversal, scores | +.049 | −.010 | +.059 | +.014 to +.120 | 6/7 |
| Reversal, marker | +.012 | +.006 | +.006 | −.031 to +.040 | 4/7 |
| Cue switch, contacts | +.058 | −.010 | +.068 | +.039 to +.095 | 6/7 |
| **Cue switch, scores** | +.050 | −.009 | **+.059** | +.008 to +.111 | 6/7 |
| Cue switch, marker | −.011 | −.001 | −.010 | −.054 to +.032 | 3/7 |

The switch result needs care. Reversals had almost exactly the same adjusted effect on scores. The two functional traits also travel together down a clonal lineage, so selection on one can carry the other along. To isolate the contribution of one trait we could hold its partner constant while allowing variation in the first.

The [demographic accounting](../alife/analysis/demography.py) separates change in a population mean into which residents reproduced, which died and how offspring differed from their parents. For the .184 difference in record retention, reproduction contributed +.105, differential deaths +.092 and transmission −.013. For the .059 score difference under cue switching, the contributions were +.035, +.030 and −.006. These are accounting identities. The same frequency change could arise through several behavioral routes.

## Survival and turnover

| Expressed rates | Births | Deaths | Mean final size | Founder families remaining |
|---|---:|---:|---:|---:|
| Stable | 121.0 | 115.4 | 14.61 | 1.36 |
| Signs reverse | 137.7 | 129.7 | 17.03 | 1.39 |
| Cue switches | 129.3 | 122.3 | 15.95 | 1.39 |

Reversing worlds had more births and more deaths than stable worlds. They were also closer to the capacity of 18, even with fixed expression. A higher birth count alone would be weak evidence that forgetting helped. Around nine tenths of deaths occurred at the age limit of 250. Starting from nine families, very few remained after 2,048 ticks. The silent control and unused marker help quantify demographic drift.

## Replication and limits

The seven follow-up groups each used 128 worlds with distinct seeds and one independently trained actor. Intervals resample those seven groups in pairs 32,768 times with seed 158073. The controller previously used for the small engineering pilot was kept separate. On 128 fresh worlds for that controller, record retention ended at .595, .411 and .508 under the three schedules. Score retention was .485, .502 and .502. Its reversal result for contacts was strong, while the direction for scores differed from the main estimate.

This supports selection on the persistence of private evidence in one family of environments. The motor, memory architecture, sensors, season lengths, mutation steps and reproduction rules were supplied. The parameters of the neural controller were trained before the populations began. Neither an evolved neural learning algorithm nor a universal forgetting rate follows from this comparison.

Use the [framework setup](../README.md#reproduce). The audit rebuilds the contrasts and checks trait accounting, world sizes, energy conservation and founder identities from each census. The maximum absolute residual was below .000007 energy units and .0000002 trait units. The last command runs new simulations in a separate directory.

```bash
python -m alife.experiments.seasons --out results/seasons --audit
python -m tools.plot_seasons
python -m alife.experiments.seasons --device cuda --out runs/seasons-repeat
```

---

**Related experiment** · [Can animals inherit how quickly they forget?](learning-ecology.md)
