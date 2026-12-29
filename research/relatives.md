# Can close relatives still coordinate when their steering differs?

[Artificial Life](../README.md) · [Study 82 in the research log](README.md#82--is-it-easier-to-travel-with-copies-of-yourself-than-with-relatives) · [Glossary of evolution](../GLOSSARY.md#evolution)

> A family of swimmers can share most of its steering habits and still have small differences between individuals. To isolate those differences we compare groups of relatives with groups made from copies of one relative at a time.

**Yes, but less often in these groups.** When fourteen bodies all used one descendant's steering network, they traveled together on **4.61%** of steps. Putting the same networks into groups of relatives reduced this to **2.81%**. The difference had the same sign in seven independent follow-up comparisons.

Something else mattered more. Copies of the family's original founder traveled together on **8.73%** of steps. Much of the change since the founder was visible even in groups in which everyone used the same network.

[Design](relatives-design.md) · [Source populations](turnover.md) · [Assignments](../alife/analysis/cohorts.py) · [Measurements](../results/relatives/) · [Paired estimates](../results/relatives/summary.json)

![Changes in group travel and survival when founder networks are replaced by individual descendants and when different descendants steer together](../results/relatives/relatives.png)

## Give the same networks different companions

After 8,192 decisions of competition, births and deaths, 453 of 896 starting populations under lethal pursuit and mutation had exactly one founding family left. We sampled 14 steering networks from each of those families. If fewer than 14 individuals remained, we cycled through the available survivors in a previously fixed random order. We set up fourteen trials with new starting positions and disturbances.

- **Founder.** Every body in every trial used the original steering network of this family.
- **Copies.** Every body in trial one used the first sampled descendant's network. Trial two used the second, through all fourteen trials.
- **Relatives.** All fourteen networks appeared together in every trial. We rotated their assignments by one slot each time.

Each sampled network steered fourteen bodies under both copies and relatives. It occupied each starting slot once in each condition. The assignments kept the number of bodies, natural sensory input, starting arrangements and random streams matched. No steering network received a family identifier or a score for group travel. There was no further learning, mutation or reproduction.

**Why these comparisons?** Replacing a founder with copies of a descendant asks whether the individual steering rule has changed how a uniform group moves. Comparing relatives with copies changes the mixture of steering rules within the group. A trial with a single network still contains distinct bodies, sights and independent motor noise.

## Two tests of the same family

For movement we removed the hunter and prevented deaths for 192 steps. We measured the last 96. On each step, close travel required alignment above .90, mean nearest distance below .35 and sustained direction above .80 over 16 steps, using the [previous criteria](pressures-design.md#score-movement-independently-of-survival). The stricter measure also required three quarters of the bodies to be connected through links shorter than .65.

| Without pursuit | Founder | Copies | Relatives |
|---|---:|---:|---:|
| Aligned | 35.94% | 33.14% | 30.08% |
| Close | 16.40% | 10.15% | 6.92% |
| Sustained direction | 39.00% | 35.85% | 33.46% |
| All three | 8.73% | 4.61% | 2.81% |
| All three with connectivity | 4.66% | 2.36% | 1.13% |
| Mean longest run in steps | 7.30 | 3.77 | 2.29 |

The main comparison, **relatives minus copies**, was −1.79 percentage points [−2.66, −1.06]. Copies minus founder was −4.13 points [−5.75, −2.69]. Together these explain the full decrease of 5.92 points [4.25, 7.74]. The stricter criterion and the longest run gave the same ordering.

In the survival trials a hunter could kill, energy cost .018 per step and starvation was possible. The table counts the steps each body survived out of 192. All deaths were captures.

| With pursuit | Founder | Copies | Relatives |
|---|---:|---:|---:|
| Steps alive | 111.79 | 114.70 | 113.77 |
| Captured | 70.35% | 68.02% | 68.66% |
| Food per starting body | 3.415 | 3.448 | 3.410 |

The two changes now had opposite signs. Switching from the founder to uniform groups of descendants added 2.91 steps [2.23, 3.58]. Mixing those descendants cost .93 steps [.63, 1.19]. Relatives retained a net gain of 1.98 steps [1.31, 2.56]. Travel and survival were measured separately. This experiment cannot say whether greater coordination prevented capture.

## Two controls

With exact copying and lethal pursuit, 437 populations qualified. All three assignments produced identical records in every trial. They traveled together on 7.32% of steps and survived 111.17 steps on average.

With mutation and harmless contact during the earlier generations, 301 populations qualified. The founder, copies and relatives traveled together on 24.56%, 22.59% and 21.00% of steps. Mixing reduced close travel by 1.59 points [.51, 2.68]. In the same lethal survival test as before, the three groups lived 103.78, 104.17 and 104.18 steps. The mixing effect was +.01 [−.69, +.76]. Different families survived the two histories. Comparing these subsets cannot isolate a causal effect of past pursuit.

## All blocks of the main comparison

Travel changes are in percentage points. Life changes are in steps. Columns proceed from the founder to copies, then from copies to relatives. Family counts refer to distinct surviving worlds. The first hunter was also used in calibration.

| Hunter | Families | Travel from switching networks | Travel from mixing | Life from switching networks | Life from mixing |
|---|---:|---:|---:|---:|---:|
| 175101, calibration | 69 | −4.57 | −1.36 | +2.11 | +.08 |
| 175102 | 59 | −8.17 | −1.37 | +3.02 | −.68 |
| 175103 | 67 | −4.07 | −.28 | +3.84 | −1.23 |
| 175104 | 70 | −5.61 | −2.02 | +1.85 | −.32 |
| 175105 | 60 | −1.85 | −1.84 | +1.53 | −1.22 |
| 175106 | 67 | −2.32 | −.99 | +4.31 | −1.25 |
| 175107 | 66 | −4.68 | −4.07 | +2.88 | −.49 |
| 175108 | 64 | −2.18 | −1.98 | +2.92 | −1.34 |

We averaged over trials per family, then families per hunter, then gave equal weight to the seven follow-up hunters. The intervals use 32,768 paired resamples of entire follow-up blocks with seed 191201. These describe these histories and tests. Repeated trials do not create new lineages. Worlds with several remaining families or no survivors are outside this comparison.

## Reproduce

Use the final censuses in the [population archive](../results/turnover/descent/). The CPU audit reconstructs the sample and both assignments, checks every exact-copy comparison and recomputes both components and their sum.

```bash
python -m alife.experiments.relatives --root results/turnover/descent --out results/relatives --audit
python -m tools.plot_relatives
```

Replace `--audit` with `--device cuda --reproduce` to replay the trials against the saved results. Use `--device cuda --out runs/relatives` with the same source and no replay flag to run new trials.

---

**Related experiment** · [Do the families that survive longest flock more?](turnover.md)
