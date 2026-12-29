# Can current need redirect a return to one of two specific places?

[Artificial Life](../README.md) · [Study 108 in the research log](README.md#108--can-hunger-change-which-place-an-animal-revisits) · [Glossary of experiments](../GLOSSARY.md#experiments)

> A creature needs two nutrients from different places. We guide it through both meals, take the food away and let it go. If it heads toward a former meal, would it choose differently with a different need or a different direction of arrival?

**Sometimes the route into a test can hide an ability.** Five of eleven brains trained with fixed supplies always went to the same place when we changed their need. Reversing the direction of arrival made all five go to the other place. Coming in from the side let them choose the right site in **71.52%** of tests. They went to the wrong site in 4.53% and missed both in 23.95%.

[**Change the approach in your browser**](https://26medias.github.io/artificial-life/returns.html) · [Design and exploratory follow-up](sites-design.md) · [Use the test on another agent](../PROBES.md) · [All commands](../results/sites/) · [Approach comparison](../results/sites/approaches/)

![Changing need has no effect in two columns where the body moves directly along the line between the two sites. On arrival from the side it turns toward the earlier or later site according to need.](../results/sites/approaches.png)

This is one recorded example from the **later exploratory test**. It shows the first situation and first nutrient assignment of fit 227104, the first fit that scored zero with fixed training. Both sites are empty. The arrow shows the last guided movement, the dark line the free path to the first entry. The last column is the important one. The same learned weights can turn either way.

## The original question

The [earlier training experiment](homing.md) found a large improvement when each nutrient came from only one place. Yet a well-fed body might simply alternate between meals, repeatedly pass through copies of a supply or keep going in the same direction. Removing copies changes food density too. We wanted to observe which of two specific locations the body would revisit without finding anything else to eat.

Guide each new body through all its motor commands, then through two meals. In the main test release it midway between the sites, two steps from each. It senses executed movements with noise, intake pulses, two internal reserves and a noisy background chemical reading. It has no coordinates or access to the evaluator's site locations. Give it six free moves. The former sites have no sensory effect. We score the first movement that crosses either of their surfaces.

Copy the same experience and make a **different nutrient scarce** at release. Repeat with the nutrients at the two sites exchanged. This gives four trajectories per physical situation. Current need, location and order of meals can be separated. The trajectories share sensor errors, execution disturbances and motor sampling draws by step. The only new input between copies that differ in need is the pair of internal reserve readings. Actions can then produce different movement and sensory feedback.

Give +1 for reaching the site of the needed nutrient first, −1 for the other site and 0 for a miss or a tie. Express the average score in percentage points. A strategy that always returns to the most recent meal scores exactly zero, even if it never misses. Also count how often **both** copies in a pair went to their respective needed sites. This is more demanding than a positive mean.

## Primary test on the plane

The two policies in each pair started with identical weights and [trained under different supply conditions](homing-design.md). Both have a designed per-command calibration and a record of measured motion since each intake. We fit nothing during this test. Seven hundred thousand was added to each original fit seed to generate the 512 new situations per fit. All eleven follow-up fits contributed equally. That is 22,528 test paths per method on the primary arrangement.

| Method | Needed site first | Other first | Miss | Score, points | Both copies correct |
|---|---:|---:|---:|---:|---:|
| Fixed training | 71.47% | 28.53% | 0% | +42.93 | 42.93% |
| Repeated training | 17.73% | 17.11% | 65.16% | +0.62 | 0.12% |
| Fixed, hide current reserves | 50% | 50% | 0% | 0 | 0% |
| Fixed, erase direction projections | 43.32% | 44.68% | 12.00% | −1.36 | 0.04% |
| Fixed, exchange displacement records | 30.40% | 69.60% | 0% | −39.20 | 0% |
| Programmed uniform movement | 14.51% | 14.51% | 70.99% | 0 | 0% |
| Programmed return to latest meal | 50% | 50% | 0% | 0 | 0% |
| Programmed return by need | 100% | 0% | 0% | +100 | 100% |

The primary difference in score was **+42.32 points [18.60, 66.36]** for fixed minus repeated training. The score difference was positive in six pairs. Hiding current need gave identical decisions for the two needs throughout. Exchanging the two displacement records in the fixed policies reduced the score by 82.14 points [35.88, 128.37]. A difference between two signed scores can exceed 100 points.

![Six fixed-policy scores exceed zero on the direct path. All eleven are positive after a side arrival. Erasing direction or hiding need reduces the score.](../results/sites/sites.png)

| Training start | Fixed score | Repeated score | Fixed, older site needed | Fixed, newer site needed |
|---|---:|---:|---:|---:|
| 227102 | +81.45 | −0.29 | +100 | +62.89 |
| 227103 | +50.49 | +0.05 | +100 | +0.98 |
| 227104 | 0 | 0 | +100 | −100 |
| 227105 | +64.06 | 0 | +100 | +28.13 |
| 227106 | 0 | +0.93 | +100 | −100 |
| 227107 | 0 | +0.05 | +100 | −100 |
| 227108 | 0 | +0.20 | +100 | −100 |
| 227109 | +76.76 | −0.29 | +100 | +53.52 |
| 227110 | 0 | 0 | +100 | −100 |
| 227111 | +99.51 | +6.15 | +100 | +99.02 |
| 227112 | +100 | 0 | +100 | +100 |

Five fixed-trained policies reached the older site on every trial. One might conclude that all five use time since eating as a substitute for current need. There is a problem. **The guide always released the body moving toward the older site.** Both time and motion predicted the same direction.

## Change the approach

We [specified an additional test](sites-design.md#follow-up-after-seeing-the-results) after identifying these five. Use fresh paths. Give the creature four guided movements after the second meal, instead of two. Bring it to the same point moving toward the earlier site, toward the later site or perpendicular to both. In the first two cases even the counts of each executed command are the same. The order changes. The third path has a perpendicular detour. This changes the history of movement as well as the final direction.

| Fixed-trained policy group | Last approach | Earlier site first | Later site first | Miss | Need score, points |
|---|---|---:|---:|---:|---:|
| All eleven | Toward earlier | 76.08% | 23.92% | 0% | +47.84 |
| All eleven | Toward later | 21.91% | 78.09% | <0.01% | +43.83 |
| All eleven | From the side | 44.15% | 44.96% | 10.88% | +85.00 |
| Five selected | Toward earlier | 100% | 0% | 0% | 0 |
| Five selected | Toward later | 0% | 100% | 0% | 0 |
| Five selected | From the side | 37.14% | 38.92% | 23.95% | +66.99 |

With a side arrival, scores for the five selected fits in seed order were +81.35, +79.25, +44.43, +49.41 and +80.52. Both copies reached their respective correct site in 50.49% of these pairs. Exchange the displacement records and the mean score falls to −67.09. Erase the direction projections and every one of those side approaches misses. On the two aligned approaches neither change alters which site they reach. Simply repeating the last command also succeeds at reaching the site straight ahead and misses both from the side.

One conclusion is that the aligned tests alone can **underestimate what an agent can use**. The stronger claim that a particular motor input overrides the body's signals needs a controlled intervention. The [prospective replication](heading-design.md) tests that claim with new sensory models, new policy fits and changes to only the first free decision.

## Transfer and limitations

The planned tests also included opposite diagonal sites, sites at right angles and transfer from four commands in a plane to six in a volume. Scores are in percentage points. All estimates exclude [development fit 227101](sites-design.md#development-result).

| Body and arrangement | Fixed | Repeated | Paired difference |
|---|---:|---:|---:|
| Plane, opposite | +42.93 | +0.62 | +42.32 [18.60, 66.36] |
| Plane, diagonal | +55.30 | +0.28 | +55.02 [29.24, 80.83] |
| Plane, right angle | +48.03 | +1.00 | +47.03 [19.92, 74.23] |
| Volume, opposite | +43.15 | +0.61 | +42.54 [18.74, 66.59] |
| Volume, diagonal | +56.22 | +0.54 | +55.69 [30.50, 80.99] |
| Volume, right angle | +47.97 | +2.24 | +45.73 [17.01, 74.01] |

The original comparison reuses eleven trained pairs. The intervals resample those pairs 32,768 times and are pointwise. We include all misses. The additional approaches reuse the same policies. The five selected policies were identified by an extreme outcome. Results for them are descriptive.

The nutrient locations in the volume lie on a plane and the body can leave it. The test supplies past intake, makes both sites easy to reach and uses sudden reserve changes. A simple designed strategy can solve the main arrangement perfectly. High scores say little about finding unknown resources, surviving, naturally choosing such routes or learning path integration without help. [Other controller architectures](comparators-design.md) address some of these limits.

## Reproduce

The [portable host](../alife/probes/sites.py) solves the continuous intersections by a quadratic. The [batched check](../alife/analysis/sites.py) tests closest points along each segment. They agreed on every arrival, and all commands reproduced on CPU. Each archive contains the complete six choices per copy. The [figure script](../tools/plot_sites.py) stops drawing at the first entry.

```bash
python -m unittest tests.test_sites
python -m alife.experiments.sites --out results/sites --audit
python -m tools.inspect_release --out results/sites/approaches --audit
python -m tools.plot_sites
```

Substitute `--reproduce` for `--audit` to regenerate the decisions. Omit both flags and the output arguments to generate fresh records under `runs/sites`. Use the original [fixed](../results/homing/policies/) and [repeated](../results/odometry/policies/) weights or follow [the training instructions](homing.md#scope-and-reproduction).

## Reconstruct the interactive figure

The [interactive comparison](https://26medias.github.io/artificial-life/returns.html) covers all eleven follow-up pairs in the exploratory test. The [exporter](../tools/export_returns.py) verifies each generated situation against the recorded history. It preserves the motor vectors, sites and execution disturbances in integer units of 1/65,536. Two bits store each recorded motor command. Each browser download covers the selected fit. No trained network is needed to replay the trajectories.

The [JavaScript reader](../docs/return-replay.js) reconstructs every movement from the origin and solves for the first crossing of either circle. It checks the nine summarized outcomes for each displayed condition against the Python results. Only the display is rotated and reflected to place the earlier site on the left and make the sideways approach face up. The three control directions refer to this view. The final four guided movements begin at the later site.

```bash
python -m tools.export_returns --check
node --test tests/returns.test.cjs
```

The Node test makes all 811,008 comparisons, including the four programmed controllers. These are repeated measurements, with 11 independent pairs of trained agents. Run `python tools/check_returns.py` with `docs` served on port 8713 for the interface checks.

---

**Related experiment** · [What if there’s only one place to get each food?](homing.md)
