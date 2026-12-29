# Can using the ground change which collective movement survives?

[Artificial Life](../README.md) · [Study 43 in the research log](README.md#43--does-sharing-a-feeding-ground-bring-animals-together) · [Glossary of worlds and bodies](../GLOSSARY.md#worlds-and-bodies)

> Picture a layer of grass that has to be pressed down to reach food underneath. Going where another grazer has been might save work, or its meal might have left the patch empty. What kind of group movement would pay off?

**The groups that survived longest stayed close and rarely traveled in alignment.** With both ground sensing and vision, their mean nearest distance was below .35 on 99.75% of measured ticks. They met the full criterion for close collective travel on just **5 of 196,608**. Despite this, access to the ground opened by others accounted for 42% of their mean intake on the same recorded paths.

[Watch identical controllers on two surfaces](https://26medias.github.io/artificial-life/inspect.html?record=grazing-transfer.json) · [Protocol and pilot](grazing-design.md) · [Controllers](../results/grazing/policies/) · [Measurements](../results/grazing/evaluation/) · [Stricter physics](../results/grazing/strict/)

![Ticks alive, frequency of proximity and collective travel, and gross intake from shared or private openings](../results/grazing/grazing.png)

## What could a body sense and control?

Fourteen bodies began at random positions and headings on a uniform, covered square. Movement exposed the material under each body. Other bodies could use the opening or find the stock depleted. Empty cells gradually closed and stock returned slowly. No pursuer, landmark or food patch attracted everyone to a common destination.

Each eye sampled 24 bearings. At each angle a ground sensor measured local accessibility and stock even when the optical ray was empty. A 50-parameter network chose turns. Forward motion, consumption, sharing the available stock in a cell and energy cost were programmed. Bodies never received a direction to follow or a score for proximity, heading or social contact.

We used eight independent searches per treatment, each with 80 generations of 96 candidate controllers. A candidate controlled all bodies in eight new arenas per generation. Selection favored average time alive over 192 ticks, or gross intake with no deaths in two separate treatments. No private memory changed and there were no births. [A separate study](succession.md) introduced individual reproduction and death from aging.

The main survival test used 256 new worlds per fit and counted up to 384 completed ticks per body. We measured movement in a second test keeping all bodies present. The last 96 ticks of its 192 ticks contributed to the motion estimates. This removes changes to spacing caused by selective mortality and allows a group that would have died out to keep moving. It also means that the geometry and lifetime columns describe different assays.

## What counted as flocking?

We used the [predefined test](grazing-design.md#fresh-tests) from [the pursuit study](hunt.md). On the same tick a group had to meet all three conditions.

- The magnitude of its mean unit heading exceeded .90.
- The mean distance to the nearest neighbor was below .35, just over two body diameters.
- Its mean unit heading over the last 16 ticks had magnitude above .80. This excludes many cases of coordinated turning in place.

| Selection or control | Ticks alive | Alive at 384 | Mean agreement | Nearest distance | Close | All three |
|---|---:|---:|---:|---:|---:|---:|
| Survival with both sensors | 381.5 | 98.64% | .431 | .193 | 99.75% | .0025% |
| Survival with ground only | 368.4 | 86.39% | .221 | .429 | 17.84% | 0% |
| Survival with vision only | 308.6 | 60.61% | .711 | .176 | 99.92% | 3.92% |
| Gross intake on covered ground | 380.0 | 98.35% | .770 | .167 | 100% | 9.03% |
| Random selection ranks | 138.3 | 7.32% | .751 | .473 | 35.10% | 33.26% |
| Initial controller | 106.9 | .30% | .414 | .553 | 12.50% | 12.23% |
| Straight with motor noise | 104.9 | 0% | .238 | .540 | .48% | 0% |

With both senses, survival selection reduced collective travel by **33.25 percentage points** relative to random ranks, with a descriptive 95% interval of [−63.34, −8.06]. Random ranks produced highly variable groups. Three of the eight controlled groups accounted for most of their collective travel. The full criterion plus connectivity of at least 75% of peers held on four ticks after survival selection and 22.45% of ticks with random ranks.

The other primary comparison favored access to vision. Independently selected bodies with both sensors lived **13.18 ticks longer** [10.79, 15.37] than those selected with ground alone. All eight paired differences were positive. In the first 192 ticks they averaged 191.57 and 191.58 ticks alive respectively. The benefit is apparent when evaluation continues past the selection horizon.

## Does the same network still work if a sense changes?

Keep the weights from selection with both senses. Hiding peer signals reduced survival from 381.5 to 93.1 ticks. Reporting virgin ground everywhere reduced it to 101.0 ticks. These large drops measure reliance on the usual inputs. Training from scratch with a missing sense allowed substantial compensation. Scrambling only the direction of displayed peer velocity cost 4.31 ticks [1.84, 8.10]. Proximity, material appearance and ground readings were still available.

## What did nearby bodies contribute?

We saved the ground cell under every body at each of the 192 ticks. Independent replay recovered each body's average gross intake within .000002. We then kept every path unchanged and let each body open ground only for itself. Occupants continued competing for the same stock. We settled their different demands proportionally where supplies ran short.

| Controller | Shared openings | Private openings | Difference |
|---|---:|---:|---:|
| Survival with both sensors | .05249 | .03043 | .02205 |
| Ground only | .04567 | .03341 | .01225 |
| Vision only | .04464 | .02756 | .01708 |
| Gross intake on covered ground | .05786 | .02828 | .02958 |
| Random ranks | .03334 | .02529 | .00805 |

All amounts are per body per tick before the .045 operating cost. Values are rounded independently. The survival controller moves through locations where other bodies' pressure has substantial value. The intervention cannot tell us how the bodies would steer if private access changed their sensory feedback. It also cannot demonstrate intentional help.

### Change the surface under the same controller

The intake searches reveal how strongly the physical surface matters. Covered ground starts inaccessible. Bare ground has full access throughout, with the same depletion and replenishment.

| Selected for gross intake on | Tested on | Mean intake | All three conditions | Ticks alive |
|---|---|---:|---:|---:|
| Covered | Covered | .05786 | 9.03% | 380.0 |
| Bare | Covered | .02693 | 0% | 86.5 |
| Covered | Bare | .08708 | 46.94% | 324.5 |
| Bare | Bare | .14582 | 0% | 384.0 |

The controller selected on covered ground traveled together much more often on bare ground, where a different strategy earned more. On bare ground private and shared opening calculations gave identical intake. The observed movement depends on both the steering weights and the surface those bodies create.

## Checks on crowding and arithmetic

Eight physical correction passes left some overlap. For survival with both senses, 7.59% of body observations had overlap greater than 1% of a diameter, and .0158% exceeded 10%. We repeated the two primary survival treatments with 16 correction passes on fresh worlds. The respective rates for the two-sense controller fell to .208% and zero. Mean nearest distance remained .193, the full travel criterion held on three ticks, and the survival advantage was 13.14 ticks [10.20, 15.95]. Other controllers were not retested with 16 passes. In particular a body given constant ground readings exceeded 1% overlap on 30.0% of observations. Interpret its exact spacing cautiously.

We checked the time of the earliest death in each world up to the fixed census horizon. Of 30,720 comparisons across both evaluations, one double-precision replay disagreed by one tick. In fit 149113, survival with both sensors, zero-based world 205, the minimum energy after 130 steps was −.00000148 before clamping. Single precision gave +.00000025 and reproduced the observed 130 completed ticks. We retained the discrepancy in `first_mismatch`. The audit now fails if neither precision explains a first death. [Regression test](../tests/test_extraction.py)

## All paired searches

The last three columns give counts meeting all three criteria out of 24,576 measurements per fit. All fits used the same test scenes. Intervals use 32,768 bootstrap resamples of the eight matched search indices, seed 150043.

| Fit | Survival, both senses | Survival, ground only | All three, survival with both | All three, random ranks | All three, intake |
|---|---:|---:|---:|---:|---:|
| 149021 | 382.16 | 366.86 | 0 | 15,843 | 2,007 |
| 149033 | 381.93 | 364.24 | 0 | 22,913 | 1,573 |
| 149047 | 381.82 | 371.22 | 0 | 0 | 983 |
| 149057 | 381.41 | 373.96 | 0 | 0 | 4,429 |
| 149069 | 381.27 | 365.72 | 5 | 2,518 | 1,560 |
| 149083 | 380.65 | 365.13 | 0 | 24,112 | 1,782 |
| 149101 | 381.18 | 371.75 | 0 | 0 | 2,180 |
| 149113 | 381.90 | 368.04 | 0 | 0 | 3,242 |

These outcomes support proximity and the utility of other bodies' pressure in one habitat. Local groups moving differently can fail a global alignment test. A further question is whether coordinated movement occurs locally and persists when a common ground signal is removed.

## Reproduce

Use the [project environment](../README.md#reproduce). Check the archived controllers and recompute the results from the measurements on CPU.

```bash
python -m alife.experiments.grazing --out results/grazing/policies --audit
python -m alife.experiments.evaluate_grazing --root results/grazing/policies --out results/grazing/evaluation --audit
python -m alife.experiments.evaluate_grazing --root results/grazing/policies --out results/grazing/strict --strict --audit
python -m tools.plot_grazing
python -m unittest tests.test_grazing tests.test_extraction
```

To repeat the [pilot](../results/grazing/pilot.json.gz), all searches and new physical trials use a fresh directory.

```bash
python -m alife.experiments.grazing_pilot --device cuda
python -m alife.experiments.grazing --device cuda --out runs/grazing
python -m alife.experiments.evaluate_grazing --device cuda --root runs/grazing --out runs/grazing-eval
python -m alife.experiments.evaluate_grazing --device cuda --root runs/grazing --out runs/grazing-strict --strict
```

The [pressure rule](../alife/spatial/cover.py), [body and senses](../alife/habitats/grazing.py), [contact replay](../alife/analysis/extraction.py) and [travel test](../alife/analysis/travel.py) are separate modules. The search and evaluation also support `--device cpu`.

---

**Related experiment** · [Are animals following each other’s tracks to find food?](openings.md)
