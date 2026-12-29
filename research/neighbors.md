# Do residents travel together when they can see each other?

[Artificial Life](../README.md) · [Study 62 in the research log](README.md#62--can-animals-form-an-apparent-flock-without-ever-meeting) · [Glossary of experiments](../GLOSSARY.md#experiments)

> Several animals move in the same direction. Are they reacting to one another, or to something drifting past all of them? Simulations let us overlay paths from separate worlds whose occupants could never have met.

**All seven follow-up controllers aligned less when they could see their neighbors.** Sustained travel by three adults occurred in 24 of 896 worlds with visible bodies and 273 of 896 with transparent bodies. Visible populations nevertheless accumulated an extra 80 resident ticks per world.

Even bodies that lived alone appeared to form traveling groups when their separate environments offered similar materials. Regrouping **the same recorded paths** across unrelated environments brought local alignment back to chance. These controllers respond to their neighbors. The results give little support to flocking as their survival strategy.

[Inspect an apparent trio](https://26medias.github.io/artificial-life/inspect.html?record=overlays.json) · [Population design](neighbors-design.md) · [Independent-world control](overlays-design.md) · [Population estimates](../results/neighbors/summary.json) · [Overlay estimates](../results/neighbors/overlays/summary.json)

![Seven controllers align more when residents let light through. Paths from separate worlds align when their materials follow the same schedule.](../results/neighbors/neighbors.png)

## Where the behavior came from

Eight [trained controllers](residents.md) entered fresh populations with eight founders, room for sixteen residents and forty drifting surface slots. Their training rewarded gains and penalized injuries and movement. It imposed no benefit for grouping or coordinated travel. Each body samples 64 rays with six spectral measurements per ray. A temporal encoder reads four consecutive images. A private memory associates materials with earlier contact outcomes.

Every resident in a trial uses the same fixed weights. Newborns start with fresh private state. The decisions reflect offline training, individual experience and the current scene. There is no variation in inherited policy within a trial.

We started each condition in the same 128 worlds per actor, then let the populations diverge for 384 ticks. The development actor stays separate. All intervals below use matched resamples of the seven other starting actors. They are pointwise 95% bootstrap intervals with 32,768 draws. Windows, decisions and births within an actor stay together.

## Movement and life in a population

Visible bodies reflect light. Dark bodies block light on the same rays but give six zero readings. Transparent bodies let the eye sample what lies behind them. In every condition a material is consumed by the first body that reaches it. Residents can overlap.

| Measure | Visible | Dark | Transparent |
|---|---:|---:|---:|
| Adult decisions spent moving | 37.3% | 44.6% | 44.4% |
| Mean cosine of close movers | .224 | .232 | .369 |
| Expected cosine after shuffling headings | .027 | .027 | .059 |
| **Alignment above chance** | **.197** | **.206** | **.310** |
| Adult pairs within .65 | 8.49% | 8.08% | 8.62% |
| Overlapping adult pairs¹ | 1.15% | .94% | .84% |
| Distance to nearest adult | .633 | .653 | .646 |
| Worlds with a traveling pair | 68.8% | 86.0% | 91.3% |
| Worlds with a traveling trio | 2.7% | 14.7% | 30.5% |
| Qualifying trio windows per world | .070 | .656 | 2.386 |

¹ The distance between centers must be strictly less than one diameter, .17.

The primary contrast, visible minus transparent alignment above chance, was **−.114** (−.129 to −.099). Blocking light alone accounted for a change of −.105 (−.113 to −.096) from the transparent condition. Adding reflected light to dark bodies changed alignment by −.009 (−.028 to +.007). Much of the reduction was present even without seeing a neighbor's coating.

These are local comparisons. We measured adult positions before each movement from tick 32. An adult has lived at least 25 ticks. We compared headings of moving adults less than .65 units apart, subtracting the exact expectation under random reassignment of directions among movers in that world and tick. We pooled by qualifying pair count within an actor. No direction was assigned to a resting body.

Traveling pairs and trios had to keep the same individuals within .65 of one another for 12 consecutive observations. Each had to cover at least .39 in net displacement over the 12 steps. Every pair of net directions had to have cosine at least .8. This excludes groups resting together and a newborn placed near its parent. The windows overlap. A slot changing occupants breaks a window.

| Mean per world, all ages and ticks | Visible | Dark | Transparent |
|---|---:|---:|---:|
| Time lived | 4,338 | 4,295 | 4,258 |
| Births | 13.69 | 13.68 | 13.25 |
| Deaths | 14.48 | 14.62 | 14.53 |
| Gains | 89.77 | 90.52 | 89.08 |
| Injuries | 62.07 | 61.06 | 59.93 |
| Moves | 1,455 | 1,718 | 1,696 |

Visibility added 80 resident ticks (+34 to +122), .44 births (+.23 to +.68) and 2.14 injuries (+1.30 to +3.10). Movement fell by 242 steps (153 to 366 fewer). At .016 per move that saves about 3.87 energy units. Time lived includes births, so the population gain does not imply longer individual lives. These changes cannot tell us which mechanism was responsible.

## Does one body steer with another?

Every 16 ticks we took a copy of the motor inputs. For the nearest adult within .65 that met the [motion criteria](neighbors-design.md#change-the-motion-seen-by-one-observer), we reflected its past three positions through its current location and recast the three previous images. The current view, observer path, other bodies, drifting materials and remaining private state stayed fixed. We left the original population untouched.

We compared action probabilities with the true and altered histories. Positive lateral steering indicates an increased tendency to move with the neighbor's sideways motion. The displacement is in units of a full step. A reversal can change occlusion as well as the bright part of an image.

| Population-trained policy | Visible | Dark | Transparent |
|---|---:|---:|---:|
| Eligible decisions | 61,006 | 71,204 | 73,524 |
| Spectra changed | 98.3% | 81.6% | 0% |
| Mean total variation of action probabilities | .0733 | .0577 | 0 |
| Most likely action changed | 7.51% | 6.40% | 0% |
| Projection along full motion | +.00589 | +.01009 | 0 |
| Projection along lateral motion | +.00087 | +.00732 | 0 |

Counts are totals. Rates give each actor equal weight. The live motor sampled its actions. A change of the most likely choice is a diagnostic. In every eligible case, rendering the unmodified history recovered the actual images. Transparent neighbors had zero effect on action probabilities.

Visible neighbors produced a weak lateral response (−.00058 to +.00232). Surprisingly, even a dark outline gave a positive response (+.00506 to +.00970). A moving gap in the available light can affect steering.

### Before training with other bodies

The earlier versions of the same motors had only experienced isolated worlds. Visibility also reduced their alignment, from .233 to .131. Reversing a visible neighbor's motion changed the most likely action on 13.1% of probes. The earlier policies showed stronger lateral steering (+.01097, +.00572 to +.01862). They could produce that response without ever having trained with another resident.

For those earlier policies, visibility **cost** 142 resident ticks per world (85 to 204 fewer). The change in the effect of visibility after population training was +222 ticks (+156 to +296). That training added practice as well as neighbors. The comparison also includes changes in the scenes encountered by each policy.

## Can bodies that never meet appear to flock?

In the first trials, transparent residents could still compete for resources or have children near them. For a stronger control we ran 1,024 separate worlds per actor, with one slot per world, for 224 ticks. Bodies had independent starting positions and actions. There was no channel through which another body could affect a decision.

Each group of eight worlds shared proposed material releases and turnover draws. Each body had its own stock, so a harvest could change only its own future. We repeated the lives with the consequences of all four materials reversed. We then **changed which paths we placed on the same map**. All three arrangements include exactly the same 2,739,309 adult observations and 1,615,119 active steps across the seven follow-up actors.

| Arrangement of the recorded paths | Local alignment above chance | Close adult pairs | With a traveling trio |
|---|---:|---:|---:|
| Same proposals and same consequences | .200 | 7.77% | 254 / 1,792 |
| Same proposals, consequences reversed for half | .069 | 5.60% | 39 / 1,792 |
| Independent schedules | −.002 | 5.31% | 2 / 1,792 |

Common proposals increased alignment by .202 (+.180 to +.221) over independent schedules. All seven actors showed the effect. Mixing the two sets of consequences reduced alignment by .130 (.117 to .145). The independent close-pair rate agrees with the 5.31% area inside a radius of .65 on the periodic 5 by 5 surface.

Shared environmental structure is enough to produce both agreement and sustained travel in these isolated lives. We cannot infer how much of the live population pattern it explains. Those populations also have births and shared stocks, and their controllers encounter different histories.

### Follow body 6

Open [the recording](https://26medias.github.io/artificial-life/inspect.html?record=overlays.json). At tick 100, paths 5, 6 and 7 on the left have completed 12 steps of joint travel. Jump to tick 88 to see where they started. Body 6 has the same physical history in both panels. Every individual lives in its own world.

This selected CPU example uses new worlds. To keep starting positions identical on screen, we change the material schedules for seven bodies before running the right panel. The quantitative test above instead rearranges completed lives. The recording is excluded from the estimates.

## Every starting actor

Trio counts use 128 worlds per condition. The last two columns give alignment after overlaying independent lives. The first row is the development actor.

| Actor | Visible | Dark | Transparent | Trios visible | Trios transparent | Common proposals | Independent |
|---|---:|---:|---:|---:|---:|---:|---:|
| 164011 | .218 | .214 | .320 | 5 | 54 | .197 | −.0004 |
| 164017 | .190 | .251 | .339 | 0 | 14 | .213 | −.0010 |
| 164029 | .147 | .137 | .233 | 0 | 2 | .151 | +.0011 |
| 164037 | .189 | .196 | .315 | 6 | 27 | .212 | −.0018 |
| 164049 | .249 | .266 | .381 | 3 | 79 | .237 | −.0037 |
| 164061 | .205 | .217 | .310 | 7 | 54 | .186 | −.0031 |
| 164071 | .176 | .166 | .278 | 4 | 30 | .184 | +.0027 |
| 164079 | .221 | .204 | .315 | 4 | 67 | .216 | −.0073 |

## Reproduce

Use the [installation steps](../README.md#reproduce) and the archived [population policies](../results/residents/policies/). The CPU audit verifies actor files, settings, counts, negative controls and aggregate estimates. It reads the saved world totals.

```bash
python -m unittest tests.test_neighbors tests.test_overlays
python -m alife.experiments.neighbors --out results/neighbors --audit
python -m alife.experiments.overlays --out results/neighbors/overlays --audit
python -m examples.record_overlays
```

Run fresh worlds with the following commands. The recorded trials used PyTorch 2.7.1 on CUDA. CPU and CUDA random streams give different worlds. Add `--reproduce` and point `--out` to the corresponding archived folder to compare the simulation directly with the measurements on matching hardware and software.

```bash
python -m alife.experiments.neighbors --device cuda --out runs/neighbors
python -m alife.experiments.overlays --device cuda --out runs/neighbors/overlays
python -m pip install -r requirements-figures.txt
python -m tools.plot_neighbors --root runs/neighbors
```

[Use the movement analysis in a different habitat](../FRAMEWORK.md#measure-movement-across-births-and-deaths) · [Check overlap, identity changes and the intervention](../tests/test_neighbors.py) · [Verify that a harvest stays private](../tests/test_overlays.py)

---

**Related experiment** · [What makes a flock form?](pressures.md)
