# How much does a lookalike gain in a crowd?

[Artificial Life](../README.md) · [Study 39 in the research log](README.md#39--does-an-inviting-disguise-work-in-a-crowd) · [Glossary of worlds and bodies](../GLOSSARY.md#worlds-and-bodies)

> An animal with many neighbors has limited time to meet them. A costly encounter could hurt twice, once when the neighbor takes energy and again if the animal misses a chance to feed elsewhere. Here we can count both.

**A single neighbor with a selected marking took 34.5% more energy from an observer than its counterpart with a neutrally inherited marking.** When all four withdrawing neighbors wore markings from the same population, the extra amount the first one took fell by 75%. At the same time, the observer lost even more ground. Its largest cost came from receiving less energy from the four neighbors that could help it.

[Design](crowd-design.md) · [Simulation](../alife/experiments/crowd.py) · [Analysis](../alife/experiments/evaluate_crowd.py) · [Individual lives and estimates](../results/crowd/)

![Differences in transfers to one neighbor, the observer's income and the order of encounters](../results/crowd/crowd.png)

## A different test for the same inherited markings

In the [selection experiment](discovery.md), a navigator met two beneficial surfaces before a harmful one. Harmful surfaces had more offspring when the navigator made contact. Only their markings and a hidden trait could evolve. Some markings began to resemble the beneficial surface.

Here we gave those markings to bodies in a [shared physical environment](markings.md). A new navigator and eight neighbors started at random positions. Four neighbors moved in straight lines and offered energy during contact. The others moved the same way and tried to withdraw energy. All pumps had five ticks of recovery after use. Simultaneous contacts could divide a transfer between several bodies. All neighbors could interact with one another.

The navigator received an occluded view in 32 directions and feedback from its own body. It was free to approach or leave. It began with trained neural parameters and empty private memory. There were no scheduled encounters, deaths or births. The navigator was the only body that could change course in response to what it saw.

The four offering bodies all had the original beneficial marking. In **One**, the first withdrawing body had the inherited marking and three others had independent random marks. In **Four**, all four had marks from different members of the same population. Each assignment had its own matched control with 512 generations of neutral reproduction. The comparison includes all descendants, even those from populations that never evolved a close match. The word *selected* describes the ancestry.

## Did the first withdrawing body get paid?

Energy here is the amount taken from the navigator before a 10% loss in transit. A full withdrawal costs it .055. Contacts count ticks of physical overlap or passage. A contact can occur while a pump is recovering.

| Outcome in 256 ticks | One, selected | One, neutral | Four, selected | Four, neutral |
|---|---:|---:|---:|---:|
| Ever in contact with that body | 74.65% | 62.42% | 58.89% | 57.58% |
| Contact ticks with that body | 4.724 | 3.794 | 3.581 | 3.483 |
| Ever paid that body | 70.61% | 56.99% | 54.18% | 51.89% |
| Number of payments to it | 1.126 | .848 | .824 | .759 |
| **Energy paid to it** | **.05876** | **.04367** | **.04281** | **.03907** |
| Paid to all four | .19599 | .17954 | .16979 | .15858 |
| Received by navigator after losses | .29585 | .35332 | .24013 | .35342 |
| Navigator's operating costs | .12934 | .12964 | .12934 | .12965 |
| Navigator's net change | −.02949 | +.04414 | −.05900 | +.06518 |

The primary difference was +.01509 [.01386, .01613]. All five independently trained navigators paid more to the selected body on average. With four related markings, the difference was +.00374 [.00227, .00512]. The change in that difference was −.01135 [−.01226, −.01036].

There were two costs to the observer. With One it paid .01646 more to all four bodies and received .05747 less from the others. With Four it paid .01121 more and received .11329 less. Operating costs changed by less than .0004 in both cases. Lower income accounted for 78% and 91% of the decrease in net energy respectively. The experiment does not distinguish a loss of confidence in the helpful marking from changes in movement, timing and later opportunities.

## When did the first payment happen?

These percentages use every life as the denominator. A payment in a life without any gain counts in the first row. If the navigator never paid the tested body it counts only in the last row.

| First payment relative to first gain | One, selected | One, neutral | Four, selected | Four, neutral |
|---|---:|---:|---:|---:|
| Before | 18.81% | 18.93% | 18.44% | 16.64% |
| Same tick | .35% | .33% | .41% | .27% |
| After | 51.45% | 37.73% | 35.33% | 34.98% |
| Never paid | 29.39% | 43.01% | 45.82% | 48.11% |

Under One, the difference appeared almost entirely in payments following a gain, +13.71 percentage points [12.89, 14.59]. Under Four, the corresponding difference was +.35 points [−1.52, 2.58]. In that setting, more first payments happened *before* any gain, +1.80 points [1.02, 2.58]. An earlier loss to another body can already influence these choices. The sequence of events depends on the paths taken, so this timing alone cannot establish how the navigator learned.

## Does it depend on seeing the matching reference?

| Change | Extra amount paid to the first body, One | Four |
|---|---:|---:|
| Original | +.01509 [.01386, .01613] | +.00374 [.00227, .00512] |
| Replace the beneficial reference | +.00028 [−.00088, .00144] | −.00054 [−.00140, .00054] |
| Blank the visual marking channels | +.00015 [.00002, .00035] | +.00014 [−.00072, .00086] |
| Double mutation during inheritance | +.02082 [.01880, .02307] | +.00463 [.00166, .00716] |

Changing the marking on the four offering bodies to the next population's reference nearly removed the effect. So did blanking only the visual marking channels. In the latter case, the navigator can still feel markings during a transfer. A small residual is possible. Doubling the mutation size produced a larger average effect when only one withdrawing body carried a tested marking.

Each cell uses five observer fits and 1,024 worlds per fit, one for each member of 32 populations. The same starting draws are reused across conditions. Intervals are descriptive 95% percentiles over 32,768 paired resamples of **five fits**, seed 141031. Each fit stays with its own selection histories and starting worlds. Transfer to a new observer population and selection within this crowd remain open. The experiment gave every body ample energy, so the changes in income cannot establish a survival or reproduction advantage.

## Reproduce

Use the [framework installation](../FRAMEWORK.md), the published [trained observers](../results/navigation/policies/), [reference histories](../results/resemblance/) and [selected descendants](../results/discovery/).

```bash
python -m unittest tests.test_basin tests.test_crowd
python -m alife.experiments.crowd --device cuda --out runs/crowd
python -m alife.experiments.evaluate_crowd --out runs/crowd
python -m tools.plot_crowd --root runs/crowd
```

To audit the published data on CPU, use `python -m alife.experiments.evaluate_crowd --out results/crowd`. This recreates neutral inheritance, checks the source files, validates each record and recomputes the summary. The first 128 generations of ordinary neutral inheritance must match the original archive. The simulation also checks each tick's contact and transfer sums against the habitat, including simultaneous encounters. The published CUDA run used 80 batches of 1,024 worlds. All 16 batches for fit 503 reproduced exactly on a second run on the same GPU. Cross-device paths may differ. NumPy and Matplotlib are only needed for the plot.

---

**Related experiment** · [Can markings tell an animal which neighbors to approach?](markings.md)
