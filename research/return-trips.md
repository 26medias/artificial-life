# Can a beetle change an old habit after a failed trip?

[Try it with Hazel](https://26medias.github.io/artificial-life/again.html) · [Inside the brain](../DETOUR.md#carry-a-result-into-another-trip) · [Plan written before the follow-up](return-trips-design.md) · [Research log](README.md#118--can-a-beetle-change-an-old-habit-after-a-failed-trip)

For four trips the bottom path leads to a berry. Before trip 5 we make that log too long. The beetle follows it and goes hungry. Put it back where it started with fresh energy. **Would it try the other side?**

Some did. To find out why, we gave a second copy of the same beetle a false report of dinner. No extra food. No change to its legs. Just a different signal to the three numbers it could remember.

<a href="https://26medias.github.io/artificial-life/again.html#memory">
  <picture>
    <source media="(max-width: 680px)" srcset="../results/guide/narrow/hazel.png">
    <img src="../results/guide/hazel.png" alt="Hazel&#x27;s real miss changes three memory values. The next trip goes around the top and reaches food in 103 steps. Telling the same brain it ate produces a second walk around the bottom and another missed meal.">
  </picture>
</a>

[Watch both copies.](https://26medias.github.io/artificial-life/again.html#memory) The real miss changes the first turn from 26.7° left to 5.6° left. The copies can’t even touch the logs yet. Both start with identical readings of scent and touch. The difference comes from the report of the previous trip.

Hazel was an early test case, chosen for the clear reversal. The comparison below excludes all three early pairs.

## Why give them another chance?

In [the first experiment](detours.md) all 24 brains could reach the berry when both routes were short. When only their less familiar route was short, none did. Each trial started with a blank brain state.

A memory could help. It could also keep an animal following a route that used to work. We trained 24 new pairs of brains to find out which environment favors which response.

- **Steady ground.** The same side stays short for six trips in a row.
- **Changing ground.** Training starts the same way. After 300 rounds, each new trip within a sequence has an 18% chance of swapping which side is short. We give the brain no warning.

Partners start with the same 85 random numbers. Both can sense the wood with their feelers, smell the berry through it, feel a blocked step and turn. Both can remember a meal or a miss. Faster meals score slightly more. No reward for switching, repeating or taking one side.

## What happened on new ground?

Each brain tried **256 new clearings** with both possible starting sides, for 512 starts. The two groups each have 24 brains. A percentage for one trip counts meals reached out of 12,288 possible. We compared each network with its partner on the same tests.

![Two training groups before and after a terrain swap and the outcomes for all 24 pairs. Brains trained on steady ground have an early advantage. Those trained with changes eat more after the swap. Five of these winners get exactly the same meals even when memory is cleared.](../results/return-trips/return-trips.png)

Read the left plot from trip 1 to trip 12. Both groups struggle on the first changed trip. The green line recovers much sooner. On the right, each vertical line joins two brains that started training together. A green dot above an orange square means the one trained with changes reached more meals. [Pick a pair to watch.](https://26medias.github.io/artificial-life/again.html#exceptions)

| Test | Steady training | Training with changes |
| --- | ---: | ---: |
| Before a swap, trips 2–4 | 80.7% | 62.6% |
| First walk on changed ground, trip 5 | 8.4% | 25.0% |
| **Next three visits, trips 6–8** | **33.2%** | **61.6%** |
| Later visits, trips 9–12 | 42.0% | 60.9% |
| Leave the ground alone, trips 6–8 | **83.7%** | 66.3% |
| Swap before trips 3, 6 and 9. Measure trips 4, 7 and 10 | 34.0% | 62.8% |

**The planned comparison** was trips 6–8 after a single swap. Changing the training ground helped in **21 of 24 pairs**, by an average **28.42 percentage points**. For a sense of the uncertainty, resampling entire pairs gives a 95% interval from 19.93 to 36.80 points. This measures variation between training runs on the same test clearings. Different kinds of ground could give different results.

Steady training won in pairs 5, 7 and 15. In [pair 15](https://26medias.github.io/artificial-life/again.html?pair=361015&training=steady&trip=6), the steady network reached 97.3% of meals after the swap, compared with 87.5% for its partner. Across the whole group, keeping the ground unchanged gave steady training a **17.4 point advantage**. That matters for anyone choosing how to train a creature for a world that rarely changes.

## Did the last miss actually matter?

We changed the message **after trip 5** to “meal” whether or not the beetle ate. Only the ones that missed got a false report. The first five actual walks stayed identical. Scores count only real meals.

| What reached memory after trip 5? | Steady group eating on trip 6 | Changing group eating on trip 6 |
| --- | ---: | ---: |
| Real outcome | 22.9% | 64.9% |
| Always report a meal | 9.9% | 37.0% |

For the changing group, accurate feedback helped by 27.90 points on average, with a paired interval from 16.94 to 39.20. It helped 13 networks, made no difference to the meal rate for eight and hurt three. Across all 12,288 starts, 3,894 reached dinner only with the accurate signal. For 466 the false signal worked better.

A closer look after the planned analysis singled out histories like Hazel’s. In 7,222 starts the changing group ate on trip 4 and missed on trip 5. On trip 6, **3,352** of those reached food with the true report. Just **229** reached it after a false meal report. These counts describe a selected subset, so we keep them separate from the main comparison.

## Could a beetle win without making use of memory?

Yes. We repeated the same swap but cleared the three slow values between **every** trip. This restores a first walk on whatever ground is present. It leaves intact the four values that guide steps during that walk.

| Trips 6–8 | Steady training | Training with changes |
| --- | ---: | ---: |
| Keep memory | 33.2% | 61.6% |
| Erase between trips | 48.8% | 49.1% |
| Contribution of memory, in percentage points | −15.63 | +12.54 |
| Paired interval | −24.82 to −5.74 | +6.49 to +18.60 |

**Five of the 21 winners** got exactly the same meals and misses in all 6,144 walks apiece with memory kept and erased. They scored 50% in the main comparison. [Beetle 2](https://26medias.github.io/artificial-life/again.html?pair=361002&trip=6), 11 and 23 succeeded whenever the short path was at the bottom. [Beetle 13](https://26medias.github.io/artificial-life/again.html?pair=361013&trip=6) and 14 succeeded whenever it was at the top. Their partners did worse. The check compares which meals they reached. It allows different turns and arrival times.

A win against a partner can come from having a less costly habit. To show that a memory matters, we also need to see what changes when we intervene on it.

## What carries over?

The body supplies just one outcome at the end of each walk. The [slow network](../alife/neural/feedback.py) combines that outcome with three old values. Twelve learned weights mix the three new values into the four steering neurons' biases. Everything else starts over, including the energy budget, the fast neurons and the position of the beetle and berry.

We trained the connections before the test by trying variations and keeping better scorers. During the twelve trips, the **private values** change. The connections stay fixed. Training included only six trips per sequence. [See the equations, schedules and selection procedure.](return-trips-design.md)

There are two complementary alternatives, one reliable smell and a free ride home. The animal could change its preference after a miss without knowing where it is, constructing a map or planning a path. We haven't shown that the same mechanism works in a continuous life or when there are several causes of failure. What happens if a missed meal is simply bad luck?

## Reproduce the comparison

[Network records](../results/return-trips/controllers/) · [Every trip](../results/return-trips/trials.json.gz) · [Per-pair measurements](../results/return-trips/paired.csv) · [Timelines](../results/return-trips/timelines.csv) · [Group summary](../results/return-trips/summary.json)

For a single creature, use [the JavaScript example](../examples/return-trips.cjs) or the [Python engine](../examples/return_trips.py). To check all results, use a full checkout, [the Python setup](../README.md#reproduce), Node 24 and the packages in `requirements-figures.txt`.

```bash
node examples/return-trips.cjs
python -m examples.return_trips
python -m alife.experiments.return_trips --mode audit --out results/return-trips
python -m alife.experiments.evaluate_return_trips --root results/return-trips --check
python -m tools.return_trips_report
python -m tools.plot_return_trips
python -m tools.export_return_trips --check
node tools/check_return_trips.cjs
python -m unittest tests.test_return_trips
node --test tests/return-trips.test.cjs
```

Each compressed training record stores the settings, selected variant in every group and round, a checksum of all first-arrival times, final selection scores and winning weights. The CPU audit rebuilds the weights from those choices and reevaluates the final selection. It does not rerun training. The evaluation verifies the common 300-round prefix for each pair. It replays all five tests in double precision and checks that interventions leave earlier walks alone.

The independent JavaScript replay agreed with Python on every meal, miss and first-arrival step across **1,658,880 trips**, including the development runs. This check does not require identical intermediate floating-point values. In `trials.json.gz` each base64 string decodes to 12 rows of 512 one-byte arrival times. Zero means no meal. The first 256 columns start with the bottom short, the rest with the top short. In `paired.csv` the columns from `before` through `repeated` are percentages, from `erasure_changes` through `then_ate_six_false` are counts and `difference_points` is the paired difference in percentage points.

Both complete runs on the RTX 3080 agreed on all 54 training records, including the checksums. On a different computer small differences in a turn can change later selection. To repeat the search into a separate directory, run the following.

```bash
python -m alife.experiments.return_trips --device cuda
python -m alife.experiments.return_trips --device cuda --mode repeat
python -m alife.experiments.evaluate_return_trips
python -m tools.return_trips_report --root runs/return-trips
python -m tools.plot_return_trips --root runs/return-trips
```
