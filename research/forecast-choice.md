# Can a body learn which memory to trust before it needs a route?

[Artificial Life](../README.md) · [Study 96 in the research log](README.md#96--can-an-animal-tell-which-kind-of-memory-will-help-it-navigate) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory)

> A navigator has three ways to remember a place, from the current sensation alone to a record of how it got there. Before it gets hungry it can already check which kind of memory predicts what it will sense next.

Its own sensory predictions told it something about its surroundings. Using those predictions to choose a memory led to a meal in **55.51%** of tests. Always using the current sensation succeeded in **56.85%**. That simpler choice won on every one of twelve fits. The largest loss came when about half as many textures as places were available.

[Design before the new worlds](forecast-choice-design.md) · [Private selector](../alife/neural/forecast_choice.py) · [Forecasts, commands and consequences](../results/forecast-choice/) · [Estimates](../results/forecast-choice/summary.json)

![With distinct textures the body chose the current reading every time. With twelve available textures it usually chose a longer history, losing over twenty points in the volume.](../results/forecast-choice/forecast-choice.png)

## One decision before hunger

The [previous study](context.md) showed that remembering the last movement can help distinguish places or make the same place look new. Here each body kept three memories with 32 records apiece. Every memory saw the same sequence of 192 randomly chosen commands and their sensory consequences.

- **Current** used the local sensory code.
- **Reading** included the preceding code as well.
- **Arrival** added the movement that connected those two readings.

Each memory predicted the next sensory code from the last record of that movement. A match earned one point, a miss lost one, and a missing prediction scored zero. Matching used cosine similarity of at least 0.96. Each individual kept its own counts. Neither the site number nor the intake entered the forecast score.

After exploration, we emptied a store and let the highest scoring memory direct the next six movements or until the store was full. Ties favored current, then reading. A copy needed the other nutrient. The same memory won in both copies. We supplied the options, score, tie rule and planning algorithm. The sensory encoders had been fitted on separate readings. The routes and prediction histories formed within each life.

## Which memory helped?

Each cell gives the percentage of tests in which the body refilled within six movements. The three fixed alternatives had 32 slots each. The last column gives the most successful single 96-slot key type across the full mixture. It has the same number of slots as the three smaller memories together. Key widths, computation and forecast storage differ.

| Body | Textures | Selected | Current | Reading | Arrival | Arrival, 96 |
|---|---|---:|---:|---:|---:|---:|
| Plane | Distinct | 98.88 | 98.88 | 32.11 | 32.06 | 88.18 |
| Plane | Twelve | 32.44 | 43.18 | 32.65 | 31.51 | 75.05 |
| Plane | Four | 31.07 | 24.98 | 29.35 | 31.27 | 47.15 |
| Volume | Distinct | 99.24 | 99.24 | 28.19 | 27.90 | 63.09 |
| Volume | Twelve | 29.28 | 50.65 | 29.28 | 27.75 | 62.48 |
| Volume | Four | 26.81 | 25.18 | 30.35 | 26.87 | 46.32 |
| Network | Distinct | 99.24 | 99.24 | 40.84 | 39.83 | 96.24 |
| Network | Twelve | 41.39 | 44.09 | 42.45 | 38.98 | 85.03 |
| Network | Four | 41.28 | 26.22 | 34.78 | 41.50 | 51.60 |
| All | All | 55.51 | 56.85 | 33.33 | 33.07 | 68.35 |

Averaged over all settings, **current** was the best fixed small memory in every fit. The primary difference, selected minus best fixed 32, was **−1.34 percentage points** with a paired 95% interval of **[−1.71, −0.94]**. The best fixed 96 was always **arrival**. That difference was −12.84 points [−13.37, −12.34]. Taking the best fixed result within each fit gives the comparison access to the outcomes. Here the winners were also the same across the fits.

The benefit depended on the body. Relative to using current, selecting a memory gained 4.12 points [3.33, 4.99] in the network, lost 1.55 [0.82, 2.28] on the plane and lost 6.58 [5.66, 7.56] in the volume. These averages weight each texture setting equally.

## How could the score go wrong?

With twelve textures, the current reading allowed a prediction after 77.63% of exploratory moves. It was often wrong. Arrival rarely predicted anything. Its few successes were enough to beat a negative score. The planner using that more cautious memory then had few known departures to consider.

| Textures | Memory | Hit | Miss | Forecast made | Chosen |
|---|---|---:|---:|---:|---:|
| Distinct | Current | 53.53% | 1.24% | 54.77% | 100.00% |
| Distinct | Reading | 9.49% | 0.18% | 9.67% | 0.00% |
| Distinct | Arrival | 8.98% | 0.03% | 9.01% | 0.00% |
| Twelve | Current | 35.44% | 42.18% | 77.63% | 3.97% |
| Twelve | Reading | 13.78% | 7.45% | 21.23% | 30.96% |
| Twelve | Arrival | 9.35% | 1.34% | 10.70% | 65.07% |
| Four | Current | 34.74% | 56.09% | 90.83% | 0.30% |
| Four | Reading | 30.56% | 39.20% | 69.77% | 2.25% |
| Four | Arrival | 16.67% | 10.60% | 27.27% | 97.45% |

Hit, miss and forecast rates all use every exploratory movement as the denominator. Choice rates use all individuals. Percentages are rounded separately.

Counting hits alone gave 57.47% success. The registered hits-minus-misses score trailed it by 1.95 points [1.56, 2.35]. Using only the first 16 movements to choose gave 56.50%, and using the first 64 gave 55.73%. In each comparison all three memories still learned from all 192 movements. We evaluated these alternative choices from the corresponding forced actions in the same world.

## Did the individual pick a better memory for its own world?

Give each body the same chance of using each memory that we observed for its body type and encoder. Assign that choice independently of the individual's own experience. The expected result was 41.35% success. Choosing from experience gained **14.17 points** [13.99, 14.34]. This comparison mixes texture conditions. It can reward distinguishing distinct textures from repeating ones.

After seeing this result, we added a stricter check. Preserve the choice frequencies within **each body, encoder and texture setting**. Multiply each frequency by the success rate for forcing that memory in that setting, then add the three products. The expected success rose to 55.44%. Now the advantage of using the individual's own forecasts was **0.07 points** [−0.06, 0.19]. We found little evidence of a gain from matching a choice to the particular world beyond the texture setting. No setting label was available to the learner. Both comparisons use exact expectations over the recorded alternatives.

## Replication

The primary differences in percentage points for encoders 207101–207112 were

```text
−1.37  −1.78  −1.43  −0.17  −2.21  −0.63
−1.52  −1.41  −2.15  −0.95  −0.24  −2.19
```

Each fit used 256 fresh layouts per body. Textures changed on the same layouts and exploration paths. Average the two needs before averaging worlds and weight each of the nine settings equally. Intervals use 32,768 paired resamples of twelve whole fits. They are pointwise. All comparisons beyond the primary one are exploratory. The within-setting assignment was added after inspecting results. This is a new sample of worlds with the original [route encoders](routes.md).

The [observer](../alife/analysis/forecast_choice.py) reconstructs the score, movement and stores, and verifies that the deployed choices and actions agree with forcing the winning memory. We repeated the simulation on CPU, recovering the recorded judgments and actions. The extra analysis left every original fit measurement unchanged. The archived summary includes both assignment controls.

```bash
python -m unittest tests.test_forecast_choice
python -m alife.experiments.forecast_choice --out results/forecast-choice --audit
python -m alife.experiments.forecast_choice --out results/forecast-choice --reproduce
python -m tools.plot_forecast_choice
```

Use the [repository environment](../README.md#reproduce) and include `results/routes` and `results/forecast-choice`. The [next study](sustenance.md) lets consequences for the body change its preference over a continuous life.

---

**Related experiment** · [Can an animal learn from meals which route memory to use?](sustenance.md)
