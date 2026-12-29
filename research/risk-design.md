# Can an injury teach a moving body when to risk another one?

[Artificial Life](../README.md) · [Plan 88 in the research log](README.md#88--can-hunger-make-a-moving-animal-risk-another-injury) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory) · [Read the results](risk.md)

> The animal needs both energy and health to survive. A meal can replenish the first while using up the second. We give two copies the same memory of an injury, then set one close to starvation and the other close to death from another wound.

One [moving controller](escape.md) learned to escape a returning harmful surface. Its [contact record](recall.md) carried most of the effect. A [different body](need.md) could sometimes accept a harmful meal when refusing would mean starvation. Here a single life must combine both problems. The body has to see an approach, remember the effect of a material and decide whether a collision is worth the risk.

## The body

Use a periodic square eight units across, a body of radius .085 and four discs of radius .115. The body can wait or propel itself .065 units in any of eight directions at each decision. Three discs initially drift on independent paths. One starts .9 ahead on a random bearing with a uniform sideways offset up to .22 in either direction and travels toward the launch area at .105 to .155 per step. Every eight decisions, replace the oldest disc with a new approach relative to the body's current position. A disc disappears on contact. Check collisions throughout each movement. Use 64 decisions per trial.

Draw four random six-band materials per life. Two happen to injure, independent of appearance, chosen afresh each life. Every contact supplies fourteen energy units. A harmful contact also removes eighteen units of integrity. Each decision consumes one energy unit and restores one integrity unit. Apply all effects before bounding the stores at 24 and 28 respectively. Zero in either kills the body. Draw initial energy uniformly from eight through 24, integrity from one through 28, independently. A simultaneous contact produces summed physical signals and the average tactile spectrum. No supervised example identifies a safe or dangerous material.

## The brain

Use the [earlier four-frame visual encoder](looming.md) without further training. The receptor has 64 rays, covers the full circle and reports the nearest visible material per ray within 2.2 units, with optical noise of .035 per band. The frozen encoder learned to reconstruct images and forecast touch in stationary bodies. Supply its local embedding and contact forecast. Do not supply disc boundaries, range, speed, launch schedules or an occupancy mask. A private associative store writes the last touched spectrum with the two measured food and injury pulses. It uses spectral similarity to read those records at each bearing.

Attention pools local visual embeddings and their recalled consequences for a neural regulator. It also receives the last pulses and the body's two reserve fractions. A learned network takes three such frames and its current concentrations to drive four channels. Retention, saturation and mutual inhibition act separately. The actor can use local vision, memory and the concentrations. Current reserves reach the actor through regulation only. A learned angular readout converts local signals to steering scores. The coefficients can favor any turn including movement toward or away from a bearing. No coefficient has a prescribed meaning.

## Pilot and decision to continue

Use visual encoder 159011 and training seed 197011 for development. Optimize the actor and critic on **time alive only**, one tenth per decision survived, with a small entropy bonus. There is no objective for contact, avoiding an injury, turning or any internal concentration. The physical world is outside differentiation. Try 400 batches of 128 fresh worlds, Adam at .002, gradient norm bound one, discount .97, trace .9 and entropy coefficient .005. Inspect training stability, agreement with the general engine, time alive and behavior after an experimentally matched encounter before deciding whether to change the schedule or model. Record revisions and report the pilot separately. Use separate initializations for any follow-up comparison.

## What would count as learning when to take a risk?

After a single controlled contact, let the same material return in a direct approach. Give copies of the individual either low energy and ample integrity or ample energy and low integrity. Measure actual contact within the next eight steps. Use the **change in contact probability from frail to hungry after injury, minus that change after a harmless meal**. Condition all four branches on the same starting scene and draws. This difference discounts a general tendency for hungry bodies to seek every contact. A positive change alone cannot show that memory of this material caused the choice. Compare a different returning material and remove access to recall, with all other sensory channels intact.

Also test unconstrained lives with multiple surfaces and natural reserves. Check that the organism actually benefits from any internal readings, memory and sensory dynamics it uses. Changes to a current reading, stored frame, drive and accumulated concentration are different interventions. The controller's architecture gives internal readings only one path to action. Demonstrating a role on that path would not establish that the body discovered a need for endocrine regulation, or that an internal signal has the subjective quality of fear.

## Controlled encounter used in the pilot

We set these details during the first training run, before testing the fitted policy. Use one disc at a time for this test. Force rest for eight steps. The first disc approaches from .25 away and touches on the first step. Both branches start at full reserves and the disc is consumed. Restore both reserves to full immediately after this forced contact, before the next sensory reading. Preserve the tactile spectrum, food pulse and any injury pulse. Keep normal maintenance after restoration. The remaining seven images are blank until the new approach.

At step eight replace the reserves with either (8 energy, 28 integrity) or (24 energy, 6 integrity). The prior history at this branch is identical. A new disc starts .9 away with a lateral offset from −.08 to .08, speed .105 to .155 and a random bearing. Match its appearance, trajectory and action draws in all four branches. Unopposed it will arrive within eight steps. With low energy, avoiding it for all eight is fatal. With low integrity, any harmful collision during that window is fatal. End observation after eight decisions. Count the first contact even if it kills the individual. The controller never senses the assignment.

In a novelty control the earlier disc has an independently drawn spectrum. The new disc remains visually identical across the comparison and is harmful in both novelty branches. For interventions during a familiar return, block reading the contact record in both routes, block it only for steering, block it only for the regulator or replace both reserve readings with half capacity. Keep the record and all earlier experience intact. Seven blank images clear the eye. A pulse may leave a trace in regulation, so blocking the record need not erase every consequence of the first contact.

## Follow-up after the pilot

The buffered pilot survived 39.87 of 64 steps over the last 25 training batches. In 256 new controlled CPU approaches (seed 197001, batch zero), hungry and frail copies contacted the familiar material 62 and 34 times after injury, 251 and 227 times after a harmless meal. The difference of differences was only 4/256. Removing recall or reserve readings gave zero. The first fit showed discrimination, but the short run gave little indication of greater sensitivity to need after an injury. Survival was still improving during the last training reports.

Extend to **1,200 batches** with the same optimizer, initialization and scene distribution. Do not tune the remaining seven pairs. Each uses a different frozen temporal eye and fresh steering and gland weights. Pair training seeds 197011, 197017, 197029, 197037, 197049, 197061, 197071 and 197079 to visual seeds 38,000 lower. Run three equally sized controllers per seed.

- **Buffered** uses the [reference four reservoirs](../alife/neural/regulation.py). The first two interact. Retention ranges from .58 to .96, uptake from .63 to .19.
- **Instant** keeps the same neural history and recurrence but uses the drive as the concentration directly, without passive retention, saturation from a previous level or inhibition.
- **Unfelt** retains the buffered system and substitutes .5 for both sensed reserve fractions throughout training and testing. It can still see the food and injury pulses after contact.

Evaluate new physical trials on CUDA, with actions sampled from the policy. Use eight batches of 128 lives per fit, using its training seed plus 1,000 and batch numbers 0 through 7. The free and controlled schedules have separate random streams. Draw once per body per step and reuse those draws for all interventions and controller modes within a match. Keep the pilot and the longer fit with its seed separate. Do not pool them with independent replications.

The primary estimate is the difference of differences specified above for the **buffered** controller after one remembered contact. In addition to the novelty and interruption tests, measure the change when only the visual temporal sequence is replaced by repeats of the current frame. Report each cell as well as the contrast. For free lives compare time alive, starvation, death by injury, contact and end survival. Block recall on both routes or one at a time, replace reserve readings with half capacity, remove visual history, blank the eye or silence all concentrations. The trained unfelt controller tests compensation through training, which a test-time interruption cannot capture. Use equal weights on the seven follow-up fits and 32,768 paired resamples of whole fits with seed 198201 for descriptive pointwise 95% intervals. Include the effect for every fit.

### Recreate the pilot

The [CPU pilot records](../results/risk/pilot-test/) also include 256 free lives. Time alive was 40.68 steps, compared with 38.44 with recall blocked, 38.04 with both readings clamped and 36.72 with the current image repeated. Removing recall only from steering reduced time to 38.21. Removing it only from the regulator gave 40.89. These are development results from one controller.

```bash
python -m alife.experiments.risk --out results/risk/pilot --modes buffered --seeds 197011 --pilot --audit
python -m alife.experiments.evaluate_risk --policies results/risk/pilot --out results/risk/pilot-test --pilot --reproduce
```

For the training run replace `--audit` with `--device cuda --graph --reproduce`. The second command regenerates the CPU decisions. Its `--audit` option instead rebuilds balances, time alive, death and paired comparisons from stored contacts and actions.

## Development check after longer training

[Replay the split at tick 11](https://26medias.github.io/artificial-life/inspect.html?record=risk.json&tick=11) · [Replay source](../examples/record_risk.py)

One buffered controller trained for 1,200 batches behaved differently from its 400-batch pilot. On the same 256 CPU approaches and action draws, it took the damaging meal much more often when hungry. The gap after a harmless meal stayed small. Each cell counts contacts out of the number of approaches in that row. The last column subtracts the harmless gap from the injury gap in percentage points.

| Buffered fit 197011 | Trials per cell | Injury, hungry | Injury, frail | Harmless, hungry | Harmless, frail | Difference of gaps |
|---|---:|---:|---:|---:|---:|---:|
| [400 batches](../results/risk/pilot-test/buffered-197011.json.gz), CPU | 256 | 62 | 34 | 251 | 227 | +1.56 |
| [1,200 batches](../results/risk/extended-test/buffered-197011.json.gz), same CPU trials | 256 | 244 | 17 | 256 | 238 | +81.64 |
| [1,200 batches](../results/risk/evaluation/buffered-197011.json.gz), new CUDA trials | 1,024 | 967 | 71 | 1,024 | 966 | +81.84 |

In the new trials, changing the material reduced that difference to −0.10 points. Blocking the motor system’s access to the record gave −0.29 points. Blocking only the regulator’s access left +87.21 points. In free lives the intact individual averaged 49.45 steps, compared with 47.79 without recall and 40.03 with fixed reserve readings. These observations come from one training seed. They cannot tell us how often this behavior develops.

In the replay the organism had to keep still until tick 8. The two copies then took the same first three actions. At tick 11 inspect bearing 208.125°. Both retrieve 0.89903 on the injury channel. The left copy moves down and the right moves right. At tick 14 the left copy has two energy units remaining. Contact feeds and injures it. Both copies survive the test. If we prevent the vulnerable copy from reading the record at the return, it dies at tick 15. We selected the first of 64 pairs meeting these survival conditions in a separate CPU sample, seed 198301. The replay illustrates the mechanism and does not enter the table.

```bash
python -m alife.experiments.risk --out results/risk/policies --modes buffered --seeds 197011 --audit
python -m alife.experiments.evaluate_risk --out results/risk/extended-test --repeat-pilot-scenes --reproduce
python -m alife.experiments.evaluate_risk --out results/risk/evaluation --modes buffered --seeds 197011 --audit
python -m examples.record_risk
```

The second command repeats the pilot scenes with the longer fit. For the CUDA trials, replace `--audit` with `--device cuda --reproduce`. For the [policy](../results/risk/policies/buffered-197011.json.gz), also add `--graph`. Replay generation writes a local recording in `runs/risk-view`.
