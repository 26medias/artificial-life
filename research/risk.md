# Can an injury teach a moving body when to risk another one?

[Artificial Life](../README.md) · [Study 88 in the research log](README.md#88--can-hunger-make-a-moving-animal-risk-another-injury) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory)

> The animal needs both energy and health to survive. A meal can replenish the first while using up the second. We give two copies the same memory of an injury, then set one close to starvation and the other close to death from another wound.

**After one injury, a hungry body made contact again in 83.73% of trials. A vulnerable copy did so in 9.36%.** Hunger also made the body pursue harmless meals more often. Accounting for that difference leaves an extra **50.38 percentage points** of sensitivity to need after injury. The effect nearly disappeared when the motor system could no longer read the contact record.

[Design and development](risk-design.md) · [Replay the split](https://26medias.github.io/artificial-life/inspect.html?record=risk.json&tick=11) · [Brain](../alife/neural/risk.py) · [Physical world](../alife/habitats/risk.py) · [Data for every trial](../results/risk/evaluation/)

![Contact rates for copies with different needs, the interaction after memory interventions and changes in time alive in a world with several surfaces.](../results/risk/risk.png)

## One encounter, four futures

The body sees a full circle through 64 noisy rays and a [frozen encoder](looming.md) that learned to reconstruct the scene and predict contact. In each life we draw four new six-band materials and randomly assign which two cause injury. All supply energy. Nothing in the appearance of a new material identifies its effect. The body remembers a touched spectrum together with measurements of intake and damage. On later sightings it can recall those measurements by spectral similarity.

A three-frame neural regulator receives visual features, recalled consequences, contact signals and both reserve fractions. It drives four concentrations with separate retention, saturation and inhibition. Steering can read those concentrations, the local visual features and the recalled consequences. The two current reserve levels reach it only through regulation. We supplied these paths and trained the neural weights across lives on time alive, with an entropy bonus. There is no instruction to flee, make contact, change a concentration or favor any bearing.

For a test, hold the individual still for eight steps. A disc touches it at the first step. Compare an injury with a harmless meal of the same appearance. Restore both reserves after contact. Preserve the record and all other private state. Let the material return on a matched approach. Just before release give one copy eight energy units and full integrity, the other full energy and six integrity units. The hungry copy will die without a meal within eight decisions. The vulnerable one will die if it touches the harmful material in that window. Count the first contact even if fatal.

| Prior contact | Hungry | Vulnerable | Hungry minus vulnerable |
|---|---:|---:|---:|
| Injury | 83.73% | 9.36% | +74.37 points |
| Harmless meal | 99.97% | 75.98% | +24.00 points |

The difference between the two gaps was **+50.38 points** with a 95% interval of **[21.51, 76.69]**. Each of seven independently trained controllers contributed 1,024 matched approaches per cell. We average within each fit first. All differences use the unrounded rates.

| Training seed | 197017 | 197029 | 197037 | 197049 | 197061 | 197071 | 197079 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Extra gap in points | +78.61 | +12.11 | +81.35 | +71.19 | −12.11 | +93.46 | +28.03 |

The one negative case matters. In fit 197061 the vulnerable copy contacted only 27.73% of harmless returns. Its reluctance to touch even a harmless material made the hunger gap larger after safe meals than after injuries. Across fits we see different ways to manage the same survival problem.

## Which information changes the choice?

Keep the first experience and all current senses intact except for the named change. In the different-material comparison we vary the earlier spectrum while holding the returning disc and path fixed. In that test the returning disc is always harmful.

| Intervention | Extra gap after injury, percentage points |
|---|---:|
| Intact | 50.38 [21.51, 76.69] |
| Earlier contact with another material | 0.46 [0.14, 0.75] |
| Block all recall on return | 0.31 [0.03, 0.60] |
| Block recall only at steering | 3.32 [−0.28, 7.65] |
| Block recall only at the regulator | 51.42 [24.41, 76.38] |
| Clamp both reserve readings on return | 0.00 [0.00, 0.00] |
| Repeat the current image in the visual history | 49.16 [22.73, 73.10] |

The paired reduction from blocking recall at steering was 47.06 points [16.81, 75.20]. Blocking it at the regulator gave −1.05 [−3.56, 1.24]. The direct route from the learned contact record to steering carried most of this effect. The regulator still provided current need. Small effects after blocking recall can remain because an injury can also change concentrations before the return.

Two other controllers trained on the same task help interpret this finding. The **instant** version still used three frames and recurrent feedback but replaced passive dynamics with direct neural output. It gave a gap of 65.79 points [48.17, 80.96]. The **unfelt** version saw constant half-full readings for its stores throughout training and testing. It still distinguished injury from harmless contact, touching 8.11% and 99.76% of returns respectively. Its hungry and vulnerable copies chose identically. The task supports conditional avoidance with either form of regulation. It cannot establish that passive kinetics are necessary, or that avoidance comes with a subjective feeling of fear.

## A whole life with several surfaces

In the training habitat four surfaces can move at once, disappear on contact and return from new bearings. The individual moves freely from birth. Count steps survived out of 64, excluding the fatal decision, and contacts including any that kill the body.

| Controller | Steps alive | Alive at end | Starved | Died of injury | Meals | Injurious meals |
|---|---:|---:|---:|---:|---:|---:|
| Buffered | 49.78 | 65.16% | 10.03% | 24.80% | 4.19 | 1.79 |
| Instant | 51.30 | 68.44% | 8.41% | 23.14% | 4.10 | 1.79 |
| Unfelt | 40.84 | 46.08% | 18.44% | 35.48% | 3.99 | 1.60 |

The buffered version lived 8.94 steps longer than the unfelt version [6.98, 10.45] and 1.52 steps less than the instant version [0.18, 3.61]. Training with access to internal signals helped here. The response to turning a channel off after training was often different.

| Information removed after training | Buffered | Instant | Unfelt |
|---|---:|---:|---:|
| All recall | 1.02 | 0.16 | 4.51 |
| Recall at steering | 1.22 | 0.19 | 5.10 |
| Recall at the regulator | 0.01 | −0.07 | −0.04 |
| Current reserve readings | 20.29 | 28.53 | 0.00 |
| Earlier images | 4.56 | 5.07 | 6.56 |
| All vision | 14.92 | 16.49 | 5.89 |
| Concentrations | 18.27 | 20.47 | 0.78 |

Cells give intact minus interrupted time alive. A large effect in a controlled return need not matter as much over a whole life. For the buffered controller, blocking recall cost just 1.02 steps [0.42, 1.92] while losing earlier images cost 4.56 [3.46, 5.65]. Other surfaces can become available and the individual might never meet a familiar material again. The [next test](after-hunger.md) asks what remains when the need itself has passed.

## Reproduce

All 24 full training histories and their fitted weights reproduced on the original RTX 3080. We also repeated the free movement, controlled return, recovery, scattered food and competition tests against the archived choices. Replay on another hardware or software configuration can differ.

We extended training from 400 to 1,200 batches after [the first pilot](risk-design.md#follow-up-after-the-pilot). All development trials with seed 197011 are separate, including [the recorded example](risk-design.md#development-check-after-longer-training). The other seven fits each use an independently trained visual encoder and new gland and steering weights. Every intervention uses matched draws by time and individual. The pointwise intervals resample entire fits 32,768 times. The primary comparison was the buffered difference of gaps. Other contrasts are exploratory.

Use the [repository environment](../README.md#reproduce) with [visual encoders](../results/looming/policies/), [policies](../results/risk/policies/) and [measurements](../results/risk/evaluation/). The audit checks fitted parameters and training logs, reconstructs reserve balances and deaths from contacts and verifies the matched decisions up to the first distinguishing feedback. Reproduction also runs the physics and policy again.

```bash
python -m unittest tests.test_risk tests.test_evaluate_risk tests.test_risk_recording
python -m alife.experiments.risk --out results/risk/policies --audit
python -m alife.experiments.evaluate_risk --out results/risk/evaluation --audit
python -m tools.plot_risk
```

On the original CUDA setup use `--device cuda --graph --reproduce` in place of the first `--audit` and `--device cuda --reproduce` for the second. Commands for the pilot and CPU replay appear in the [design](risk-design.md).

---

**Related experiment** · [How long does a creature keep acting hungry after a meal?](after-hunger.md)
