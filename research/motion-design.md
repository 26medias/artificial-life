# Can a fast approach become a reason to move away?

[Artificial Life](../README.md) · [Plan 13 in the research log](README.md#13--can-an-animal-learn-to-avoid-speed-itself) · [Glossary of senses](../GLOSSARY.md#senses) · [Read the results](motion.md)

> A fast-moving object hurts an animal. When a different object moves just as fast, what should it do? The animal here can measure speed both when it sees something and when it touches it.

A creature is injured by an approaching surface. What changes on the next approach? The [first physical experiment](approach-design.md) made the consequences of contact depend on material. Speed mattered to interception. Here speed can itself predict injury, even across changes of material. A universal reflex to flee fast stimuli would miss many beneficial encounters.

## Physical experiment

Keep the same geometry, costs, balanced spectra, motor, training budget and actor-critic objective. Draw speeds continuously from 0.075 to 0.135 world units per tick. In the motion-dependent world, each life independently draws which side of 0.105 is beneficial. The other side causes injury. In a material-dependent world the consequences follow appearance as before. In a variable environment, draw one of these laws with equal probability at birth. The law is constant through a life. There is no warning or rule indicator and no reward for recognizing a category.

The original vision measures relative velocity at every visible surface. The body knows its own velocity. The additional receptor measures mean relative velocity at physical contact. For each surface in the image and for the contact signal, add own velocity, take the vector norm, and append the result and a presence bit to the material channels. In simultaneous contacts this gives the norm of the mean velocity. The shared encoder, tactile association and plasticity circuits now have access to an equivalent continuous speed on both sides of an encounter. This is a designed correspondence between the eye, proprioception and contact sensor.

| Fit | Source of consequences | Measurements in addition to the original channels |
|---|---|---|
| Optical | Speed | None |
| Coupled | Speed | Speed divided by 0.1, presence |
| Calibrated | Speed | Speed minus 0.1, divided by 0.02, presence |
| Variable | One of the two laws per life | Same as calibrated |
| Material | Material | Same as calibrated |

The calibrated reading is centered near the transition and spans a larger range. It encodes a useful scale chosen by the experimenter. Both transformations are continuous and invertible on visible surfaces. Neither provides an outcome label. With the presence bit a learned linear projection can transform one representation into the other. The optical policy has 14,006 parameters, the others 14,080. All use 1,168 private bytes. Use seeds 601, 607, 613, 617 and 619, 1,000 updates per fit and 256 lives of 96 ticks per update. Pair the draws and retain every fit. The coupled and calibrated fits start with identical network weights.

An engineering pilot on seed 593 informed this design. At 200 updates the coupled pilot was nearly indifferent to the first outcome. Mean cosine similarity of learned keys for the same material at speeds 0.085 and 0.125 was about 0.995. The memory merges at 0.9. Even when the material changed with speed, similarity was about 0.984. Rescaling improved the training return early in the second pilot. Neither pilot is included in the primary comparisons.

## One experience

Force rest through contact with a slow (0.085) or fast (0.125) stimulus. Adjust starting distance so both make contact on tick six. In the two branches of each comparison this first encounter is beneficial or injurious. Wait eight blank ticks. Return an object at distance 0.75 with independently chosen bearing. Cross both return speeds with familiar and new appearances. Match test geometry, noise and random motor draws.

Each cell's contrast is the difference in contact probability within 14 steps after benefit versus injury. Average over all eight cells, giving each contrast a positive sign if the speeds match and a negative sign otherwise. A value near one indicates strong speed-dependent anticipation. For the corresponding material score, sign the same contrasts according to whether appearances match. A policy can score zero by approaching everything, avoiding everything or responding indiscriminately to recent benefit.

Also measure expected radial propulsion before a new outcome, sideward movement and rest. Evaluate receding stimuli and unfamiliar speeds to separate motor choices from the mechanical effect of faster interception. A speed-sensitive decision under this law is evidence about the simulated motion contingency. It does not imply an emotion, an understanding of intent, or an innate fear of fast movement.

## Which rule is active in this life?

Force six contacts at fixed intervals. Draw four continuous spectra A through D. Let + stand for a gain and − for an injury, then repeat the entire test with all signs reversed. In one history the effects agree with appearance. In the other they agree with motion.

| Tick of contact | Sign | Material history | Motion history |
|---:|---|---|---|
| 6 | + | A fast | A fast |
| 12 | − | B slow | B slow |
| 18 | + | C fast | C fast |
| 24 | + | C slow | D fast |
| 30 | − | D fast | C slow |
| 36 | − | D slow | D slow |

Both branches have the same outcomes, timing, initial two experiences with A and B, most recent event and multiset of physical speed–material pairs. Angles and optical perturbations are paired by time. Only the middle order changes. A and B never appear at the other speed. After eight blank ticks, test **A slow** and **B fast**. Compare contact after the material history with contact after the motion history, with positive sign for the difference when material predicts benefit and negative otherwise. Average the two tests and two polarities in each paired world before estimating uncertainty. The score ranges from −1 to 1. A fixed strategy based only on speed or only on the past effect of the test material scores zero. Also retest A fast and B slow as familiar controls. These histories are interventions. A large contrast alone cannot establish explicit rule induction.

## Measurements and replication

Use 2,048 paired test worlds per policy. Keep seeds fixed across policies for free motion (853751), the single-contact test (829313) and the six-contact test (833057). Hold the controller fixed during all tests, allowing its private state to update. For the free runs report gains, injuries, movement and net outcome per life under each law. Also test a midlife reversal of the speed rule, completely unpredictable effects, independent drift and a slower motor. The slower and drifting conditions both use the speed rule.

On the single-contact assay, rerun the entire history with each of the following independently suppressed. These tests leave other pathways available.

- Recurrent state from the previous tick
- Endocrine state and secretion
- Retrieval of stored records
- Fast weights
- Optical velocity vectors, leaving any additional scalar reading intact
- Outcome feedback
- All private state carried over from previous ticks

Two sensor conflicts keep the object's physical velocity unchanged. Reflect just its scalar speed channel around 0.105, either for the first impact measurement or for sight on the return. The original optical velocity vectors remain accurate. A strong inversion after reflecting both channels in **separate** trials supports their use both at acquisition and retrieval. It cannot establish whether the same response would have developed with another sensor.

The speed sweep varies signed speed from −0.125 to 0.155 on a new material. Negative values move away. Compare initial motor expectation here since a receding object faster than the organism cannot be intercepted. A response to fast motion in both directions can be appropriate under the speed assignment law. It is insufficient to establish detection of imminent collision.

Inspect key similarities separately using 4,096 pairs of unit spectra, seed 862317. Change speed from 0.085 to 0.125, appearance to an independent draw, or both. Report mean cosine similarity and the fraction at or above the learned store's fixed merge threshold. This checks the representation used by the store, independent of whether the controller actually uses its readout.

The calibrated pilot had a large speed effect at two test speeds even when the material changed. It also moved away from a receding object of matching speed. This informed the direction diagnostics. The six-event histories are ordered and atypical. Even with high scores, check if a simple response to the most recent conflict or its timing could explain the behavior.

```bash
python -m alife.experiments.motion --device cuda --graph
python -m alife.experiments.evaluate_motion --device cuda
python -m tools.audit_motion runs/motion-eval
```

## Follow-up after inspecting the six-contact results

The original contrast was .425 for the five variable-environment fits. However, on previously unobserved combinations alone, benefit minus injury under the correct rule was −.150 for the material-consistent history and +1.000 for the motion-consistent history. Even coupled controllers trained only on the speed law produced a contrast of .227. A result above zero can reflect a weaker speed preference after contradictory evidence. Describing it as rule switching could overstate what the organism learned.

Test how the result depends on the order of evidence. Use all five fits from coupled, calibrated, variable and material training. Keep the two histories, the signs, the test time and probes defined above. For each of 1,024 fresh worlds (116003), assign matching draws across histories and apply a common permutation to both six-event schedules. Apply it to the outcome signs as well. Bearings and optical perturbations remain paired by time. Draw the permutation before testing. Use four orders.

- Repeat the original order on the new worlds.
- Put A and B first in random order and shuffle the remaining four events.
- Shuffle the four events involving C and D first. Then place A and B in random order. The final two experiences are identical in both histories.
- Shuffle all six events together.

Run each twice, also exchanging slow and fast in both the learning histories and the tests. This balances which material is experienced at the higher speed. Repeat both outcome polarities and test all four combinations of the two probe materials and two speeds as before. Allow all private state to update. The analysis uses contact within 14 ticks, with no new scoring signal during the tests.

Separately for each history, measure the probability of contact when the history's rule predicts benefit minus that probability when it predicts injury. Restrict the primary diagnostic to the **two crossed combinations**. The original contrast is the mean of those two signed history scores. Also report material preference at fixed speed and speed preference at fixed material, using all four tests. Here a positive material preference follows A's and B's experienced outcomes and a positive speed preference follows their experienced speeds. Compare the two histories on the same cues.

For the variable policies the question is whether both signed scores become positive. We expect at least some of the original effect to diminish when A and B come last. Report every training fit, averaging both physical orientations, and descriptive 95% percentile intervals over matched training indices (32,768 draws, 116017). Treat this as an exploratory check. Conditional contact preferences alone do not establish a representation of an abstract rule.
