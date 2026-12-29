# After an injury, what made the next approach dangerous?

[Artificial Life](../README.md) · [Study 13 in the research log](README.md#13--can-an-animal-learn-to-avoid-speed-itself) · [Glossary of senses](../GLOSSARY.md#senses)

> A fast-moving object hurts an animal. When a different object moves just as fast, what should it do? The animal here can measure speed both when it sees something and when it touches it.

[Protocol and pilots](motion-design.md) · [All 25 policies](../results/motion/policies/) · [Controlled encounters](../results/motion/evaluation/) · [Evidence order](../results/motion/order/)

[Watch a fast return](https://26medias.github.io/artificial-life/inspect.html?record=motion-fast-601.json) · [Watch a slow return](https://26medias.github.io/artificial-life/inspect.html?record=motion-slow-601.json)

**One contact could reverse a body's response to speed, even when the next surface looked different.** After injury from a fast surface, trained individuals withdrew from a new fast surface and approached a slow one. Changing the first outcome to a benefit reversed both decisions. They could also withdraw from a fast surface moving away. This is a learned association with speed. It gives weak evidence about recognizing an imminent attack.

![Contact depends on which feature matches, a sweep through approach and retreat speeds, and net outcomes in freely moving worlds](../results/motion/movement.png)

## Why the senses mattered

In each speed-dependent world, a new draw decides whether speeds above .105 predict injury or benefit. The slower half predicts the opposite. There is no universally dangerous speed, surface, direction or appearance. The simulation supplies moving surfaces and the consequence law. A modular network learns a policy through reinforcement training. During tests its shared weights stay fixed and private state can change.

The optical controller can see relative velocity and sense its own motion. It has no matching scalar at contact. The coupled body measures speed in the same frame when looking and touching. It combines the relative velocity with its own velocity and takes the magnitude. The calibrated body also centers and scales this measurement using constants near the division between consequences. The [sensor design](motion-design.md) makes a useful correspondence available. It never transmits a speed category, consequence, object identity or cue priority.

For each design we trained five policies with paired seeds. In a controlled test each body experiences a slow or fast contact, waits eight blank ticks and sees one of four speed and appearance combinations. Compare probability of contact within 14 ticks after benefit versus injury. For the speed score give this difference a positive sign on returns with matching speeds and a negative sign otherwise. For the appearance score do the same with matching appearances. A fixed response to benefit irrespective of what returns scores zero on both.

| Training and body | Speed score | Appearance score | Free, speed law | Free, material law | Free, mixed |
|---|---:|---:|---:|---:|---:|
| Speed, optical | .000 | −.003 | −.320 | −.245 | −.281 |
| Speed, coupled | 1.000 | .000 | 2.943 | −.306 | 1.282 |
| Speed, calibrated | 1.000 | .000 | 3.177 | −.251 | 1.440 |
| Either law, calibrated | .993 | .007 | 2.605 | .748 | 1.642 |
| Material, calibrated | .002 | .924 | −.410 | 1.982 | .775 |

Free outcomes are gains minus injuries and movement costs per 96-tick life. Mixed worlds draw one law per life. Each cell averages 2,048 worlds per fit, then the five fits. The optical fits failed on this protocol. Their access to velocity in the image leaves open whether a different network or training budget could solve it without a matched tactile measurement.

The calibrated speed policies averaged 4.14 gains, .68 injuries and movement on 72.5% of ticks under the speed law. Net return fell to 1.497 after reversing the mapping halfway through a life, .216 when surfaces traveled in independent directions and −.260 for unpredictable outcomes. Reducing thrust to .04 left 2.845 net units. A high score after a single controlled contact does not guarantee success when the world changes.

## How the body used the cue

After a fast contact, a new surface can return at an unfamiliar speed. Positive radial propulsion means initial motion toward it, measured before a new outcome. Negative stimulus speed means the surface travels away.

| Signed speed | After benefit | After injury | Contact after benefit | Contact after injury |
|---|---:|---:|---:|---:|
| −.125 | +.957 | −.171 | .000 | .000 |
| .085 | −.570 | +.962 | .000 | 1.000 |
| .1025 | −.569 | +.962 | .000 | 1.000 |
| .105 | +.086 | +.225 | .660 | .770 |
| .1075 | +.963 | −.577 | 1.000 | .000 |
| .125 | +.963 | −.576 | 1.000 | .000 |
| .155 | +.963 | −.573 | 1.000 | .001 |

The transition was sharp around .105. With the fast receding surface the direction of the decision still depended on experience, even though neither response could make contact. Future tests of anticipatory fear need to vary the likelihood of harm independently of how fast something moves. A [turning pursuer](pursuer.md) also exposes the difference between an appropriate-looking movement and survival.

In separate tests we reflected the scalar speed around .105 at **first contact alone** or in **return vision alone**. The physical movements and the original optical vectors stayed correct. Both interventions changed the calibrated speed score from +1.000 to −1.000. Suppressing the original optical motion vectors while preserving the scalar gave .986. The behavior relied on the matching channels on both sides of contact.

| Suppressed throughout | Calibrated speed score | Coupled speed score | Mixed speed score | Material appearance score |
|---|---:|---:|---:|---:|
| Nothing | 1.000 | 1.000 | .993 | .924 |
| Private fast weights | .012 | .496 | .408 | .555 |
| Episodic retrieval | 1.000 | 1.000 | .993 | −.055 |
| Endocrine drive and state | 1.000 | 1.000 | .991 | .868 |
| Recurrent carryover | .994 | .955 | .794 | .575 |
| Outcome feedback | .000 | .000 | .000 | .000 |

The stored address vectors were themselves sensitive to speed. Across 4,096 pairs per calibrated speed fit, changing only the speed from .085 to .125 gave mean cosine similarity −.999. Changing only appearance gave +.9997. Yet the controller performed just as well with episodic retrieval blocked. Inspecting what a store contains and intervening on whether a controller can use it answer different questions.

## Does it discover which rule applies?

This is harder. In a six-contact test two histories have identical outcome sequences and the same collection of physical events. Changing the order of two events makes the history consistent with either material or speed. Initial experiences with A fast and B slow are shared. The new tests are A slow and B fast. The two rules predict opposite outcomes. Both polarities are tested.

The mixed policies had a promising **.425** average contrast. Breaking it apart showed a failure. On the unfamiliar combinations, contact when the correct law predicted benefit minus contact when it predicted injury was **−.150** after material evidence and **+1.000** after speed evidence. A strong preference for speed could weaken after inconsistent evidence without ever switching to the right answer.

![Ordering the same events changes the mixed policies' performance and even a policy trained only on speed can obtain a high mean contrast](../results/motion/sequences.png)

The [order experiment](motion-design.md#follow-up-after-inspecting-the-six-contact-results) used 1,024 new worlds and balanced which material arrived faster. The two named probes came first, last, in the original schedule, or among a full permutation. All tests used both outcome assignments. Results below are for the five mixed fits.

| Evidence order | Material history | Speed history | Mean contrast | Change in response to material at fixed speed |
|---|---:|---:|---:|---:|
| Original | −.152 | 1.000 | .424 | .368 |
| A and B first, others shuffled | +.151 | 1.000 | .575 | .473 |
| A and B last | −.759 | 1.000 | .120 | .120 |
| Fully shuffled | −.216 | 1.000 | .392 | .346 |

Putting A and B last reduced the mean contrast by .455 across fits, with all five differences negative. The descriptive 95% bootstrap interval over fits was −.464 to −.441. The last column uses all four combinations, holding speed fixed when comparing the two materials and then comparing that preference between histories. It shows genuine sensitivity to material in the mixed fits.

For comparison, the calibrated speed-only policies scored **.494** on the average contrast with A and B first, yet their change in material preference was just .00027. A high average could conceal near-indifference in one history. The mixed policies made partial use of both cues and depended heavily on evidence order. Reliable inference of an unfamiliar rule remains an open problem.

## Reproduce

Use the [project environment](../README.md#reproduce). Training and evaluation used CUDA. The first three commands reproduce the fits and assays under `runs/`. The remaining commands check the published measurements on CPU and render the figures.

```bash
python -m alife.experiments.motion --device cuda --graph
python -m alife.experiments.evaluate_motion --device cuda
python -m alife.experiments.evidence_order --root runs/motion --device cuda
python -m tools.audit_motion
python -m alife.experiments.evidence_order --out results/motion/order --audit
python -m tools.plot_motion
python -m tools.plot_order
```

---

**Related experiment** · [Is it the color or the speed that predicts injury?](evidence.md)
