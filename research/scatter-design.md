# Can a body find food when nothing aims at it?

[Artificial Life](../README.md) · [Plan 90 in the research log](README.md#90--can-an-animal-that-dodges-danger-also-find-food) · [Glossary of worlds and bodies](../GLOSSARY.md#worlds-and-bodies) · [Read the results](scatter.md)

> Moving food sometimes reaches an animal that stays still. In this world the animal has to close the whole gap itself. We can follow the path to its first meal and check whether it finds enough more to live.

The [moving survival experiment](risk-design.md) sends a material toward the body every eight steps. Timing and geometry could make it possible to survive by adjusting the last few moves of each approach. A body in a scattered field might need to go looking for contact. It could also learn enough about local materials to seek safer meals. Those are separate questions.

## Transfer without more training

Use the three controllers trained for 1,200 batches in each of the eight visual survival runs. Freeze the temporal eye, motor policy and gland. A new life starts with no encounters and empty private state. Use the same energy, integrity, injury, optical noise, touch and 64-decision budget. The full panorama is still measured before internal attention. No training reward, spatial map, identity, motion vector or countdown is available at test time.

Place **36** surfaces independently in a periodic square 5.2 units across. Sample each center uniformly outside the initial collision circle. Surfaces can overlap one another. A touched surface disappears. There is no replenishment, forced contact, scheduled release or reset. Draw the usual four random materials and their effects. Match the locations, materials, initial reserves and action draws across treatments.

| Field and body | How things move |
|---|---|
| Drifting | Surfaces have independent uniform headings and speeds from .105 to .155. The body chooses a fresh velocity each step. |
| Still | All surfaces are stationary. The organism has to move to make contact. |
| Inertial | Use the same drifting surfaces. Each command produces .2 times the requested velocity plus .8 times the previous velocity. |

The inertial body has the same top speed in a straight line and the same menu of commands. It takes longer to stop or turn. The still field also changes the temporal statistics of the eye’s input. Neither change requires a translation of the sensory channels.

## What carries over?

For each field and body, run the intact controller, block reading its private contact record, fix both sensed reserve fractions at .5 or replace the visual history and current image with zeros. Include two designed controls, a body that always requests rest and one sampling uniformly among all nine commands.

Also shuffle the injury assignments across the 36 surfaces in each world. Preserve the exact number of harmful surfaces, each appearance and every path. Accidental associations can remain. Run both intact and blocked recall here. For a given assignment, blocking recall must preserve every command through the first contact. With a shuffled assignment even the intake and command sequence up through the first meal must match the unshuffled run. A new outcome can influence subsequent choices. Check these identities in the recorded data. Reconstruct contact from movement and the initial scene, then verify both reserve balances and the step of death.

The **primary test** is the difference in steps alive between intact and visually blanked buffered controllers on the **still** field. With no optic input the body can still sense touch and its own needs. Report first contact before death or time limit, complete survival, meals, damaging contacts and causes of death. Compare against random and stationary movement. For a separate test of learning, subtract the value of recall in the shuffled world from its value in the predictable world. In each world its value is intact minus blocked time alive. An advantage over rest or blind motion alone cannot establish a role for experience with a specific material.

## Sampling

Use the first fit, 197011, for development. Report it separately. Use all seven other fits without choosing among them. Generate eight batches of 128 worlds on CPU per fit, seeded by the fit number plus 3,000 with a separate field stream. Run the trajectories on CUDA. Use equal weights across fits and estimate descriptive pointwise 95% intervals from 32,768 paired resamples of whole fits with seed 200201. Show individual primary effects even if the signs differ. Compare the three controller types without selecting the best one after observing the trials.

This changes scene density, timing, approach geometry and available food together relative to training. Differences from the original free lives cannot isolate one of those factors. Neither a competent response nor a failure on these three transfers establishes what happens with another set of receptors, action semantics, or a different metabolism.
