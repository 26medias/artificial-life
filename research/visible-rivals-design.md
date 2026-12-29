# What changes when a solitary learner can see its competitors?

[Artificial Life](../README.md) · [Plan 93 in the research log](README.md#93--is-it-harder-to-share-food-or-to-see-the-competition) · [Glossary of experiments](../GLOSSARY.md#experiments) · [Read the results](visible-rivals.md)

> A neighbor can change a creature’s life by taking food or just by appearing in view. We can make the neighbors invisible while they still eat, or give every animal a private supply while they still see one another.

A [trained visual learner](risk-design.md) can remember the effect of contact with a moving surface. Eight such bodies now occupy the same space. A neighbor can obscure a meal, divert attention, move in a useful direction or get there first. How much of the change in survival comes from the optical image? Does it depend on the actual removal of food?

## A finite world

Freeze the eight sets of three policies from the training study. Use the same eye, body radius, thrust, optical noise, meal, injury, metabolism, range, internal receptors, memory, possible actions and 64 decisions. Each body starts with empty memory and draws its own reserves. Draw eight positions independently in a periodic square of side 5.2. Bodies can overlap and pass one another. They have a common random six-band coating per world, independent of food.

Use the [community geometry](../alife/habitats/commons.py). Draw 36 drifting surfaces at independent uniform positions. Remove any overlapping a founder. Each surface has uniform speed from .105 to .155 and independent uniform heading. Assign each uniformly to one of four materials. Two cause injury, drawn afresh for the world. All supply energy. Surfaces neither replenish nor expire. There are no scheduled encounters. A discarded start remains unavailable to every body in every treatment.

## Cross two changes to the world

- With **shared supply**, a food surface disappears for all after the first interception. Use entry times along the full motion and a lottery for exact ties.
- With **private supply**, every organism has a copy of each initial surface. The copies follow identical paths. Each can see and consume only its own copies. A surface eaten by a neighbor remains available to the focal body. Bodies with independent supply can still affect each other's vision.

Use three physical appearances in both settings. Visible bodies reflect their coating and occlude objects behind them. Dark bodies still occlude objects and return zero reflectance, the same as empty space. Transparent bodies have no optical effect. Every body has the same appearance treatment. The nearest surface on each of the 64 rays determines the image. Apply changes before forming that image. A body has no special receptor for a neighbor, food, visibility mode, supply, resource ownership or the action of another body.

Run all six conditions with normal private memory. Repeat visible and transparent conditions for each supply with recall blocked at both the motor and regulatory inputs. Keep the same action draws by slot and physical starting conditions throughout. An intervention can alter all later trajectories. The transparent, private case should act like eight independent individuals in copies of the initial field. In a separate implementation check make a single individual the only living body at a time, holding the available surfaces, shape and draws fixed.

## Measurements

Count decisions while alive, including a fatal decision. Count meals, damaging meals, survival to the end, deaths by starvation, injury and both together, and missed contacts when another body arrives first during a step. Check the record of every life against reserve changes. Account for the number of available surfaces from initial placement through consumption. The first action in each paired supply comparison must agree. With private supply and transparent bodies, removing one body must leave the others' decisions unaffected.

The **primary contrast** is time alive with visible bodies minus time alive with transparent bodies, on shared supply, with intact recall and the buffered policy. Both runs contain actual competitors. Compare the effect with its counterpart on private supply. The difference of those effects tests whether the consequences of seeing peers depend on competition. Separately compare dark with transparent and visible with dark. Also measure the cost of sharing when no one can see their neighbors, and the contribution of recall in each setting. Report instant and unfelt policies separately.

A benefit from optical exposure could arise from occlusion, confusion with food or changes in the movements of competitors. An advantage alone does not identify social learning, recognition of a neighbor, or selection for a social strategy. A change in availability includes lost opportunities for harmful contact as well as missed nutrition.

## Replication

Specify this comparison before running the shared worlds. Use all eight sets of policies, with the development set 197011 shown separately. For each set draw 256 worlds on CUDA, using the training seed plus 4,000. Use identical random streams for each treatment. Average over all eight founders in every world including those that die early, then all worlds, then equally over the seven independent follow-up fits. Use 32,768 whole-fit paired resamples with seed 206201 for descriptive pointwise 95% intervals. Show each paired primary result.

## Reproduce

The [habitat](../alife/habitats/visible_rivals.py) uses the [community contact solver](../alife/habitats/commons.py). Its [observer](../alife/analysis/visible_rivals.py) stores the realized starting geometry, the actions, surface indices consumed, remaining copies and paths through both reserves. The offline check replays motion and entry times without the policy to verify each meal and each missed contact. It allows any equally early winner of an exact tie. The separate seeded reproduction also checks which winner the lottery selected.

```bash
python -m alife.experiments.visible_rivals --device cuda --resume
python -m alife.experiments.visible_rivals --audit
python -m alife.experiments.visible_rivals --device cuda --reproduce
python -m unittest tests.test_visible_rivals
```

The default archive directory is `runs/visible-rivals`. Use `--seeds 197011 --modes buffered` to select only the development controller. The examples require the [trained policies](risk-design.md) and their original visual encoders.
