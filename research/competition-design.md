# Can visual experience during an approach give a lineage an advantage?

[Artificial Life](../README.md) · [Plan 54 in the research log](README.md#54--does-a-better-view-of-motion-help-a-family-survive) · [Glossary of evolution](../GLOSSARY.md#evolution) · [Read the results](competition.md)

> A more informative eye could matter in a single escape and still make little difference to a family. Here animals share space, compete for food and leave children with the same kind of eye and an empty memory.

A body with a temporal eye can learn to move away from a material that hurt it when the material approaches again. What happens in a habitat where nothing is launched at it, other residents consume or obscure the same surfaces, moving costs energy and the body can die? Compare the two [visual controllers](escape-design.md) as inherited alternatives in a shared [community](capacity-design.md).

## What changes

Transfer each of the eight trained pairs without further optimization. The optics have 64 fixed bearings and six bands per ray with reach 2.2. Other bodies also have physical surfaces with a common visible material. All active surfaces and bodies participate in occlusion. A resident receives only the resulting bands, its previous skin measurement, gains and injuries, its own motion and fatigue. It receives no direct speed reading of another object, position, range, lineage, age, energy or health. These last two omissions limit how a controller can adapt to different life histories.

Each resident expresses one whole controller for life. One was trained with a four-frame eye, the other with a snapshot eye. Both have working memory, private neural weights, sensory associations and neural regulation. A child receives its parent's controller type with no mutation. All private state starts fresh. This tests selection between previously trained systems. The learned actors differ as well as their frozen eyes.

The community is a periodic square of side five with capacity 16. Start eight founders in independent positions with two energy units each. Forty surface slots drift at speeds from .075 to .15. Two out of four randomly marked materials are helpful. In the absence of a contact, a surface leaves with probability .0125 per tick. An empty slot proposes a new surface with probability .04. It can enter if clear of residents. The first resident to touch an object receives its effect. Exact ties use a lottery. A resident can obscure a line of sight without causing injury or blocking another body.

The body can move at .065 per tick along one of eight bearings or stay still. Basal energy use is .008 per tick with an extra .016 for each active movement. A gain adds one unit up to six. Health recovers by .026 per tick up to 5.5 before injuries each remove one. Energy or health reaching zero ends a life. Maximum age is 250 ticks. A resident at least 25 ticks old with four energy can transfer two to a child if space is available. Children start .3 units from the parent in a random direction. Residents reproduce and compete for slots within a single population.

## Matched founders and controls

Give four founders each type, shuffling the initial assignments. Rerun the entire world with the assignments exchanged. Pair noise by world, tick and slot for movement, drift, contests and births. The same slot may eventually contain different residents. Use a shared random draw when evaluating the two controllers on each slot. Only the expressed controller contributes actions, signals and private state. Its selector never enters the brain.

- Repeat with all residents expressing the temporal controller and then all expressing the snapshot controller. The same random label now has no effect. Check that exchanging the neutral labels leaves the physical trajectories unchanged in the small implementation tests.
- In a temporal population repeat with the eye always seeing copies of the present. In another copy suppress private association retrieval and the plastic map. The latter retains working memory and physiological state. These are interventions on a trained body.
- Repeat the two mixed assignments with movement priced at .004. A controller trained to spare effort may lose an advantage if effort is cheaper. Keep the trained policies unchanged.

An eight-world CPU pilot used seed 162001, the first pair of controllers and four unmodified setups through tick 384. All 32 worlds were still occupied. The mixed worlds held an average of 8.625 and 9.750 residents in the two assignments. The respective averages expressing the temporal controller were 4.250 and 4.500. Use the first actor as a separate pilot set in the larger experiment.

## Primary outcome

Run 128 worlds per fitted pair for 1,000 ticks, with seeds 162031 through 162038 in fit order. Record the initial counts and censuses after 125, 250, 500 and 1,000 ticks. Include deaths, reproduction, active steps, successful contacts, lost contests and the time each type remains present. Check the population and energy balance, the inheritance of controller type, reset of private state and absence of any revival after extinction.

For each mixed world count all ticks lived by carriers of either controller, including the founders. Divide the difference, temporal minus snapshot, by the total. This bounded measure still counts a population that dies out early. Average the paired assignments for the same initial world, then average over worlds. **The main comparison is this difference over all 1,000 ticks at the training price of movement.** Also report both final counts including extinctions, time spent in coexistence, births and whether either type remains. Compare single-controller populations separately on the total number of resident ticks and report the two interventions against the intact temporal controller.

Resample the seven follow-up training pairs together with their matched conditions 32,768 times using seed 162151. Use descriptive percentile intervals. Test the contrast at both prices and report the single-type outcomes even when the competitive and population comparisons disagree. Any result applies to a community with a particular physical scale, inherited neural weights, metabolism and resource supply. It cannot establish that temporal perception evolved from scratch or that a lineage with more descendants improves the survival of its community.
