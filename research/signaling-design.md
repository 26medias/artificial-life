# Can one organism's scent inform another's choice?

Two rooted organisms have access to the same types of material. Which material helps is unpredictable across worlds. One makes incidental contact before the other. Both can release costly traces into the environment. Could a neighbor use those traces to choose a material it has never tried?

This question combines [local field receptors](../alife/spatial/sensors.py), experience and the difference between group performance and individual benefit exposed by the [pursuit experiment](coordination.md). Work on [selection and robot communication](https://lis2.epfl.ch/CompletedResearchProjects/ECAgents/) motivates varying whose performance matters. [Lowe et al.](https://arxiv.org/abs/1903.05168) illustrate why a statistical relationship between an emission and behavior can exist without a causal effect on a partner. We need to test production, reception and benefit separately.

## A controlled opportunity

Use two immobile bodies of the same design. Each has two intake sites, a central contact surface, a local chemical receptor and an actuator that can release one unit of either of two inert tracers or stay silent. Both use the same neural weights and have separate private states. The tracers have no assigned meaning. Their propagation and energy cost are designed. Anticipating a material's effect or using a neighbor's scent has to be learned.

At the start of each trial, randomly assign one of two physical signatures a beneficial consequence and the other an injurious consequence. Choose which body is exposed first and which material makes the initial contact independently. The exposed body measures contact and consequence on the next decision. Local optical and contact measurements cannot extend to the neighbor. Chemical traces physically diffuse and decay. Both bodies then receive simultaneous access to the two materials in an independently randomized orientation at their own intake sites. They can act throughout, including when there is nothing at the sites.

The exogenous timing gives an opportunity for communication. There is no action that addresses an individual, no reward for agreement and no label indicating whether another individual has useful information. At the final decision the organism without prior contact has no sensory evidence about the hidden assignment unless something has changed its local environment.

## Tests to separate explanations

1. Compare otherwise matched training with shared returns, own returns and isolated chemistry. Report individual and pair outcomes including the metabolic cost. Cooperation under a shared objective does not demonstrate that it would evolve under individual selection.
2. Trace deposits separately by source inside the simulator. Expose only their physical sum to the receptor. With trained weights fixed, suppress only transmission between individuals while keeping each body's own traces, costs and private state. This controls for using the field as external memory.
3. Replay the partner's recorded emissions from a matched world in which the first contact had the opposite consequence. Allow the receiving controller to react normally. Check that self-replay reproduces baseline behavior. A drop from removing a signal is ambiguous if the intervention also changes overall intensity.
4. Measure earlier release choices and later reception separately. Identify whether the receiver responds to the presence, type or timing of a tracer. Include probes with single deposits and vary distance and travel time. The diffusion equation can impose failures even when there is an effective convention at the trained spacing.
5. Swap partners across independently trained populations. A learned convention may work among clones and fail with an unfamiliar neighbor. Test whether a body prevented from emitting can benefit from a partner while avoiding the costs it would otherwise pay.

Avoid extrapolating to language, kin recognition or spontaneous cooperation in unrestricted populations. The timing, availability of cues, physiology and initial resources are experimental choices. Later studies can remove the synchronized encounter, mix lineages or alter the body.
