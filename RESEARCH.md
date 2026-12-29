# What can we learn from a simulated life?

**Watch a behavior, propose two ways to produce it, then build a test where the predictions differ.** A creature heads toward the spot where it was fed. It might remember that particular place. It could also be crossing a landscape where many places yield the same meal. Those explanations lead to different predictions when the food disappears.

The main research product is a set of **experiments other people can inspect and change**. The observations below concern particular agents in particular environments. We have not established a universal principle of learning, subjective emotion or open-ended evolution. These are project reports. Independent reproductions would matter more than another run on the same machine.

## Three claims that changed under testing

| Observation | Competing explanation | Discriminating test and outcome |
|---|---|---|
| A movement record helps the creature eat again. | It uses the record to travel onward and intercept equivalent sources. | [Keep track of the physical source](research/tiles.md). On a repeated plane 82.79% of subsequent meals came from another copy. Restricting availability undermined most controllers. One follow-up repeatedly returned to exactly the same pair. |
| A creature treats two returning visitors differently. | It recognizes a particular person, responds to a sensory association or reacts to its own lost health. | [Restore both reserves, swap appearances and exchange memories](research/visitors.md). The former feeder arrived first in 77.85% of vulnerable returns. Exchanging appearances reduced that to 15.01%. A negative result for one brain led to an additional test of steering in the presence of a lone visitor. |
| The creature learns to move after its motor changes. | Its old policy can persist even when recent experience contradicts it. | [Change only the rate of forgetting](research/motor-learning.md). After a reversal, 12 of 1,024 learners with full retention finished gaining energy. With 1% decay the count was 1,017. [Learning when to forget](research/consolidation.md) asks how far that lesson transfers. |

The first example has an important qualification. On a mathematical torus a site reached after one circuit **is the same site**. Viewing the same path in unbounded coordinates asks a different question, relevant to moving an agent from periodic training to an open world. A successful circuit can solve the training task perfectly well.

To test whether an agent can change its destination, we [removed both supplies after a guided trip](research/sites.md) and changed its need. Five policies appeared to ignore their reserves until we varied the direction in which they arrived. The [portable test](PROBES.md) lets you apply the same comparison to a new agent using just the Python standard library.

## Where this fits

There is substantial prior work on these questions. This is a selective reading guide. It makes no claim to priority.

- **Artificial life with a player.** Grand and Cliff's [technical description of Creatures](https://www.sci.brooklyn.cuny.edu/~sklar/teaching/s10/alife/papers/grand-cliff-jaamas97.pdf) connects sensory control, behavior, artificial chemistry and interaction with a person. We use a [branchable population](VIVARIUM.md) to let someone change an encounter and examine the resulting private state.
- **Continuous evolution.** [Eco-evolutionary Dynamics of Non-episodic Neuroevolution](https://arxiv.org/abs/2302.09334) studies locally reproducing recurrent agents in a changing world. [JaxLife](https://arxiv.org/abs/2409.00853) puts neural agents in a programmable environment with the ambition of studying open-ended change. Our [inheritance tests](research/capacity.md) restrict what can be transmitted and compare expressed traits with controls. A shift in a trait over a finite run cannot establish open-ended change.
- **Navigation and memory.** [Banino and colleagues](https://www.nature.com/articles/s41586-018-0102-6) trained a recurrent path integrator and studied navigation in new environments. [Schaeffer and colleagues](https://proceedings.neurips.cc/paper_files/paper/2022/file/66808849a9f5d8e2d00dbdc844de6333-Paper-Conference.pdf) showed how modeling choices affect the appearance of grid-like units. We explicitly supply a way to integrate noisy movement and study [what the policy learns to do with it](research/odometry.md). The agent has no access to the true positions.
- **Behavioral evidence.** [Investigating Navigation Strategies in the Morris Water Maze](https://arxiv.org/abs/2306.01066) examines which strategies different training conditions elicit. [Goal Misgeneralization in Deep Reinforcement Learning](https://proceedings.mlr.press/v162/langosco22a.html) studies agents that retain skills while pursuing an unintended goal. Our examples motivate changes to the test distribution and interventions on memory. Losing food on a new terrain alone cannot distinguish a change of objective from an inability to navigate there.

## How to evaluate the evidence

1. **Read the design before the result.** The [study list](research/README.md) links to plans, including changes after pilots and investigations prompted by surprising outcomes. Some early experiments are exploratory throughout. A timestamped plan in a repository is useful but has no external oversight.
2. **Identify what the programmer supplied.** A motion integrator can be designed even when the policy for using its output was learned. A contact memory can be private to a life even when all neural weights were trained beforehand. A child can inherit a capacity without inheriting its parent's memories.
3. **Check the unit of replication.** Thousands of worlds can share a single fitted brain. Many descendants can come from one founding lineage. Where the study compares trained controllers we show variation across independent fits separately. Pointwise intervals do not compensate for choosing questions after inspecting many outcomes.
4. **Try to break the explanation.** Replay a decision with one memory changed, swap world labels, remove a shortcut or replace the body. Compare against simple policies. Retain poor fits and report failures to transfer. The [framework guide](FRAMEWORK.md) describes how to change a component and [the host interface](HOSTING.md) lets another simulation supply the senses.
5. **Reproduce at the right level.** An audit recomputes outcomes from stored measurements. A rerun regenerates decisions or fits. Fresh worlds test sampling variability. New model seeds, a separate implementation or an independent group test additional sources of uncertainty. A bitwise repeat establishes only one of these.

[Project mission](MISSION.md) · [Findings by question](FINDINGS.md) · [Run locally](README.md#reproduce)
