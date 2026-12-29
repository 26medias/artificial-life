# What can we learn from a simulated life?

[Artificial Life](README.md) · [Try an experiment](https://26medias.github.io/artificial-life/#experiments) · [Glossary](GLOSSARY.md) · [Research log](research/README.md)

**If a creature keeps finding food, has it learned the way back?** Imagine an orchard that repeats forever. A straight walk brings you to an identical tree. You can keep eating without ever having to remember a place.

We build simulated organisms to test explanations like these. In a simulation we can rewind an animal’s life, remove the other trees and let it continue with exactly the same memories. We can also change those memories and leave the trees alone. Each change makes a different explanation testable.

The most useful results so far are **experiments other people can inspect and change**. They concern particular brains and environments. Whether the same findings hold for other ways of learning, more complex bodies or real animals is open. Independent reproductions would help establish that.

## Three claims that changed under testing

| What we saw | What else could explain it | How we checked |
|---|---|---|
| A record of its movements helps an animal eat again. | It uses that record to keep going and find a copy of its last meal. | [Track each tree separately](research/tiles.md). In a repeating landscape, 82.79% of later meals came from a different copy. One brain repeatedly returned to the same two sources. |
| A creature treats two returning visitors differently. | A familiar appearance might stand in for recognizing an individual. | [Exchange appearances](research/visitors.md). When the creature was vulnerable, the previous feeder made contact first in 77.85% of trials. After the swap that fell to 15.01%. One brain responded in the opposite direction. |
| The animal struggles after its controls reverse. | It might be holding on to old habits even as it learns new ones. | [Change how fast habits fade](research/motor-learning.md). When nothing faded, 12 of 1,024 animals finished gaining energy. With 1% decay per step the count was 1,017. |

There are two ways to count trees in that first example. Imagine a small map where leaving the right edge brings you back on the left. Walk around it once and you’re at **the same tree**. Spread copies of the map across an endless table and the identical walk takes you to **the next copy**. Both descriptions are correct. The difference matters if you want to move the creature from a repeating map into an open world.

To test whether a creature can change its destination, we [removed both supplies after a guided trip](research/sites.md) and changed which food it needed. Five brains seemed to ignore hunger until we changed the direction they arrived from. You can [try that turn](https://26medias.github.io/artificial-life/returns.html) or [run the same test on another agent](PROBES.md) with just the Python standard library.

## Follow both animals

[Give one swimmer a warning](https://26medias.github.io/artificial-life/vivarium.html?chase=0&case=46002&net=B). The swimmer gets away. Did the warning make the pond safer?

The predator keeps going. In this example, it bites the other animal. Across [8,960 matched starts with seven trained brains](research/two-swimmers.md), the warning prevented 501 bites and caused 374 new ones. In 191 more it changed which swimmer got hurt. Counting only the warned animal would have missed much of the effect. Counting only the total number of injuries would have missed who paid for it.

We supplied the warning by copying a memory. In [another chase](https://26medias.github.io/artificial-life/vivarium.html?chase=12), the original swimmer changed course after seeing its warned neighbor move. Whether a creature could learn to issue such a warning remains an open question.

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
