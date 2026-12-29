# A reader’s guide to Artificial Life

[Meet Pip](https://26medias.github.io/artificial-life/vivarium.html) · [See the diagrams](README.md#how-a-creature-works) · [Browse the research log](research/README.md)

**Artificial life** is the study of living processes by building systems that can exhibit some of them. Here the creatures are computer simulations. They can sense, move, use energy, remember and sometimes reproduce. The point is to find out which combinations of these abilities produce behavior we can explain and test.

## Read a result in one minute

Suppose you read “a memory ablation reduced the escape rate.” That means the experimenter made another copy of a creature, took away a memory or the ability to read it, then counted how often it escaped.

Ask four questions.

1. **What could it sense?** A creature might see a patch of light move toward it. The simulation knows it’s a predator. The creature might have no way to know that yet.
2. **What could it change?** The brain might steer, look around, open a mouth or change an internal signal. Check which choices were available.
3. **What did we change between copies?** For Pip, removing a bite memory leaves the injury itself in place. Healing the injury would answer a different question.
4. **What was counted?** “227 of 256 ponds” tells us how often one trained brain succeeded in different worlds. It doesn’t tell us how often training a new brain will produce that skill.

Jump to [worlds and bodies](#worlds-and-bodies), [senses](#senses), [brains and memory](#brains-and-memory), [learning](#learning), [evolution](#evolution), [experiments](#experiments), [numbers](#numbers), or [running the code](#running-the-code).

## Worlds and bodies

| Word in a report | What to picture |
| --- | --- |
| Organism or agent | One simulated individual, such as Pip. An NPC is a character in a game controlled by the computer. |
| Habitat or environment | The shared world and the physical rules for what happens there. The pond decides when two bodies touch. |
| Body or morphology | The physical form and abilities of an organism. A rooted body can take in food without moving. A swimmer can turn, but only so fast. |
| Motor or actuator | The part that turns a command into a physical action. A body can keep moving forward for a moment even after its brain asks it to turn. |
| Physiology | Rules for the changes inside a living body. For example, motion costs energy and injuries reduce health. |
| Reserve, store or stock | An amount available to use. A swimmer can store energy. A food patch holds a stock that several swimmers can deplete. |
| Integrity | Health. A vulnerable creature has little health left and may die from one more injury. |
| Forager | A creature that moves around to find something it can consume. |
| Visitor | A body controlled from outside the creature, sometimes by you. It can be visible, feed on contact or hurt on contact. |
| Surface or material | A physical object or its covering. The same kind of light can come from a meal in one world and a hazard in another. |
| Tick, step or frame | A tick is one simulation update. A sensory frame is one observation. A screen can draw extra frames between decisions to make motion smooth. |
| Periodic world or torus | Leaving one edge brings you back through the opposite edge. A long straight trip can bring you to your starting point. |
| Site, patch or tile | A place, an area with a resource, or one copy of a repeating pattern. Reaching equivalent food can be easier than returning to the original site. |
| Graph | A world made of places and connections. A creature can choose a neighboring place without knowing its compass direction. |
| Swept contact | Check the full paths of two moving bodies between decisions. They might cross even if they’re apart at both ends of the step. |

## Senses

| Word in a report | What to picture |
| --- | --- |
| Sensor, receptor or probe | A device on the body that measures something nearby, such as light, smell or pressure. A probe can also mean a test of what a brain has learned. |
| Observation | The measurements available to one creature at a decision. Two animals in the same world can have different observations. |
| Channel or band | One number in a reading. An eye with six bands measures six parts of the light in each direction. |
| Spectrum or signature | A pattern of readings that can help a creature recognize a surface. The colors we draw on screen are for the viewer. |
| Ray, bearing or retina | A ray samples a direction. A bearing describes that direction. The retina collects the readings from all directions into one image. |
| Occlusion | A nearby object blocks the view of something behind it. |
| Cue | Something observable that can predict an outcome. The smell of a recently visited patch might be a cue. |
| Encoder, embedding and decoder | An encoder converts a large set of readings into a smaller description called an embedding. A decoder tries to reconstruct the readings. A small reconstruction error can still hide a missed threat. |
| Attention | A way to give some parts of an observation more weight than others. A high weight alone doesn’t prove what caused the action. |
| Looming | A growing image, as when a large moving object comes closer. A growing image can also pass by without touching. |
| Privileged information | Something the simulator knows that a particular body could not measure. Telling Pip “this is a predator” before any experience would give away part of the task. |

## Brains and memory

| Word in a report | What to picture |
| --- | --- |
| Controller or brain | The mechanism that turns observations and private state into actions. A controller can use programmed rules, a trained network or both. |
| Neural network | A collection of simple calculations connected by adjustable numbers. Training changes those numbers to produce different outputs. |
| Weight or parameter | A number that controls how strongly one part of a network affects another. |
| Policy | How the controller chooses an action given what it senses and remembers. It may give several actions different chances of being chosen. |
| Private state | Everything one individual carries forward from its own experience. Two creatures can share identical network weights and have different private states. |
| Recurrent | A calculation uses some of its own earlier output. What a creature saw a moment ago can affect what it does now. |
| Contact or episodic memory | A stored experience. Pip stores a pattern of light together with the food or injury that followed touch. Other studies store paths or events. |
| Key, slot and capacity | A key is what you look up, a slot holds one record, and capacity is how many records fit. Some reports use “slot” for a space occupied by a living body in the simulator. |
| Recall or retrieval | Using a current observation to look up a past experience. Turning recall off can leave the stored records intact. |
| Regulator, gland or endocrine system | A mechanism that changes internal signals, loosely inspired by hormones. Some experiments train a small network to control those changes. |
| Concentration, decay and retention | A concentration measures how much signal is present. A signal that loses 1% per step has 99% retention in the absence of new input. |
| Alarm or fear-like behavior | A name for a measured signal or behavior, such as increased avoidance after harm. The measurement cannot establish that the creature feels fear. |
| Hybrid or modular brain | A brain with several cooperating parts. A shared trained network can use memories that only one creature has formed. |

## Learning

| Word in a report | What to picture |
| --- | --- |
| Training | Repeated experience used to change a model. Pip’s shared brain trained in earlier worlds before you opened the pond. |
| Frozen policy | Network weights stay fixed during a test. Private memories and other internal state can still change. |
| Conditioning | A response changes after a cue is linked to a consequence. A new color can become a warning after one bite. |
| Reinforcement learning or RL | Learning from the consequences of actions. A creature might learn which movements help it stay alive without receiving a correct direction at each step. |
| Reward and return | Reward is feedback from a step. In reinforcement learning, return is the combined reward over time. In navigation reports a “return” often means a physical trip back to a site. |
| Actor and critic | The actor proposes actions. The critic estimates how well things are likely to go, helping the actor learn from unexpectedly good or bad outcomes. |
| Credit assignment | Deciding which earlier choices deserve credit or blame for an outcome that arrives later. |
| Plasticity or lifetime learning | One individual changes as it gains experience. Some experiments store new events. Others change the individual’s own neural weights. |
| Reversal | A familiar relationship changes. A source stops being safe or a steering command starts turning the opposite way. |
| Transfer | Use a learned ability under different conditions. A swimmer trained with one eye might get a new eye or a different body. |

## Evolution

| Word in a report | What to picture |
| --- | --- |
| Founder, lineage and generation | A founder starts a family. Its descendants form a lineage. Generation counts parent-to-child links from the founder. |
| Genome, gene and trait | A genome is a set of inheritable values. A gene is one part of that set. A trait is a resulting property, such as turn speed. |
| Mutation | A change to an inherited value at birth. A child can turn a little faster or slower than its parent. |
| Selection | Individuals leave different numbers of surviving children. If that depends on an inherited trait, the trait can become more or less common. |
| Drift and neutral marker | Chance alone can make a family common. A neutral marker is inherited but has no effect on behavior, so it helps estimate how much change chance can produce. |
| Emergence | A larger pattern arises from interactions among simpler parts. Before calling a flock an example, check whether the code or reward explicitly asks neighbors to line up. |
| Alignment, cohesion and flocking | Alignment means moving in similar directions. Cohesion means staying close. The flocking studies check both together and also count time alive. |

## Experiments

| Word in a report | What to picture |
| --- | --- |
| Hypothesis | A proposed explanation with a prediction that could fail. “Pip needs the bite memory to escape this attack” predicts a different result when the record is gone. |
| Baseline or control | A simpler or unchanged case that gives the comparison meaning. How often would an animal escape if it could not read a memory? |
| Intervention or ablation | An intervention changes one thing. An ablation removes or disables something so we can test its contribution. |
| Fork, branch or counterfactual | Copy a life at a decision and let the copies continue differently. The alternate history asks what would have happened if something changed. |
| Paired or matched trials | Compare copies that share a starting situation. This helps separate the effect of a change from differences in the worlds. |
| Seed | A number that recreates a sequence of random choices. A world seed changes the setup. A training seed can give you a different brain. |
| Fit or checkpoint | A fit is a model produced by one training run. A checkpoint stores it, or the state of a simulation, for later use. |
| Pilot, follow-up and held-out test | A pilot helps develop the idea. A follow-up repeats or extends it. Held-out examples are kept away from the design and training process until evaluation. |
| Audit, rerun and replication | An audit checks stored evidence. A rerun executes the same procedure again. A replication asks if a result holds with new runs, data or an independent implementation. |

## Numbers

| Word in a report | What to picture |
| --- | --- |
| Rate and denominator | If 9 of 12 animals escape, the rate is 75%. The denominator is 12. Check whether a report counted all animals or only those still alive. |
| Percentage point | A rate rising from 20% to 30% gains 10 percentage points. Relative to its starting rate, that’s a 50% increase. |
| Mean or median | The mean adds all values and divides by their count. The median is the middle value after sorting. |
| Contrast or effect | The difference between two measurements. Check which one was subtracted before interpreting a negative number. |
| Conditional result | A result for a subset, such as creatures that survived long enough to meet a second visitor. |
| Interval or bootstrap interval | A range showing how much an estimate varies under a sampling procedure. A bootstrap repeatedly resamples observed units, such as whole training runs. A narrow range across ponds can still hide big differences between brains. |
| Unit of replication | What was independently repeated. Six brains each tested in a thousand worlds give six independently trained brains, even though there were six thousand trials. |

## Running the code

| Word in a report | What to picture |
| --- | --- |
| Headless | Run the world without a window or animation. This makes it easier to repeat a test many times. |
| Host or adapter | The host owns the simulation. An adapter translates between the host’s representation of the world and a creature’s measurements and actions. |
| PyTorch, tensor and batch | PyTorch is the numerical library used here. A tensor is an array of numbers. A batch groups many examples so they can be processed together. |
| CPU, GPU and CUDA | The CPU is the computer’s general processor. A GPU can run many calculations in parallel. CUDA is the software platform used here for NVIDIA GPU runs. |

[See how one decision works](README.md#inside-pips-brain) · [Follow a complete experiment](POND.md) · [Choose a study](research/README.md)
