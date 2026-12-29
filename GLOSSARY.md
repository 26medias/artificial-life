# A reader’s guide to Artificial Life

[Search the glossary](https://26medias.github.io/artificial-life/glossary.html) · [Meet Pip](https://26medias.github.io/artificial-life/vivarium.html) · [See the diagrams](README.md#how-a-creature-works) · [Browse the research log](research/README.md)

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
| Engine | The code that lets each organism measure and choose, gathers all their requests and advances the whole world by one step. |
| Action and intent | An action is what the brain asks for. An intent is what the body proposes after applying its limits. A beetle asks to turn, its legs propose a step and a log can still block that step. |
| State and record | State contains what the next step needs. A record tells us what just happened. In the hopper example the new state contains a pad number, while the record contains the five food readings that led to the hop. |
| Motor or actuator | The part that turns a command into a physical action. A body can keep moving forward for a moment even after its brain asks it to turn. |
| Physiology | Rules for the changes inside a living body. For example, motion costs energy and injuries reduce health. |
| Reserve, store or stock | An amount available to use. A swimmer can store energy. A food patch holds a stock that several swimmers can deplete. |
| Integrity | Health. A vulnerable creature has little health left and may die from one more injury. |
| Intake and replenishment | Intake is what an animal takes in. Replenishment is what the world puts back. Eating twice as fast as a patch refills can exhaust it. |
| Inlet, port or valve | A part of a body through which material can enter. A stationary feeder can open the valve facing the most promising patch. |
| Pump | A way to transfer energy between two bodies in contact. Some animals can decide whether to give, take or do nothing. |
| Forager | A creature that moves around to find something it can consume. |
| Visitor | A body controlled from outside the creature, sometimes by you. It can be visible, feed on contact or hurt on contact. |
| Surface or material | A physical object or its covering. The same kind of light can come from a meal in one world and a hazard in another. |
| Tick, step or frame | A tick is one simulation update. A sensory frame is one observation. A screen can draw extra frames between decisions to make motion smooth. |
| Periodic world or torus | Leaving one edge brings you back through the opposite edge. A long straight trip can bring you to your starting point. |
| Site, patch or tile | A place, an area with a resource, or one copy of a repeating pattern. Reaching equivalent food can be easier than returning to the original site. |
| Field, deposit and diffusion | A field has a value at each location. Depositing scent increases the value at one spot. Diffusion spreads it to nearby spots over time. |
| Heading and displacement | A heading is the way you face. Displacement is the straight line from where you started to where you finished. A lap around a pond involves a lot of movement but zero total displacement. |
| Inertia and turn limit | Inertia carries a moving animal forward. A turn limit sets how sharply it can change direction in one step. Both can make a last-second dodge too late. |
| Graph | A world made of places and connections. A creature can choose a neighboring place without knowing its compass direction. |
| Swept contact | Check the full paths of two moving bodies between decisions. They might cross even if they’re apart at both ends of the step. |

## Senses

| Word in a report | What to picture |
| --- | --- |
| Sensor, receptor or probe | A device on the body that measures something nearby, such as light, smell or pressure. A probe can also mean a test of what a brain has learned. |
| Feeler or antenna | A probe that extends from the body. The beetle checks whether wood touches any point along it. A separate sensor measures scent at the tip. |
| Scent contrast (Δ) | How much stronger or weaker the smell is at a tip than at the body, scaled by their combined strength. A positive value means stronger at the tip. |
| Observation | The measurements available to one creature at a decision. Two animals in the same world can have different observations. |
| Channel or band | One number in a reading. An eye with six bands measures six parts of the light in each direction. |
| Spectrum or signature | A pattern of readings that can help a creature recognize a surface. The colors we draw on screen are for the viewer. |
| Ray, bearing or retina | A ray samples a direction. A bearing describes that direction. The retina collects the readings from all directions into one image. |
| Occlusion | A nearby object blocks the view of something behind it. |
| Cue | Something observable that can predict an outcome. The smell of a recently visited patch might be a cue. |
| Encoder, embedding and decoder | An encoder converts a large set of readings into a smaller description called an embedding. A decoder tries to reconstruct the readings. A small reconstruction error can still hide a missed threat. |
| Attention | A way to give some parts of an observation more weight than others. A high weight alone doesn’t prove what caused the action. |
| Looming | A growing image, as when a large moving object comes closer. A growing image can also pass by without touching. |
| Odometry | Estimating movement from the body’s own measurements. Counting steps since a meal gives a rough idea of how far back it lies. Errors can build up. |
| Projection | How much of a movement points along a particular direction. If home is north, a step east makes no northward progress. A step south gives a negative projection. |
| Sensory code or latent feature | A number or pattern produced from a reading. It can carry useful information even if no single number has an obvious meaning to a human. |
| PCA | Principal component analysis. A method for compressing readings by keeping the directions of greatest variation. We can compare a learned encoder with this simpler method. |
| Privileged information | Something the simulator knows that a particular body could not measure. Telling Pip “this is a predator” before any experience would give away part of the task. |

## Brains and memory

| Word in a report | What to picture |
| --- | --- |
| Controller or brain | The mechanism that turns observations and private state into actions. A controller can use programmed rules, a trained network or both. |
| Neural network | A collection of simple calculations connected by adjustable numbers. Training changes those numbers to produce different outputs. |
| Neuron or unit | One calculation in a network. It adds up incoming signals after multiplying each by a weight, adds a bias and turns the sum into an output. |
| Bias | A number added to a neuron’s total even when every signal is zero. In a report about behavior, a side bias means favoring one direction. |
| Weight or parameter | A number that controls how strongly one part of a network affects another. |
| Policy | How the controller chooses an action given what it senses and remembers. It may give several actions different chances of being chosen. |
| Private state | Everything one individual carries forward from its own experience. Two creatures can share identical network weights and have different private states. |
| Fast and slow state | Some memories update every step. Others change only when something happens. Hazel's four steering values change as it walks. Three slower values change only when a trip ends. |
| Feedback | Information about how an action or a trip turned out. Hazel's body can report that it missed a meal without revealing which route would have worked. |
| Readout | The calculation that turns a stored pattern into signals other parts of the brain can use. Three memory values can change four steering neurons by different amounts. |
| Recurrent | A calculation uses some of its own earlier output. What a creature saw a moment ago can affect what it does now. |
| Feedforward network | A network without its own loop back from earlier decisions. It can still see earlier events if we give it a stack of recent images or a separate memory. |
| Gate or selector | A mechanism that controls how much a signal matters or which skill to use. If two steering systems disagree, a gate can give more weight to one of them. |
| GRU | A gated recurrent unit. This type of network learns which parts of its internal state to replace and which to keep when a new observation arrives. |
| Synapse or connection | A link carrying a signal between units of a network. In one experiment an animal changes 54 such links as it learns which smells go with which sights. |
| Contact or episodic memory | A stored experience. Pip stores a pattern of light together with the food or injury that followed touch. Other studies store paths or events. |
| Warning | In the pond, a memory that links an appearance to an injury. In a warning experiment we copy this record into another animal. The original keeps it. We have yet to show that these swimmers can send each other messages. |
| Key, slot and capacity | A key is what you look up, a slot holds one record, and capacity is how many records fit. Some reports use “slot” for a space occupied by a living body in the simulator. |
| Recall or retrieval | Using a current observation to look up a past experience. Turning recall off can leave the stored records intact. |
| Regulator, gland or endocrine system | A mechanism that changes internal signals, loosely inspired by hormones. Some experiments train a small network to control those changes. |
| Concentration, decay and retention | A concentration measures how much signal is present. A signal that loses 1% per step has 99% retention in the absence of new input. |
| Secretion, saturation and inhibition | Secretion adds signal. Saturation limits how high it goes. Inhibition lets another signal reduce it. These rules can shape how long a reaction lasts. |
| Planner | A way to look ahead by following possible actions through a model. In the route experiments we wrote the search procedure. Each creature fills in its own records of where its actions led. |
| Alarm or fear-like behavior | A name for a measured signal or behavior, such as increased avoidance after harm. The measurement cannot establish that the creature feels fear. |
| Hybrid or modular brain | A brain with several cooperating parts. A shared trained network can use memories that only one creature has formed. |

## Learning

| Word in a report | What to picture |
| --- | --- |
| Training | Repeated experience used to change a model. Pip’s shared brain trained in earlier worlds before you opened the pond. |
| Frozen policy | Network weights stay fixed during a test. Private memories and other internal state can still change. |
| Conditioning | A response changes after a cue is linked to a consequence. A new color can become a warning after one bite. |
| Reinforcement learning or RL | Learning from the consequences of actions. A creature might learn which movements help it stay alive without receiving a correct direction at each step. |
| PPO | Proximal policy optimization. A reinforcement learning method that limits the incentive to make a very large change to an action’s probability in one round of training. |
| Reward and return | Reward is feedback from a step. In reinforcement learning, return is the combined reward over time. In navigation reports a “return” often means a physical trip back to a site. |
| Actor and critic | The actor proposes actions. The critic estimates how well things are likely to go, helping the actor learn from unexpectedly good or bad outcomes. |
| Credit assignment | Deciding which earlier choices deserve credit or blame for an outcome that arrives later. |
| Plasticity or lifetime learning | One individual changes as it gains experience. Some experiments store new events. Others change the individual’s own neural weights. |
| Exploration | Trying something uncertain, such as a route the creature rarely takes. It can reveal new food but cost a meal in the meantime. |
| Training update | One change to a network after collecting experience. One update in [Pip’s training](research/swimming.md) used 128 short simulated lives. |
| First push | The part of the first movement request pointing directly toward or away from a returning biter. A value of zero could mean a sideways dodge, or no movement at all. |
| Learning rate | How strongly a new experience changes a weight. A high rate can help after a sudden change and make learning too sensitive to one lucky meal. |
| Prediction loss | A cost for an inaccurate forecast. Predicting a 99% chance of touch when nothing hits the body costs more than being unsure. The numbers in [Pip’s training graph](README.md#how-did-pip-learn-to-swim) are averages of those costs. |
| Loss and gradient | A loss measures the error a model is trained to reduce. A gradient describes how changing each weight a little would change the loss. A training algorithm uses it to adjust the network. |
| Log loss | A penalty for a probability forecast. A confident wrong prediction costs much more than a hesitant wrong one. Lower is better. |
| Softmax | A way to turn scores into probabilities that add up to one. The highest-scoring action need not happen every time. |
| Reversal | A familiar relationship changes. A source stops being safe or a steering command starts turning the opposite way. |
| Transfer | Use a learned ability under different conditions. A swimmer trained with one eye might get a new eye or a different body. |

## Evolution

| Word in a report | What to picture |
| --- | --- |
| Founder, lineage and generation | A founder starts a family. Its descendants form a lineage. One parent-to-child link adds one generation. The pond shows the founder as generation 1. The code starts its count at zero. |
| Family tree and trait frequency | A family tree follows actual parents and children. Trait frequency counts everyone with a feature. In one group, 51 creatures descended from the same baby. Of these, 44 still shared its arm angle. Other families also had that angle. |
| Equal-chance comparison | Every individual has the same chance to pass on a trait. Watching the counts change anyway helps us judge what chance alone can do. |
| Genome, gene and trait | A genome is a set of inheritable values. A gene is one part of that set. A trait is a resulting property, such as turn speed. |
| Mutation | A change to an inherited value at birth. A child can turn a little faster or slower than its parent. |
| Selection | Individuals leave different numbers of surviving children. If that depends on an inherited trait, the trait can become more or less common. |
| Group selection or population search | In some studies we copy a candidate brain into an entire group, score the group and keep variants of successful brains for another round. This differs from letting individual parents reproduce inside one world. |
| Selection pressure | A condition that changes which variants are more likely to persist. A hunter might favor avoidance, speed or something we didn’t anticipate. |
| Expressed or silent | An expressed gene can affect the body or behavior. We can let a silent copy pass to children and mutate while blocking its effect. |
| Common garden | Give descendants from different worlds the same fresh surroundings. This helps separate what they inherited from the conditions their ancestors happened to live in. |
| Time lived or resident steps | Add up the steps alive across individuals. Two animals alive for five steps each contribute ten. A family can gain share by having more children, living longer or both. |
| Occupancy and persistence | A world is occupied when at least one individual is alive. A population can persist even after all its original members have died. |
| Drift and neutral marker | Chance alone can make a family common. A neutral marker is inherited but has no effect on behavior, so it helps estimate how much change chance can produce. |
| Emergence | A larger pattern arises from interactions among simpler parts. Before calling a flock an example, check whether the code or reward explicitly asks neighbors to line up. |
| Alignment, cohesion and flocking | Alignment means moving in similar directions. Cohesion means staying close. The flocking studies check both together and also count time alive. |
| Polarization and translation | Polarization measures agreement in direction from zero to one. Translation asks whether a group keeps going somewhere over time. Neighbors circling together might agree at each instant yet travel very little overall. |

## Experiments

| Word in a report | What to picture |
| --- | --- |
| Hypothesis | A proposed explanation with a prediction that could fail. “Pip needs the bite memory to escape this attack” predicts a different result when the record is gone. |
| Initial state or starting conditions | Everything the simulation and creature carry into the first decision you examine. Two animals in the same place can still have different memories, internal signals and speed. |
| Baseline or control | A simpler or unchanged case that gives the comparison meaning. How often would an animal escape if it could not read a memory? |
| Intervention or ablation | An intervention changes one thing. An ablation removes or disables something so we can test its contribution. |
| Fork, branch or counterfactual | Copy a life at a decision and let the copies continue differently. The alternate history asks what would have happened if something changed. |
| Paired or matched trials | Compare copies that share a starting situation. This helps separate the effect of a change from differences in the worlds. |
| One-way visibility | One animal sees the other while remaining invisible to it. Both bodies can still collide. A biter behind an invisible swimmer can come into view. |
| Twin or clone | An exact copy at a particular moment. Its life can diverge after even a tiny change to the world or its own memory. |
| Masking and scrambling | Masking hides a signal. Scrambling rearranges it. A creature might still see the usual amounts of motion but see them on the wrong neighbors. |
| Assay or probe | A focused test with a specific measurement. Returning an object along the same path after a bite is one way to test avoidance. |
| Replay | Either a saved sequence you can watch, or a fresh simulation using choices or readings from that sequence. A saved film alone cannot tell us how a creature would respond to a new event. |
| Seed | A number that recreates a sequence of random choices. A world seed changes the setup. A training seed can give you a different brain. |
| Fit or checkpoint | A fit is a model produced by one training run. A checkpoint stores it, or the state of a simulation, for later use. |
| Pilot, follow-up and held-out test | A pilot helps develop the idea. A follow-up repeats or extends it. Held-out examples are kept away from the design and training process until evaluation. |
| Audit, rerun and replication | An audit checks stored evidence. A rerun executes the same procedure again. A replication asks if a result holds with new runs, data or an independent implementation. |

## Numbers

| Word in a report | What to picture |
| --- | --- |
| Rate and denominator | If 9 of 12 animals escape, the rate is 75%. The denominator is 12. Check whether a report counted all animals or only those still alive. |
| Lower store | When an animal needs two foods we often track whichever reserve is less full at each step. At 90% fruit and 10% seeds the lower store is 10%. It is a way to notice a shortage a simple average could hide. |
| Percentage point | A rate rising from 20% to 30% gains 10 percentage points. Relative to its starting rate, that’s a 50% increase. |
| Mean or median | The mean adds all values and divides by their count. The median is the middle value after sorting. |
| Contrast or effect | The difference between two measurements. Check which one was subtracted before interpreting a negative number. |
| Transition table | Read across a row to see how one outcome changes after an intervention. A bite might be prevented entirely, land on the other swimmer or still hit the same one. |
| Pooled and equally weighted results | Pooling families counts each family once. Giving every trained brain equal weight means calculating the result separately for each brain, then averaging. They can differ if some brains produce more families. |
| Conditional result | A result for a subset, such as creatures that survived long enough to meet a second visitor. |
| Interval or bootstrap interval | A range showing how much an estimate varies under a sampling procedure. A bootstrap repeatedly resamples observed units, such as whole training runs. A narrow range across ponds can still hide big differences between brains. |
| Unit of replication | What was independently repeated. Six brains each tested in a thousand worlds give six independently trained brains, even though there were six thousand trials. |
| Ceiling effect | Everyone already scores at the top of the scale. If every swimmer escapes, extra speed might help without improving that score. |
| Chance level | The score expected if a choice carries no useful information. For two equally likely alternatives, guessing gives 50% correct on average. Misses and more than two choices can change that reference. |

## Running the code

| Word in a report | What to picture |
| --- | --- |
| Headless | Run the world without a window or animation. This makes it easier to repeat a test many times. |
| Host or adapter | The host owns the simulation. An adapter translates between the host’s representation of the world and a creature’s measurements and actions. |
| JSON file | A text file containing numbers, lists and named pieces of data. A recording can supply a diagram with the readings from one decision. A network file gives the browser the connections to make new decisions. |
| Inference | Running a trained network on new input. In the pond each animal gets a movement request from its current view, body and private state. |
| PyTorch, tensor and batch | PyTorch is the numerical library used here. A tensor is an array of numbers. A batch groups many examples so they can be processed together. |
| CPU, GPU and CUDA | The CPU is the computer’s general processor. A GPU can run many calculations in parallel. CUDA is the software platform used here for NVIDIA GPU runs. |

[See how one decision works](README.md#inside-pips-brain) · [Follow a complete experiment](POND.md) · [Choose a study](research/README.md)
