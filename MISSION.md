# Artificial Life · Research mission

Build a **general-purpose artificial life research framework** for studying how intelligence, emotion, behavior and adaptation emerge in simulated organisms. Games and simulations are applications of the framework. The colony and other experimental worlds are places to test it.

**How much complexity can emerge from relatively simple physical and cognitive mechanisms, learning, and evolutionary pressure?**

The long-term goal is to observe organisms whose behavior surprises us, whose experiences shape who they become, and whose descendants develop strategies we never explicitly designed.

## What should generalize

Organisms should be assembled from interchangeable systems. A stationary organism, a mobile animal and an unfamiliar fictional body may have different senses, needs, actions and even cognitive modules. The framework should support those differences without embedding any one species in its core.

- **Morphology and physiology.** Bodies determine what an organism can sense and do. Model energy, metabolism, health, fatigue and other internal needs where relevant.
- **Perception.** Let each body sample its surrounding environment before attention selects what matters. Explore encoder-decoder networks that learn sensory embeddings. A sensor can report a color, motion, concentration or contact. Its significance as food, threat, ally or prey is something the organism should be able to learn.
- **A modular, recurrent brain.** Specialized systems exchange signals, maintain private state and can operate on different timescales. Investigate how attention, prediction, memory, motivation and action influence one another.
- **Endocrine regulation and emotion.** Study neural regulation driven by recent sensory embeddings, with accumulation, decay and interactions governed separately. Begin with interpretable emotional dimensions alongside learned latent features. Later compare against a fully learned emotional representation.
- **Memory and behavior.** Support working, episodic and long-term memory. Explore reinforcement learning over the actions a body can perform. Keep a distinction between a motor ability and the strategy an organism develops for using it.
- **Genetics and evolution.** Allow inheritance, variation, reproduction and selection to shape bodies, cognitive predispositions and the capacity to learn.

Start with continuous, top-down 2D worlds. Keep the environment, organism architecture and visualization independently replaceable, with a path to 3D and other environments. Experiments should be able to run without a renderer.

## Three timescales of adaptation

| Timescale | Research target |
|---|---|
| Immediate experience | Conditioning, memory formation and changing internal responses |
| Individual lifetime | Neural plasticity, reinforcement learning, acquired knowledge and individual differences |
| Generations | Inherited traits and neural predispositions, mutation and natural selection |

The starting design is a hybrid brain with shared or inherited base weights and private memories, internal state and individual adaptations. Track what a newborn inherits separately from what its parent acquired through experience.

## Behaviors are research questions

Can organisms discover fear and avoidance, flocking, ambush, cooperation, competition, territoriality, attachment, trust, communication, social learning, tool use or cultural transmission? These are hypotheses to investigate. An experiment can succeed scientifically even when a proposed behavior fails to appear.

For example, to study flocking, give organisms local sensory access to their surroundings, including the motion of other bodies. Measure alignment, cohesion and survival independently. Compare against controls that remove the relevant sensory information and account for shared attraction to resources. If a controller explicitly rewards alignment or implements a flocking rule, label that condition as a designed baseline.

## Standard of evidence

Build a reproducible research platform with parallel, GPU-accelerated training and simulation where useful. Support controlled comparisons, ablations, quantitative behavioral measurements, inspection of internal state and replay of individual histories. Publish hypotheses, assumptions, methods, results, failures and limitations with the code.

Distinguish what was **programmed**, **trained**, **learned within a lifetime** and **selected across generations**. Demonstrate transfer across different organisms or environments before claiming generality. A compelling visualization can help explain evidence, but it cannot establish emergence by itself.

This document records the research direction. The [README](README.md) describes the current implementation and experiments.
