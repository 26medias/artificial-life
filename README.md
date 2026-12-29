# Artificial Life

**What can an organism learn from one encounter? What can it discover in a lifetime? What can it pass on?**

A headless PyTorch framework for studying artificial life. Assemble bodies, receptors, memory, neural regulators and learning rules. Run many worlds in parallel. Branch a life at a decision, change one part and measure what follows.

[**What can we learn from a simulated life?**](RESEARCH.md) Follow three claims that changed under testing, see where they fit in prior research and check the limits of the evidence.

[**What brings a creature back?**](https://26medias.github.io/artificial-life/returns.html) Try three approaches to the same choice. Compare every [recorded return](research/sites.md), [test your own agent](PROBES.md) or [download the Python kit](https://26medias.github.io/artificial-life/return-test.zip).

[**Enter the vivarium**](https://26medias.github.io/artificial-life/vivarium.html) · [Explore recorded lives](https://26medias.github.io/artificial-life/) · [Mission](MISSION.md) · [Framework guide](FRAMEWORK.md) · [Findings by question](FINDINGS.md) · [All studies and data](research/README.md)

In the [live world](VIVARIUM.md), steer a visitor, change the food supply or follow a family. Fork the population before an intervention and watch both histories unfold. [Test the next move](VIVARIUM.md#test-the-next-move) with the visitor hidden or wearing a different color.

[**Download the creature kit**](https://26medias.github.io/artificial-life/creature-kit.zip) to [use these brains in another simulation](HOSTING.md). It includes the local world, eight trained controllers and headless Node examples. No GPU or service required.

[![Three experiments show escape after a memory exchange, learning after a motor reversal and inherited memory capacity under stable and random outcomes.](results/overview.png)](FINDINGS.md)

## Three ways behavior changes

These are three separate experiments. Each changes what the organism can learn or inherit.

**One encounter.** A moving body sees an approaching surface through 64 rays in six spectral bands. After one injury it escapes 89.0% of familiar returns. A twin that experienced a gain escapes 88.5% of the time if it receives just the injury record. Transferring all the other private state together produces no escapes. The shared policy was trained in advance. Each body learns the meaning of a new material from contact.

[Watch the exchange at tick 14](https://26medias.github.io/artificial-life/inspect.html?record=recall.json&tick=14) · [Memory experiment](research/recall.md) · [Exchange code](alife/analysis/factorial.py)

**One lifetime.** Start with zero action weights and a motor mounted at an unknown angle. Each body learns from changes in its own energy. Reverse the motor halfway through life. With full retention, 12 of 1,024 learners finish gaining energy. With 1% weight decay per step, 1,017 do.

[Reverse the motor](https://26medias.github.io/artificial-life/inspect.html?record=motor-reversal.json&tick=320) · [Learning experiment](research/motor-learning.md) · [Private actor and critic](alife/neural/reinforcement.py)

**Generations.** Nine founders compete, feed, reproduce and die. Each new memory slot costs energy. At birth a child inherits a capacity with possible mutation and starts with empty records. From four slots per body, the mean among living bodies rose to 4.63 when materials had stable effects and fell to 2.76 when outcomes were random. Blocking recall nearly removed the gap.

[Follow a family](https://26medias.github.io/artificial-life/inspect.html?record=community-503.json) · [Population experiment and replication](research/capacity.md) · [Reproduction and inheritance](alife/core/genetics.py)

**Can learning spread even if it shortens life?** In [a second series of experiments](FINDINGS.md#can-learning-spread-even-when-it-shortens-life), the inherited tendency to reinforce recent actions rose from zero. On their own, descendants lived 6.89 steps longer when we switched that learning off. A controlled test showed how a shorter life could still provide for more offspring.

## Can they discover flocking?

**Under some conditions.** When a group shared a steering network selected for survival under both hunger and pursuit, 14 bodies traveled close together in the same direction on 53.65% of measured steps in a separate test. Selection under either pressure alone gave less than 0.01%. The score used time alive. The network received a local image and ground readings, with no alignment target.

[Scramble the motion they see](research/pressures.md) and coordinated travel disappears. A network selected without seeing peers can still survive about as long. In [mixed families](research/mixed-travel.md) the advantage of seeing peers depends on how many others can see them.

When [families started with independent random brains](research/turnover.md) and paid for their own offspring, descendants in surviving populations lived **10.4 steps longer** than random families of the same sizes. They traveled together on **3.0%** of steps versus **10.7%** for those controls. The cost of staying alive was lower in this experiment.

[Compare two groups](https://26medias.github.io/artificial-life/inspect.html?record=surface-peers.json) · [Follow the flocking experiments](https://26medias.github.io/artificial-life/?path=flocking#studies)

## Build or test a mechanism

| Question | Reusable components | Evidence |
|---|---|---|
| Can I use a brain in my own simulator? | [External interface](FRAMEWORK.md#run-a-brain-in-another-simulator) | [Python example](examples/hosted.py) · [Equivalence tests](tests/test_host.py) |
| Can an NPC respond to a player's return? | [Game integration guide](HOSTING.md) | [Node example](examples/visitor.cjs) · [Two-visitor test plan](research/visitors-design.md) |
| Can the same brain work in a different body? | [Runtime and component boundaries](FRAMEWORK.md#what-belongs-where) | [2D, 3D and graph worlds](research/README.md#01--can-the-same-lifecycle-support-unlike-bodies-and-worlds) |
| Can smell retrieve a visual memory? | [Private sensory projection](FRAMEWORK.md#learn-a-sensory-association-inside-one-life) | [Change the wiring](research/rewiring.md) |
| Can a body learn from seeing another get hurt? | [Memory of a sensory change](FRAMEWORK.md#remember-what-followed-a-sensation) | [Run the trained networks](https://26medias.github.io/artificial-life/witness.html) · [Study](research/witness.md) |
| Can a body learn routes before it needs them? | [Private transition memory](FRAMEWORK.md#learn-routes-from-sensory-changes) | [Inspect a decision](https://26medias.github.io/artificial-life/routes.html) · [Study](research/routes.md) |
| Which action should a body reinforce? | [Neural control of learning](FRAMEWORK.md#regulate-which-private-weights-change) | [Movement and exchange](research/credit.md) |
| Does an internal signal cause a choice? | [Regulation and bodily needs](FRAMEWORK.md#sense-two-competing-needs) | [Change the signal](research/aftereffect.md) |
| Can a preference spread through a population? | [Shared resource patch](alife/habitats/shared_patch.py) | [Transfer across individuals](research/chains.md) |

The engine can change bodies and worlds without changing how a step runs. A trained controller still depends on its receptors, motor and experience. The studies separate designed mechanisms, offline training, individual learning and selection. A successful escape does not establish subjective fear.

## Reproduce

For the examples below, a sparse checkout fetches the code and the fitted networks they use. Skip this step if you already have the repository.

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/26medias/artificial-life.git
cd artificial-life
git sparse-checkout set alife examples results/navigation/policies results/adaptation/policies \
  results/origin/policies results/nocturnal/policies results/coincidence/encoders
```

On Linux with Python 3.12, install the CPU build and run the paired population example.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . --no-deps
python -m examples.community
```

Open `runs/community.json` in the [trajectory inspector](https://26medias.github.io/artificial-life/inspect.html). The viewer reads the file locally. The same simulation works without a renderer.

```bash
python -m examples.experience                  # branch one individual's memory
python -m examples.hosted                      # run a trained brain in an external world
python -m examples.branch_senses               # learn a link between two senses in motion
python -m examples.branch_memory               # remove a preference, keep the learned routes
python -m examples.inheritance                # rebuild two lives from genes
python -m examples.transfer --worlds 32        # switch bodies and world geometry
```

For the full test suite, data and plotting tools, run `git sparse-checkout disable` if you used the sparse checkout.

```bash
python -m unittest discover -q                 # Python suite
node --test tests/*.cjs                       # optional browser runtime tests
```

The [framework guide](FRAMEWORK.md) describes the runtime, sensing, learned modules, custom bodies, checkpoints and replay. The [research log](research/README.md) links to protocols, training commands, fitted parameters, measurements and limits on the findings. Recorded runs use PyTorch 2.7.1 and Node.js 24. CUDA is optional for these examples.

To regenerate study figures, also run `python -m pip install -r requirements-figures.txt`. Run each study's plotting command from the repository root. The headless simulations can run without Matplotlib. The [overview plot](results/overview.png) reads the three archived summaries. Regenerate it with `python -m tools.plot_overview`.
