# Can a body learn which action to reinforce?

[Artificial Life](../README.md) · [Study 34 in the research log](README.md#34--which-lesson-should-a-creature-learn-from-a-good-meal) · [Glossary of learning](../GLOSSARY.md#learning)

> An animal moves and runs its pump, then gains energy. Which action deserves the credit? We give the animal enough capacity to adjust only one skill at a time and test how it makes that choice.

Six creatures can move and exchange energy at the same time. Each begins life with an unfamiliar motor and two unfamiliar pump connections. A single change in its energy reserve can reflect both choices, the other bodies' actions and the resources nearby. How should it use that experience?

We gave a neural regulator one decision. It could route each new reinforcement update to either the movement policy or the pump policy. In the first 128 decisions, its learners gained **27.5% more net energy** than the best fixed lottery and **14.5% more** than the best constant division of the same update. Delaying each individual's update schedule cost 34.0% of early net energy.

Two limits matter. When the learner could fully update both policies, always doing so essentially matched the early result. Over a longer life a fixed split beat the trained regulator on average.

[Protocol and exploratory runs](credit-design.md) · [How it works](../FRAMEWORK.md#regulate-which-private-weights-change) · [All comparisons](../results/credit/evaluation/summary.json) · [Follow one sensory frame](credit-memory.md)

![The early payoff of different update rules, effects of interventions, and net energy in four successive periods](../results/credit/credit.png)

## What learns?

The [private actor and critic](exchange.md) start at zero for every individual. A randomly mounted motor and a randomly connected pump remain fixed for its lifetime. The actor can choose a direction or rest and independently issue one of three pump commands. It learns from changes in its own reserves while competing with five other learners. A transfer loses 10% of its value. A missed pump command still costs energy.

The shared regulator was trained offline, using each body's own net energy. Its encoder and decoder operate at every one of eight bearings. Attention pools stock, scent, surfaces, relative motion and touch. A secretion network reads three recent frames, including central samples, the previous value prediction, reserve change and recent motor use. Four concentrations accumulate and decay separately in the **leaky** network. The **direct** network uses the four current outputs as its recurrent signal. Both have 1,304 fitted parameters including the training baseline. The fitted weights stay fixed at test.

The body can reinforce a recent action positively or negatively. The regulator only changes the size of an update. Both private eligibility traces advance at every step. The critic always learns. A bound on the combined actor weights can still rescale both policies. There is no report of who caused a transfer or which action was useful.

## Compare the rules

A lottery assigns a gain of three to one policy and zero to the other. A split assigns fractional gains totaling three on each step. The table shows the best fixed choice in hindsight separately for each column, among eleven fractions from 0% to 100% for movement. The learned rules keep the same weights throughout. Values are net energy per tick multiplied by 1,000, averaged over six bodies in 512 new worlds.

| Rule | First 128 | Last 128 | All 512 |
|---|---:|---:|---:|
| Leaky, one choice | 4.178 | 8.925 | 7.344 |
| Same choices shifted by 32 | 2.758 | 8.317 | 6.205 |
| Direct, one choice | 3.835 | 7.708 | 6.490 |
| Best fixed lottery | 3.276 (100%) | 8.704 (60%) | 6.350 (90%) |
| Best fixed split | 3.648 (80%) | 10.582 (30%) | 7.920 (40%) |
| Unrestricted leaky | 4.036 | 9.669 | 7.554 |
| Always both at gain 3 | 4.167 | 9.696 | 7.693 |
| Movement 1, pump 3 | 2.564 | 10.436 | 7.678 |
| Original unit gains | 2.295 | 10.333 | 7.520 |
| No actor updates | −6.906 | −7.248 | −7.220 |

The primary early difference against the best fixed lottery was **+.902 [.707, 1.110]**. All eight leaky fits beat both fixed families early. The advantage over the best fixed split was +.531 [.336, .739]. Over 512 decisions that comparison reversed to −.576 [−.926, −.221]. Training lasted 128 decisions per life.

The unrestricted network sampled each update independently. It enabled movement and pump updates about 99% of the time each. The constrained leaky network beat always updating both at full strength in four of eight early comparisons, with mean difference +.011 [−.184, .219]. This experiment imposes a budget on each learning step. It charges no energy for updating weights. The result is conditional on which updates are possible.

## Timing and attention

We replayed each individual's choices of which policy to reinforce. Exact replay reproduced the original decisions. Rotating those choices by 32 steps within each 128-step period preserved every body's update counts. The dummy choice at birth stayed fixed. This control wraps some future choices into the past and serves only as a diagnostic.

| Change confined to regulation | Loss in first 128 | Fits with loss |
|---|---:|---:|
| Delay the update schedule | 1.420 [1.143, 1.729] | 8 |
| Remove all input | .945 [.753, 1.170] | 8 |
| Remove external measurements | .887 [.715, 1.080] | 8 |
| Give each bearing equal weight | .778 [.689, .862] | 8 |
| Hide preceding command use | .455 [.123, .830] | 7 |
| Hide reserve change | .273 [.130, .430] | 7 |
| Hide previous prediction | .113 [.026, .184] | 7 |

The private actor still saw its ordinary measurements and received its reinforcement. With the original schedule, mean early stock intake was 21.564 in the same units. With the delayed schedule it fell to 20.016. Total spending also fell slightly from 16.871 to 16.666. The early net difference involved how well these bodies obtained resources from the environment.

Across the whole run, when the preceding command left the pump idle, the leaky regulator assigned it a mean reinforcement probability of .819 after contact and .327 without contact. With an active pump, the corresponding means were .789 and .146. A direct controller came closer to a touch switch. The [replacement study](credit-memory.md) tests the resulting simple rules and isolates the recurrent influence of earlier sensations.

## Change the body or the other learners

Retaining 55% of previous velocity put all tested systems in deficit early on. The leaky network averaged −.439, the best lottery −.793 and the best split −.588. The advantage over the split was uncertain at +.148 [−.003, .317]. Over the full life the split won in all eight comparisons.

In a different test only one body's regulator varied. Five others assigned updates by a fixed 50% lottery. In the first 128 decisions the focal leaky learner gained 5.396 versus 2.838 for the best fixed lottery, a difference of +2.558 [2.322, 2.799]. Over all 512 decisions the difference was +2.350 [2.161, 2.541]. The focal advantage and the outcome of changing all six bodies are different measures.

All brackets are descriptive 95% percentile intervals from 32,768 paired resamples of the eight training indices, conditional on the test worlds. Fixed controls use the same initial conditions and draw tapes. The leaky early estimates ranged from 3.729 to 4.635. Each life had ample reserves, no births and no deaths. Evidence for rapid learning does not establish selection or survival.

## Reproduce and audit

Use the [framework installation](../FRAMEWORK.md) and a CUDA build of the recorded PyTorch version for the full training run. The capture flag replays a fixed computation with fresh physical scenes and draws. Each of the eight fits in each of three conditions used 480 batches of 192 worlds. The archive contains [constrained fits](../results/credit/policies/), [unrestricted fits](../results/credit/independent/) and [per-world comparisons](../results/credit/evaluation/).

```bash
python -m alife.experiments.train_credit --graph --device cuda --out runs/credit/policies
python -m alife.experiments.train_credit --graph --device cuda --no-budgeted --kinds leaky --out runs/credit/independent
python -m alife.experiments.evaluate_credit --device cuda --root runs/credit --out runs/credit/evaluation
python -m alife.experiments.evaluate_credit --root results/credit --out results/credit/evaluation --audit
python -m tools.plot_credit --root runs/credit/evaluation
```

The audit runs on CPU without training. It checks the fit references, energy identities, physical costs, update probabilities, matching counts and paired summaries. The plot requires Matplotlib and NumPy.

The rollout also checked each reserve update in the actual order used by the simulator. A long sum of small transactions differs from the change in a large single-precision balance. The maximum absolute discrepancy in one step was .0001084 and the largest accumulated over a life was .0160. Across the 163 conditions, the largest absolute mean discrepancy per tick was .00000536. The learner senses its own reserve. The analysis sums actual transaction values. Differences of this scale deserve caution.

---

**Related experiment** · [Does a sensation matter after it leaves short-term memory?](credit-memory.md)
