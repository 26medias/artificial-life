# Can a body trained to move by sight use smell in the dark?

[Artificial Life](../README.md) · [Study 59 in the research log](README.md#59--can-a-daytime-animal-use-its-memories-after-dark) · [Glossary of senses](../GLOSSARY.md#senses)

> A forager learned to move by sight. Halfway through life the light goes out, but odors remain. Every movement costs something, so being able to recognize a smell helps only if the resulting choices are worth that cost.

**Yes, with an important failure mode.** For bodies that lost sight halfway through life, recognizing materials by smell reduced injuries enough to pay for the extra movement. But when the effects of the materials reversed at the same moment, the cost of using the old association was more than five times its benefit in the stable world.

[Watch the switch](https://26medias.github.io/artificial-life/inspect.html?record=nocturnal-dusk.json) · [Reverse the effects](https://26medias.github.io/artificial-life/inspect.html?record=nocturnal-reversal.json) · [Protocol and pilots](nocturnal-design.md) · [Motor weights](../results/nocturnal/policies/) · [Measurements](../results/nocturnal/evaluation/)

![Net after the switch, time course of the benefit and cost, and transfer to different surfaces and bodies](../results/nocturnal/evaluation/nocturnal.png)

## What the body knows

Each body lives for 96 ticks. It can rest or move in eight directions. It earns one unit for a helpful contact, loses one for an injury and pays .016 for every active movement. The world draws four new materials per life. Each can help or hurt. The simulator knows which. The actor gets its own measurements and consequences.

- Two [sensory encoders](coincidence.md) learned from concurrent optical and chemical measurements in other scenes. The motor was trained only with the optical array. The controller was given a common way of turning measurements around the body into a bearing.
- During a life, the body stores the sensory key preceding each contact and its effect. The controller receives a recalled effect and a match strength. A recurrent network and four regulated concentrations help determine the next action. Two secretions received targets for recent contact. No target specified an escape direction.
- At tick 48 the light vanishes. The body can now sample a chemical trail at eight points. It has no previous frames from that array. A fresh deposit becomes available one tick after release. A trail can outlast its source.

The control reflects some coordinates of every odor key within a life. The same changes apply to writing and reading. Similarity between two odors is preserved exactly. The relation between an odor and a visual memory changes. This intervention tests the value of the learned alignment. It leaves the motor weights, the field and receptors intact.

## Fewer injuries pay for movement

For each training run we evaluated 2,048 new lives in matched conditions. The first encoder helped develop the experiment. All estimates here use the seven other runs, with the first shown separately below. Numbers are averages over the final 48 ticks. We counted every life, including any with no contact.

| Conditions | Gains | Injuries | Active ticks | Net |
|---|---:|---:|---:|---:|
| Light throughout | 1.722 | .840 | 20.39 | +.556 |
| Smell throughout | 1.710 | .899 | 17.99 | +.522 |
| Light to smell | 1.638 | .981 | 20.43 | +.330 |
| Same switch, reflected odor keys | 1.625 | 1.288 | 8.85 | +.196 |
| Same switch, clear contact records once | 1.621 | 1.307 | 7.85 | +.188 |
| Same switch, block recall all life | 1.554 | 1.539 | .48 | +.008 |
| Smell to light | 1.759 | .966 | 15.03 | +.552 |
| Smell to light, reflected odor keys | 1.633 | 1.239 | 10.24 | +.230 |

The primary difference was **+.134** per life after dark (95% interval +.109 to +.158). Using shared keys yielded .013 extra gains and .307 fewer injuries, at a cost of .185 more in movement. The first 12 dark ticks accounted for +.072 of the difference. By the last 12 the gap was +.011. Both groups could collect new records by smell.

Clearing the records once, including a pending visual record, cost .142 (+.116 to +.163). Blocking all recall had a larger effect and also changed the experiences *before* the switch. In the opposite direction, switching from smell to sight, the benefit of shared keys was +.322 (+.281 to +.349).

**Checks.** With either single sense throughout, reflection left every action and block total unchanged. All pre-switch actions and block totals matched within the paired interventions. Paired conditions use the same schedules and random draws. After an action changes, the body can change the scene and its later experiences. The comparisons include those consequences. A second CUDA evaluation of all 23 conditions for all eight actors reproduced the action digests and individual block counts across 36,175,872 decisions.

## When memory costs more than it saves

| Light to smell | Shared | Reflected | Difference | 95% interval |
|---|---:|---:|---:|---:|
| One tick of emissions retained | +.556 | +.262 | +.293 | +.266 to +.317 |
| Standard, eight ticks | +.330 | +.196 | +.134 | +.109 to +.158 |
| Radius .05, 32 rays and three smell sites | +.286 | +.152 | +.133 | +.119 to +.146 |
| Ten surface slots | +.315 | +.187 | +.128 | +.106 to +.146 |
| All surfaces drift | −.062 | −.019 | −.043 | −.050 to −.036 |
| Effects reverse at tick 48 | −.535 | +.178 | −.713 | −.737 to −.675 |

**Reversal.** With shared keys, bodies gave up .440 gains, took .084 more injuries and spent .189 more on movement. The deficit was .199 in the first 12 dark ticks and .167 in the last 12. The change was small relative to the continuing loss. There is no explicit indication that the world has changed.

**Drift.** Without launches toward the body, helpful contacts and injuries were both rare. Using shared keys prevented .008 injuries and produced .003 extra gains. The 3.40 extra movements cost .054. The pressure to escape in training left a costly response in this world.

**Short trails.** Keeping just the latest release improved average net with either coordinate system. This changes both the age and intensity of the stimulus. An older trail can still inform a decision. In [one selected life](nocturnal-design.md#replay-supplement), removing old releases from a material that caused an injury reduced the chance of moving at tick 49 from 83.11% to .13%. The body moved two ticks later and still avoided that contact.

## Every fit

Entries give shared minus reflected net over the second half. Each row has a separately trained motor and encoder pair.

| Seed | To odor | To light | Reversal | Small | Short trail | Drift | Crowded |
|---|---:|---:|---:|---:|---:|---:|---:|
| 167011, pilot encoder | +.123 | +.340 | −.590 | +.094 | +.313 | −.032 | +.157 |
| 167017 | +.139 | +.328 | −.732 | +.148 | +.306 | −.042 | +.107 |
| 167029 | +.073 | +.209 | −.608 | +.098 | +.232 | −.060 | +.071 |
| 167037 | +.112 | +.345 | −.738 | +.120 | +.293 | −.034 | +.161 |
| 167049 | +.129 | +.315 | −.711 | +.121 | +.254 | −.043 | +.137 |
| 167061 | +.143 | +.342 | −.718 | +.141 | +.310 | −.027 | +.144 |
| 167071 | +.158 | +.360 | −.743 | +.153 | +.322 | −.046 | +.147 |
| 167079 | +.187 | +.354 | −.740 | +.152 | +.336 | −.050 | +.130 |

Intervals use 32,768 matched resamples of the seven follow-up fits. They are descriptive and pointwise. Thousands of lives under the same controller share training history. The net is a task return, with no deaths or reproduction. The results show cross-sensory use of individual experience with a supplied spatial convention. They do not establish that the bodies evolved their own senses or learned a general response to changes of environment. [A separate test](rewiring.md) asks whether one body can learn the link between senses.

## Reproduce

Use the [project setup](../README.md#reproduce). The fitted policies use the [archived sensory encoders](../results/coincidence/encoders/). The following commands validate the policies, recover all estimates from individual counts and render the figure on CPU.

```bash
python -m alife.experiments.nocturnal --out results/nocturnal/policies --audit
python -m alife.experiments.evaluate_nocturnal --root results/nocturnal/policies --out results/nocturnal/evaluation --audit
python -m tools.plot_nocturnal
python -m examples.record_nocturnal
python -m unittest tests.test_vapor tests.test_nocturnal
```

With a CUDA build, the first command below repeats the published evaluation and compares action digests and every individual block count. The last two commands train and evaluate new policies under `runs/`. Numerical changes between devices or software versions can change sampled actions.

```bash
python -m alife.experiments.evaluate_nocturnal --root results/nocturnal/policies --out results/nocturnal/evaluation --device cuda --reproduce
python -m alife.experiments.nocturnal --device cuda --graph
python -m alife.experiments.evaluate_nocturnal --device cuda
```

---

**Related experiment** · [Can a moving animal teach itself to recognize smells?](twilight.md)
