# When unfamiliar surfaces share a memory

[Artificial Life](../README.md) · [Study 23 in the research log](README.md#23--why-might-a-creature-mistake-a-stranger-for-a-familiar-visitor) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory)

> Two unfamiliar surfaces may leave similar patterns in a creature’s brain. A memory meant for one can overwrite a lesson about the other. Here we can follow exactly which record each encounter changes.

In the [internal signal study](appraisal.md) we held two regulatory concentrations constant throughout training and testing. The resulting organisms still reacted differently to unfamiliar surfaces after one injury. Their only remaining route from the past to an action was a four-entry store of individual experiences.

The key was **which experiences counted as similar**. After one contact, 92.3% of independent new sensory readings were close enough to overwrite its record. Substituting another network's encoder for memory alone brought that fraction down to 0.77%. The organism still recognized the original surface.

![Memory similarity, opening after one contact, voluntary intake and walker survival](../results/addressing/transplant.png)

[Design](addressing-design.md) · [Intervention](../alife/experiments/addressing.py) · [Records](../results/addressing/) · [Paired estimates](../results/addressing/summary.json)

## Change the key while preserving the rest of the organism

The network used the direction of a ten-dimensional embedding to write and query a memory. We separated that path from the embedding used by the rest of the brain. The host kept its own sensory input, action network and state dynamics. A matched donor supplied the transformation from the same six receptor measurements to a memory key. The intervention affected both writing and reading. New decisions and downstream state updates remained live. A copy of the host's own encoder reproduced the unmodified computation.

The **fixed** host was trained with constant concentrations. A **grounded** donor had concentrations trained to anticipate contact outcomes. A **latent** donor learned its own representation without these labels. Each set of controllers shares a training initialization. None learned new network weights during this test. The comparisons use seven sets. The eighth, 108007, was inspected during development and is reported separately.

## A strong response to a new mark depended on broad matching

After one forced opening, compare 4,096 pairs of individuals that had the same sensory input and opposite consequences. Each value below averages the seven fits. Response is the probability of opening after benefit minus the probability after injury. Merge means that the key reached the .88 cosine threshold for rewriting the previous association. It measures what would happen on contact, even if the body refuses.

| Memory key in fixed host | Mean cosine on fresh mark | Would merge | Recall strength | Fresh response | Repeated image | Noisy repeat |
|---|---:|---:|---:|---:|---:|---:|
| Own | .932 | .923 | .536 | .519 | .949 | .949 |
| Grounded | .036 | .008 | .004 | .003 | .949 | .947 |
| Latent | .178 | .010 | .005 | .004 | .949 | .947 |
| Own minus response to zero | .003 | .007 | .004 | .003 | .949 | .947 |
| Original six channels | −.003 | .006 | .003 | .002 | .949 | .947 |
| Own with recall blocked | .932 | .923 | 0 | 0 | 0 | 0 |

The original host opened with probability .9995 after benefit and .4802 after injury on a fresh mark. With grounded keys these probabilities became .9802 and .9772. For an exact repeat, the largest change in the response over fits was below seven billionths. For noisy repeats the average change was .00185.

Subtracting the response to an all-zero reading was enough to remove much of the similarity. This suggests a way for the same architecture to shift between specific recognition and generalization. The centered condition changes the geometry of all addresses. It leaves the inputs to the scoring network unchanged.

## The advantage changed sign with the environment

In the first two columns every image is new. Hidden conditions that favor either harmful or beneficial surfaces switch with probability .075 in the first and .5 in the second. The next two columns use two sites. A site persists with probability .4 or stays for the full life. All four tests use 2,048 lives of 32 decisions. The final column transfers the host to a [walking body](foraging.md) with 256 new lives in a persistent landscape.

| Memory key in fixed host | Fresh, correlated | Fresh, independent | Usual | Permanent | Walker ticks of 96 |
|---|---:|---:|---:|---:|---:|
| Own | .1045 | .0011 | .1773 | .4072 | 43.80 |
| Grounded | −.0017 | .0033 | .1509 | .5659 | 72.56 |
| Latent | −.0011 | .0034 | .1512 | .5658 | 72.33 |
| Centered | −.0019 | .0033 | .1509 | .5661 | — |
| Raw | −.0020 | .0034 | .1510 | .5662 | — |
| Blocked | −.0038 | .0031 | −.0088 | .0017 | — |

Treating an unfamiliar mark as familiar allowed the fixed host to act on recent outcomes when those outcomes predicted the next one. With independent outcomes both versions earned close to zero. The small negative difference on this shared test stream does not imply the keys have information about an independent future draw. Known outcomes of enduring materials, in contrast, remain valuable. Confusing them was costly. In the reverse transplant, giving a grounded walker the fixed keys reduced mean life from 71.30 to 53.54 ticks. For a latent walker the change was 69.07 to 50.19.

For each training seed the table shows the original fixed host minus that same host with grounded keys. The interaction subtracts the difference for independent trials from that for correlated trials. Intervals are descriptive, from 32,768 paired resamples of the seven fits on common test data.

| Seed | Recall strength | Fresh response | Fresh return | Independent return | Interaction | Walker ticks |
|---|---:|---:|---:|---:|---:|---:|
| 108011 | .540 | .519 | .1052 | −.0034 | .1087 | −30.56 |
| 108029 | .500 | .463 | .1042 | −.0017 | .1060 | −27.43 |
| 108047 | .544 | .501 | .1023 | −.0025 | .1047 | −31.52 |
| 108061 | .488 | .455 | .1058 | −.0026 | .1084 | −26.98 |
| 108079 | .554 | .586 | .1084 | −.0013 | .1098 | −27.25 |
| 108089 | .545 | .556 | .1075 | −.0019 | .1094 | −26.89 |
| 108107 | .553 | .534 | .1097 | −.0021 | .1118 | −30.68 |
| Mean | .532 | .516 | .1062 | −.0022 | .1084 | −28.76 |
| 95% interval | [.513, .549] | [.484, .549] | [.1044, .1079] | [−.0027, −.0018] | [.1067, .1100] | [−30.20, −27.52] |

On the excluded seed 108007, the fresh response was .517 with its own keys and .003 with grounded keys. Mean walker duration was 42.74 versus 70.46.

A local memory can serve a second function when the signals normally available for general predictions are fixed. This intervention identifies a mechanism in trained individuals. It leaves open which training gradients produced the geometry or what an organism would learn after adapting to an exchanged encoder. The [inheritance study](recognition.md) asks whether selection can change that geometry through a single inherited difference.

## Reproduce

```bash
python -m alife.experiments.addressing --out results/addressing --audit
python -m alife.experiments.addressing --resume
python -m pip install -r requirements-figures.txt
python -m tools.plot_addressing
```

The first command verifies the block statistics, actions, outcomes and walker measurements for all eight sets including the pilot. The second reads [frozen weights](../results/appraisal/policies/) and writes new measurements to `runs/addressing`.

---

**Related experiment** · [Can evolution change what looks familiar?](recognition.md)
