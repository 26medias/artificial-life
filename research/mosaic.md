# Zero-shot transfer to spatial life

[Artificial Life](../README.md) · [Study 04 in the research log](README.md#04--can-the-same-brain-work-in-another-body) · [Glossary of worlds and bodies](../GLOSSARY.md#worlds-and-bodies)

> Take a brain that chose which sensor to feed through. Put the sensors on a moving body. The same decision now changes what will come into reach next. This is one way to test which skills belong to the brain and which depend on the rest of the animal.

## Question

Does a policy trained on short, independent choices continue to use private experience when each action changes the environment and therefore the next set of choices? Can the same frozen parameters support a rooted organism and a moving organism with different motor mechanics?

A local sensor array samples the physical surface at the tip of every available appendage. Each sample contains six continuous material measurements plus sensor noise. A contact selects one appendage. A rooted organism can withdraw material from that point without relocating. A mobile organism draws itself toward its selected point. A motor with inertia may land elsewhere, introducing uncertainty in the link between the selected measurement and the actual contact. These are explicit body assumptions.

The spatial substrate persists between actions. Neighboring bodies draw from the same finite stores. A body receives the actual benefit or discomfort of its latest contact after settlement. It has no access to the effect map, future fields, neighboring decisions or values for unselected contacts. All controllers are transferred directly from the [sampling assay](adaptation.md), with no gradients or updates to the shared parameters. Each individual still acquires private state. The shared six-feature format and contact binding are deliberate transfer assumptions.

## Planned contrasts

First keep individuals alive for a fixed interval. Use common initial surfaces and new material signatures. Compare net effect per decision with ordinary feedback, erased memories, acute removal of episodic recall and scrambled surface appearance. Include several bodies and a change to the number of spatial dimensions. Measure the effect of reversing the mapping in place. This separates adaptation from survivor selection. Then restore finite energy, reproduction, mortality and competition. Report living counts, resource receipts, births and deaths. An increase in population alone cannot identify an improved strategy and a fixed cap can mask fitness differences.

## Follow-ups chosen after the first spatial evaluation

In the first fixed-cohort run, 47% of contacts of the inertial body landed on a material other than the one at the selected tip. Test whether physically relocating all its receptor sites changes that result. Interpolate the direction of each feeler with the current velocity. If the interpolation fraction equals the motor's inertial coefficient of 0.55, the tips physically occupy this tick's possible landing sites. The controller remains unchanged. Sweep this fraction below and above the motor coefficient. This is a designed coupling between sensors and motors. It uses present body velocity, with no access to other actions or the next environment state.

Initial survival results at replenishment 0.025 showed severe attrition. Hold body costs, mortality, starting populations, seeds and the reversal fixed. Sweep the fraction of missing stock replaced on each tick through 0, 0.025, 0.06, 0.12, 0.25 and 1. Test frozen hybrid and reset controllers across all four bodies. Keeping both population and per-contact outcomes avoids choosing a convenient threshold and overlooking extinction. Transferability to a particular shared sensory representation is narrower than general survival competence.

## Results

![Receptor drift and occupancy under changing replenishment](../results/mosaic/transfer.png)

### A fixed cohort separates learning from survival

All models originally trained on three accessible sites for 32 decisions per life. Here each body has eight sensing sites, and all six bodies in each world remain alive for 96 decisions. No births occur. Each score is mean signed effect per decision over five separately trained policies and 128 paired worlds per policy. The weights receive no further training. A fully replenished beneficial contact yields +1 and a fully available harmful one yields −1. Partial contact scales both effects toward zero. The sign mapping reverses at tick 48, the 49th decision.

| Body | Hybrid | Latent | Recurrent | Hybrid without recall | Without plasticity | Without regulation | Reset | Scrambled |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rooted | .242 | .242 | .179 | .179 | .209 | .244 | −.001 | −.001 |
| Mobile | .484 | .481 | .395 | .423 | .476 | .481 | .001 | −.002 |
| Inertial | .147 | .147 | .113 | .081 | .132 | .149 | .001 | .002 |
| Mobile 3D | .676 | .678 | .566 | .538 | .662 | .677 | .002 | −.001 |

The spatial tasks retain the same six-channel material and two-channel interoceptive format. The new environment, number of sites, movement, repeated contacts, competition and time horizon all differ from training. The negative controls erase state or replace the texture independently each tick. Their scores stay near zero. A reaction to a particular appearance was insufficient.

The mobile hybrid went from .497 on the twelve decisions before reversal to −.503 on the first decision under the new mapping. It returned to .480 over the final twelve. The preceding, immediate and final means were .228, −.220 and .220 for the rooted body, .186, −.187 and .165 for the inertial body, and .708, −.712 and .701 in 3D. Repeated contact with familiar surfaces can preserve a preference. Nothing in this comparison identifies the specific internal mechanism of reversal detection.

### Sensor and motor correspondence

The inertial body moves by 0.45 times the selected offset plus 0.55 times its previous velocity. Initially its tips sense the full offsets, so 47.2% of contacts reach a different material from the one measured at the selected tip. The mismatch test compares physical material signatures. Landing in a different cell with the same signature counts as a match.

| Contribution of velocity to receptor positions | Different material | Hybrid net | Reset net |
|---:|---:|---:|---:|
| 0.00 | 47.2% | .147 | .001 |
| 0.30 | 20.3% | .233 | .000 |
| 0.50 | 3.9% | .280 | −.003 |
| 0.55 | 0% | .308 | .001 |
| 0.60 | 6.0% | .257 | .001 |
| 0.90 | 40.1% | .054 | −.002 |
| 1.00 | 51.5% | −.002 | −.001 |

Matching receptor placement to the motor more than doubled the original net benefit. At 1.0 the probes coincide and directional information disappears. Changing the placement also changes the spatial footprint, available contrasts, choices and subsequent path. Thus the score difference is the total effect of a placement intervention. It cannot all be assigned to mismatch frequency. The [full sweep](../results/mosaic/placement.json) includes eleven settings and individual world scores.

### Finite lives and shared stores

Restore birth, energy limits and death. Each world begins with eight founders and has capacity for 24. The following numbers count runs with anyone alive at tick 400. The denominator in each cell is 640 runs, comprising five policies applied to the **same 128 initial worlds from one batch seed**. They are paired observations. Treating them as 640 independent environmental replications would overstate precision.

| Fraction of missing stock replaced per tick | Rooted | Mobile | Inertial | Mobile 3D |
|---:|---:|---:|---:|---:|
| 0% | 0 | 0 | 0 | 0 |
| 2.5% | 0 | 233 | 0 | 561 |
| 6% | 53 | 638 | 18 | 640 |
| 12% | 634 | 640 | 234 | 640 |
| 25% | 640 | 640 | 604 | 640 |
| 100% | 640 | 640 | 627 | 640 |

Every memory-reset mobile population went extinct in this sweep. Rooted reset controls persisted in 3, 19 and 41 runs at the three highest supply rates respectively. In the original 2.5% condition the recurrent control persisted in 41 mobile 2D runs and 300 mobile 3D runs. Both controllers went extinct in every rooted and inertial run at that rate. At 25% the rooted and ordinary mobile hybrid cohorts averaged 24 living bodies at the end, saturating the cap. At 12% the inertial hybrid had 1.21 individuals left per world on average. An average census can conceal both full populations and empty worlds.

The survival experiments impose a maximum lifespan of 130 ticks, so final occupants must include descendants. The first living cohorts transfer no varying traits, and the shared brain is fixed. The persistence result concerns repeated successful lifetimes under one policy. It provides no evidence of genetic improvement. The [inheritance experiment](inheritance.md) tests that separately.

## Physical and experimental details

The world wraps at every edge. The substrate consists of 18 × 18 cells in 2D or 7 × 7 × 7 cells in 3D, each with side 0.25. Bodies have continuous positions. Eight radial points at distance 0.30 use a circle in 2D or Fibonacci directions on a sphere in 3D. Rooted bodies remain stationary. Regular mobile bodies move to the chosen point. Inertial bodies use the stated velocity update. Final sampling is local and simultaneous. No contact gives the brain any unchosen outcome. The assay uses only this receptor array. Organisms can affect one another through depletion but have no social vision in this study.

Each cell permanently displays one of six randomly assigned signatures. Half the signatures provide energy and half cause damage, with assignments randomized by world. The displayed channels have independent Gaussian noise of standard deviation 0.09. All cells initially contain 0.072 units. Each contact requests 0.035 units. Concurrent requests split scarce stores proportionally. Unusable material is still removed and damage consumes stored energy. Basal cost is 0.0075 plus 0.02 times squared displacement. The fixed cohort has 10 starting energy units, a cap of 12 and replenishment 0.06. These settings prevent death over 96 ticks.

The living cohort has 0.65 starting energy and capacity 1.30. A survivor at least 22 ticks old with energy at least 0.95 can transfer 0.44 units to a newborn if a vacancy is available. Dispersal adds Gaussian displacement with standard deviation 0.35 per dimension. On birth, every private tensor resets. The sign reversal is at tick 200. The 2D and 3D cases differ in cell count, direction layout, local access and frequency of returning to previous cells. We cannot attribute their score difference to dimensionality alone. These are transfer tests for a defined interface, not a claim that the policy can already operate on arbitrary physical inputs.

## Reproduce

```bash
python -m alife.experiments.mosaic --device cuda
python -m alife.experiments.mosaic --device cuda --living
python -m alife.experiments.resilience placement --device cuda
python -m alife.experiments.resilience replenishment --device cuda
python -m unittest tests.test_mosaic tests.test_geometry_extra
python -m pip install -r requirements-figures.txt
python tools/plot_mosaic.py
```

These simulation commands write under `runs/`. The plot uses the published results. Omit the device flag for CPU runs. The original CUDA runs used batch seeds 57191 and 69551. Changing device or batch shape changes the random sequences. Repeated conditions in the placement and replenishment sweeps reproduced their initial per-world outcomes exactly. Tests check the stock and energy budget, unchanged controller weights, probe correspondence, and the invariance of the current decision to the hidden effect field.

[Fixed cohort](../results/mosaic/fixed.json) · [Living cohort](../results/mosaic/lives.json) · [Replenishment sweep](../results/mosaic/replenishment.json) · [Physical adapter](../alife/habitats/mosaic.py)

---

**Related experiment** · [Can evolution find a better place for a sensor?](inheritance.md)
