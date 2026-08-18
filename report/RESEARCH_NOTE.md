# XFER-MECH
## Transferable Mechanism Representations Across Robot Embodiments

### Abstract

Robots with different control conventions can express the same physical intent using different low-level action vectors. This project investigates whether a shared world model can factor embodiment-specific control away from reusable physical interaction structure. Three training embodiments expose different invertible raw-action bases for the same 2-D manipulation world. A small embodiment-specific action adapter maps each raw command to a shared latent representation, while a common latent-conditioned dynamics model predicts the resulting state transition. Equivalent physical transitions are paired across embodiments, enabling an alignment loss without semantic action labels. Transfer is evaluated on a held-out embodiment by freezing the shared world model and learning only a new adapter from 16/64/256 transitions.

Do not replace TBD values with invented results. Populate them from `runs/comparison/`.

---

## 1. Problem

A universal robotics software interface can normalize different robots manually. A learned world model faces a related representation problem:

\[
a^{raw}_{robot A} \neq a^{raw}_{robot B}
\]

even when the physical intent is the same.

If the world model entangles low-level command conventions with physical mechanisms, knowledge learned on one embodiment may not transfer.

---

## 2. Research question

> Can paired cross-embodiment transitions induce a shared latent action/mechanism representation that reduces the amount of data required to adapt a world model to a new robot control interface?

---

## 3. Hypothesis

Cross-embodiment latent alignment will improve low-shot transfer because the shared dynamics model is trained on a representation that is less specific to any one robot's command basis.

The benefit should be largest at low shot counts.

This hypothesis can fail if:
- shared dynamics alone already provides sufficient transfer,
- alignment removes useful embodiment information,
- the synthetic transforms are too easy,
- the new embodiment lies too far outside the learned interface family.

---

## 4. Benchmark

Canonical physical action:

\[
a^c=[\Delta x,\Delta y,g].
\]

Embodiment-specific raw command:

\[
a^c=M_e a^r.
\]

The model receives \(a^r\), never \(a^c\).

Three transforms are used during pretraining; a fourth is held out.

---

## 5. Proposed model

For embodiment \(e\):

\[
z_e=A_e(a_e^{raw})
\]

where \(A_e\) is a small action adapter.

Shared dynamics:

\[
\hat{s}_{t+1}=F_\theta(s_t,z_e).
\]

For paired equivalent transitions:

\[
\mathcal{L}_{align}
=
\frac{1}{E}
\sum_e
\|z_e-\bar z\|^2.
\]

Total pretraining objective:

\[
\mathcal L=
\mathcal L_{state}
+\lambda_{align}\mathcal L_{align}
+\lambda_{norm}\mathcal L_{norm}.
\]

No event labels enter this objective.

---

## 6. Baselines

### Scratch
Train a full state/action world model using only K held-out-robot transitions.

### Shared-no-align
Pretrain embodiment adapters and shared dynamics, but remove the explicit latent alignment objective.

### XFER-MECH
Shared architecture with paired alignment.

At held-out adaptation time:
- freeze shared dynamics,
- instantiate new action adapter,
- optimize only the adapter on K transitions.

---

## 7. Evaluation

### Seen prediction
- state MSE,
- object position RMSE,
- attachment accuracy.

### Latent alignment
- paired latent distance,
- paired cosine similarity.

### Semantic probe
Fit a nearest-centroid classifier on frozen latent vectors using evaluation-only event labels.

### Few-shot transfer
K:
- 16,
- 64,
- 256,
- optionally 1024.

Metrics:
- held-out MSE,
- object RMSE,
- attachment accuracy.

### Long-horizon transfer
Use held-out embodiment trajectories and recursively predict:
- 1,
- 5,
- 10,
- 20 steps.

---

## 8. Results template

### Representation

| Model | Paired latent distance ↓ | Cosine similarity ↑ |
|---|---:|---:|
| Shared-no-align | TBD | TBD |
| XFER-MECH | TBD | TBD |

### Held-out next-state transfer

| Shots | Scratch | Shared-no-align | XFER-MECH |
|---:|---:|---:|---:|
| 16 | TBD | TBD | TBD |
| 64 | TBD | TBD | TBD |
| 256 | TBD | TBD | TBD |

### Held-out 20-step rollout

| Shots | Scratch | Shared-no-align | XFER-MECH |
|---:|---:|---:|---:|
| 16 | TBD | TBD | TBD |
| 64 | TBD | TBD | TBD |
| 256 | TBD | TBD | TBD |

---

## 9. Interpretation

A particularly interesting outcome would be:

- seen-robot state prediction is similar for both shared models,
- XFER-MECH has substantially smaller paired latent distance,
- XFER-MECH gives the largest improvement at 16-shot adaptation,
- differences shrink at 256+ shots.

That would support the interpretation that alignment mainly improves **sample-efficient transfer**, not just in-distribution fitting.

---

## 10. Failure analysis

Inspect:
1. which events align poorly,
2. whether gripper sign reversal is harder than XY basis change,
3. whether latent alignment collapses action magnitude,
4. whether carry/grasp transitions transfer differently from free motion,
5. whether long-horizon rollouts amplify adapter calibration error.

---

## 11. Limitations

This experiment only tests control-interface transfer:
- same physical environment,
- same state representation,
- same gripper geometry,
- same raw action dimensionality,
- transforms are invertible and static.

True embodiment transfer includes different:
- kinematics,
- reachability,
- morphology,
- sensing,
- latency,
- action dimensionality.

Those are next-stage experiments.

---

## 12. Research extensions

1. unequal action dimensions,
2. nonlinear adapters,
3. morphology descriptor,
4. zero-shot adapter generation,
5. real retargeted demonstrations,
6. MuJoCo multi-robot benchmark,
7. object-centric vision,
8. mechanism tokens on top of shared latent actions,
9. uncertainty-aware transfer,
10. cross-domain mechanism transfer to another dynamical system.
