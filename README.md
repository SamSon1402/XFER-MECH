# XFER-MECH
## Transferable Mechanism Representations Across Robot Embodiments

XFER-MECH is a research codebase for the question:

> Can multiple robots with different low-level control interfaces learn a shared action/mechanism representation that transfers to a previously unseen embodiment with only a small amount of calibration data?

The project is motivated by a common robotics systems problem: the same physical intent may require different low-level commands on different robots.

```text
Robot A command ─┐
Robot B command ─┼──► same physical interaction
Robot C command ─┘
```

A conventional policy or world model can entangle the robot-specific command basis with the physical consequence. XFER-MECH explicitly separates:

```text
embodiment-specific low-level action
              ↓
      small action adapter
              ↓
     shared latent mechanism
              ↓
       shared world model
              ↓
       physical consequence
```

The central evaluation is **few-shot transfer to a held-out robot interface**.

---

## 1. Research problem

Suppose several robots all perform the physical operation "push the object to the right."

Their low-level action vectors can differ because of:
- controller conventions,
- axis definitions,
- scaling,
- coupling between joints/Cartesian commands,
- gripper sign conventions,
- platform-specific normalization.

A pooled neural model can memorize these interfaces when all embodiments appear during training. That does not answer the harder question:

> Does the learned representation factor robot-specific control away from reusable physical mechanisms?

XFER-MECH studies whether representation alignment across equivalent transitions makes the shared dynamics easier to transfer.

---

## 2. Research questions

### RQ1 — Shared representation
Do equivalent physical transitions from different embodiments map to nearby latent actions?

### RQ2 — Predictive quality
Can one shared world model predict transitions for all seen embodiments?

### RQ3 — Few-shot transfer
When a new embodiment appears, can we freeze the shared world model and learn only a small action adapter from 16/64/256 transitions?

### RQ4 — Alignment ablation
Does explicit cross-embodiment latent alignment improve held-out transfer compared with shared dynamics alone?

### RQ5 — Long-horizon transfer
After few-shot calibration, do held-out-robot rollout errors remain controlled?

---

## 3. Synthetic multi-embodiment benchmark

The environment contains:
- a 2-D gripper,
- two movable objects,
- contact,
- pushing,
- grasp/attachment,
- carrying,
- release.

The environment itself consumes a canonical action:

```text
[dx, dy, grip_command]
```

Each robot embodiment exposes a different raw control basis:

\[
a^{canonical} = M_e a^{raw}
\]

where \(M_e\) is different for each embodiment.

The model **never receives the canonical action**.

### Training embodiments

- `franka_like`
- `niryo_like`
- `mobile_arm_like`

### Held-out embodiment

- `unitree_like`

The held-out transform is unseen during representation pretraining.

---

## 4. Why paired transitions are useful

During benchmark generation, the same canonical transition is expressed through each robot's raw command interface.

For example:

```text
physical intent: move +x while closing

franka_like raw:      [ 0.10,  0.00, -1.00]
niryo_like raw:       [ 0.06, -0.07,  0.91]
mobile_arm_like raw:  [ 0.13,  0.04, -0.72]

all produce the same canonical transition
```

These paired observations allow a representation-learning objective:

\[
\mathcal{L}_{align}
=
\frac{1}{E}\sum_e
\|z_e-\bar z\|^2
\]

without supplying semantic labels such as "grasp" or "push."

Ground-truth event labels are reserved for evaluation/probing.

---

## 5. Models

### `scratch`
A world model trained from scratch on only the held-out robot's few-shot examples.

### `shared_noalign`
Pretrain:
- one action adapter per seen embodiment,
- one shared dynamics model.

No explicit requirement forces equivalent actions into the same latent region.

At transfer time:
- freeze shared dynamics,
- create a new adapter for the held-out embodiment,
- train only that adapter.

### `xfermech`
Same architecture, plus paired latent-alignment loss during pretraining.

At transfer:
- shared world model remains frozen,
- only the held-out embodiment adapter is calibrated.

---

## 6. Architecture

```text
                           ┌─ adapter_A(raw action A) ─┐
state s_t ─────────────────┤                           │
                           ├─ adapter_B(raw action B) ─┼─► shared latent z
                           │                           │
                           └─ adapter_C(raw action C) ─┘
                                                       │
                                                       ▼
                                              shared dynamics
                                               F(s_t, z)
                                                       │
                                                       ▼
                                                    s_t+1
```

Held-out embodiment:

```text
raw action D
    ↓
new small adapter_D     ← learn from K transitions
    ↓
shared latent space
    ↓
FROZEN shared dynamics
    ↓
predicted consequence
```

---

## 7. Setup

Python 3.10+:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
```

Notebook support:

```bash
pip install -e ".[notebook]"
```

---

## 8. Quick start

### Generate paired multi-robot data

```bash
python scripts/generate_data.py --config configs/quick.yaml
```

### Pretrain XFER-MECH

```bash
python scripts/train.py \
  --config configs/quick.yaml \
  --model xfermech \
  --run-name xfermech_quick
```

### Run held-out robot transfer benchmark

```bash
python scripts/transfer_benchmark.py \
  --config configs/quick.yaml \
  --checkpoint runs/xfermech_quick/best.pt
```

### Compare alignment vs no-alignment vs scratch

```bash
python scripts/compare_models.py --config configs/quick.yaml
```

### Inspect latent alignment

```bash
python scripts/visualize_latents.py \
  --config configs/quick.yaml \
  --checkpoint runs/xfermech_quick/best.pt
```

---

## 9. Metrics

### Seen-embodiment prediction
- next-state MSE,
- object-position RMSE,
- attachment accuracy.

### Representation alignment
- mean paired latent distance,
- cross-embodiment cosine similarity.

### Event probe
A nearest-centroid probe is fitted using event labels **after training**.

This asks whether the shared latent representation captures interaction semantics such as:
- move,
- contact,
- push,
- grasp,
- carry,
- release.

The labels never train the representation.

### Few-shot held-out transfer
Evaluate after:
- 16 transitions,
- 64 transitions,
- 256 transitions.

Report:
- held-out next-state MSE,
- object-position RMSE,
- attachment accuracy.

### Held-out rollout
After adapter calibration:
- 1-step,
- 5-step,
- 10-step,
- 20-step recursive rollout MSE.

---

## 10. What would count as a strong result?

Not simply:

> XFER-MECH has the lowest training loss.

More meaningful:

```text
shared_noalign:
  good seen-robot MSE
  but high latent mismatch
  weak 16-shot transfer

xfermech:
  similar seen-robot MSE
  lower paired latent distance
  substantially better 16/64-shot transfer
  more consistent event probe
```

This would suggest that cross-embodiment alignment is learning something reusable rather than merely sharing parameters.

---

## 11. Why this connects to real robotics

Real robot stacks already use manually engineered adapters and canonical interfaces.

A research progression is:

```text
hand-designed robot adapter
        ↓
learned embodiment adapter
        ↓
shared latent action/mechanism space
        ↓
shared world model
        ↓
few-shot calibration to new hardware
```

The repository isolates that hypothesis before introducing real robot calibration, kinematic chains, or vision.

---

## 12. Limitations

This first benchmark intentionally simplifies:
- 2-D manipulation,
- structured state,
- invertible synthetic control transforms,
- same physical gripper geometry,
- no visual observation,
- no different kinematic chains,
- no real actuator latency.

Therefore it tests **representation transfer across control interfaces**, not full embodiment transfer between radically different robots.

---

## 13. Next-stage research

1. non-linear action adapters,
2. different action dimensions with masking,
3. different gripper kinematics,
4. embodiment descriptors and zero-shot transfer,
5. MuJoCo Franka/Niryo/mobile-manipulator environments,
6. partial observation,
7. paired demonstrations collected through retargeting,
8. hierarchical latent mechanisms,
9. transfer from robot dynamics to a second scientific dynamical domain.

---

## 14. Scientific honesty

The codebase provides a complete experiment. It does not pre-claim that alignment improves transfer.

A valid negative result would be:
- shared dynamics already transfers well,
- alignment collapses useful geometry,
- alignment helps only at very low shot counts,
- semantic event structure does not emerge.

Report that honestly.

---

## 15. Package validation

Before packaging, this repository is checked with:
- unit tests,
- dataset generation,
- paired-embodiment pretraining,
- checkpoint loading,
- representation evaluation,
- held-out adapter calibration,
- held-out rollout evaluation.

Smoke results are software validation only; run the research configuration before reporting final results.
