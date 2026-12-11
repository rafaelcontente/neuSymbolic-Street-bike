<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=12,20,24&height=200&section=header&text=NeuroSymbolic%20Street%20Bike&fontSize=48&fontColor=ffffff&animation=fadeIn&desc=Learned%20control%20%C2%B7%20Symbolic%20safety%20%C2%B7%20Neuromorphic%20sensing&descSize=18&descAlignY=72" alt="NeuroSymbolic Street Bike banner" width="100%"/>

### 🏍️ A research testbed for autonomous motorcycle balance — where **spiking networks** meet **formal safety guarantees**

[![Tests](https://img.shields.io/github/actions/workflow/status/rafaelcontente/neuSymbolic-Street-bike/tests.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=white&label=tests&color=2ea44f)](https://github.com/rafaelcontente/neuSymbolic-Street-bike/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![MuJoCo](https://img.shields.io/badge/Physics-MuJoCo-FF6F00?style=for-the-badge)
![C++](https://img.shields.io/badge/C%2B%2B-14-00599C?style=for-the-badge&logo=cplusplus&logoColor=white)

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![snnTorch](https://img.shields.io/badge/snnTorch-Spiking%20NN-8A2BE2?style=flat-square)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-SAC-1E90FF?style=flat-square)
![Three.js](https://img.shields.io/badge/Three.js-Dashboards-000000?style=flat-square&logo=threedotjs&logoColor=white)
![STL](https://img.shields.io/badge/Safety-Signal%20Temporal%20Logic-D62828?style=flat-square)
![Status](https://img.shields.io/badge/policies-need%20retraining-F4A300?style=flat-square)

<a href="#-quick-start"><b>Quick start</b></a> &nbsp;·&nbsp;
<a href="#-architecture"><b>Architecture</b></a> &nbsp;·&nbsp;
<a href="#-safety-shield"><b>Safety shield</b></a> &nbsp;·&nbsp;
<a href="#-web-dashboards"><b>Dashboards</b></a> &nbsp;·&nbsp;
<a href="#-validation"><b>Validation</b></a> &nbsp;·&nbsp;
<a href="#-roadmap"><b>Roadmap</b></a>

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=500&size=18&pause=1200&color=FF9A1F&center=true&vCenter=true&width=720&lines=Balance+an+unstable+two-wheeler+at+low+speed;SAC+%E2%86%92+Spiking+network+distillation;STL+runtime+shield+with+early+PD+override;Event-camera+(DVS)+emulation+in+C%2B%2B" alt="typing animation"/>

</div>

---

> [!IMPORTANT]
> **Status in one sentence:** the physical model, safety shield, tests and tooling are **verified by automated tests, within the limitations listed below**
> (no comparison with real vehicle data); the **SAC and SNN policies must be retrained** on the corrected environment, and **no learned-policy results are published yet**.
> Requirement → test → result: [`spec/requirements.md`](spec/requirements.md) · [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) · [`docs/HAZARD_LOG.md`](docs/HAZARD_LOG.md).

## ✨ Highlights

<table>
<tr>
<td width="25%" valign="top">

### 🧠 Neuromorphic control
Leaky integrate-and-fire actor built with **snnTorch**, distilled from a SAC teacher, with spike counts as an activity proxy.

</td>
<td width="25%" valign="top">

### 🛡️ Formal safety
**STL** runtime shield with *predictive robustness* and early proportional override (Simplex architecture).

</td>
<td width="25%" valign="top">

### 📷 Event camera
C++ / pybind11 **DVS emulator** producing sparse ON/OFF events from state changes.

</td>
<td width="25%" valign="top">

### 🔬 Verified physics
Realistic mass, rake, trail and tyre friction, guarded by an automated **pytest + CI** suite.

</td>
</tr>
</table>

---

## 📚 Table of contents

<details>
<summary><b>Click to expand</b></summary>

- [Project status](#-project-status)
- [Architecture](#-architecture)
- [Repository layout](#-repository-layout)
- [Quick start](#-quick-start)
- [The environment](#-the-environment)
- [Physical model](#-physical-model)
- [Safety shield](#-safety-shield)
- [Learned controllers](#-learned-controllers)
- [Event camera (DVS)](#-event-camera-dvs)
- [Web dashboards](#-web-dashboards)
- [Validation](#-validation)
- [Known limitations](#-known-limitations)
- [Roadmap](#-roadmap)
- [Reproducibility](#-reproducibility)
- [References](#-references)

</details>

---

## 🚦 Project status

| Component | State | Notes |
|---|---|---|
| MuJoCo bike model | ![tested](https://img.shields.io/badge/-verified%20by%20tests-2ea44f?style=flat-square) | Realistic mass, wheelbase, rake, trail and friction; no real-vehicle data. |
| `StreetBikeEnv` | ![verified](https://img.shields.io/badge/-verified-2ea44f?style=flat-square) | Roll about the forward axis, inertia-consistent randomisation, configurable `target_vel`. |
| STL safety shield | ![tested](https://img.shields.io/badge/-verified%20by%20tests-2ea44f?style=flat-square) | Early PD override with 0.3 s hysteresis; no counterexample found inside the Supported Envelope, counterexamples exist outside it. |
| SAC policy | ![not converged](https://img.shields.io/badge/-did%20not%20converge-D62828?style=flat-square) | 190 k steps at 3.5 m/s: 40/40 falls without the shield. Retraining ideas in the roadmap. |
| SNN policy | ![partial](https://img.shields.io/badge/-trained%20(PD%20clone)-F4A300?style=flat-square) | 4/40 falls (default gusts), 99/100 under adversarial gusts without the shield. |
| DVS emulator | ![functional](https://img.shields.io/badge/-functional-1E90FF?style=flat-square) | Event generation from state changes (see [limitations](#-known-limitations)). |
| C++ trajectory simulator | ![functional](https://img.shields.io/badge/-functional-1E90FF?style=flat-square) | Simplified pendulum model, independent from MuJoCo. |
| Dashboards | ![functional](https://img.shields.io/badge/-functional-1E90FF?style=flat-square) | Trajectory viewer + standalone JavaScript simulator, validator and scenario calculator. |

---

## 🧩 Architecture

```mermaid
flowchart LR
    subgraph POL["Controllers (interchangeable)"]
        PD["Classical PD<br/>baseline"]
        SAC["SAC<br/>MLP actor-critic"]
        SNN["SNN actor<br/>LIF · snnTorch"]
        SAC -. "behaviour cloning" .-> SNN
    end

    SH{{"🛡️ STL shield<br/>ρ = ρmax − |roll + τ·roll_rate|"}}
    ENV[("🏍️ StreetBikeEnv<br/>MuJoCo physics")]
    DVS["📷 DVS emulator<br/>C++ / pybind11"]

    PD --> SH
    SAC --> SH
    SNN --> SH
    SH -- "safe action" --> ENV
    ENV -- "obs = roll, roll_rate,<br/>steer, steer_rate, v" --> POL
    ENV -- "state changes" --> DVS
    DVS -- "sparse ON/OFF events" --> VIZ["Visualisation &<br/>activity proxy"]

    classDef safe fill:#2b0f12,stroke:#D62828,color:#ffd6d6;
    classDef learn fill:#14213d,stroke:#1E90FF,color:#d6e8ff;
    classDef phys fill:#1d2b12,stroke:#2ea44f,color:#d9ffd9;
    class SH safe
    class PD,SAC,SNN learn
    class ENV phys
```

The shield sits between **any** policy and the environment, so classical, RL and spiking controllers are evaluated under identical safety conditions.

---

## 🗂️ Repository layout

```text
.
├── mujoco_models/
│   └── motorcycle.xml          # Bike model (290 kg, 1.45 m wheelbase, 25° rake)
├── src/
│   ├── bike_env.py             # Gymnasium environment (StreetBikeEnv)
│   ├── geometry.py             # Rake / offset / trail computed from the MJCF model
│   ├── stl_shield.py           # Predictive STL shield (current)
│   ├── stl_shield_legacy.py    # Previous bang-bang shield (kept for comparison)
│   ├── eval_shield.py          # Shield evaluation with Wilson confidence intervals
│   ├── snn_policy.py           # Spiking actor (snnTorch LIF layers)
│   ├── train_rl.py             # SAC training
│   ├── retrain_sac.py          # SAC retraining entry point
│   ├── train_and_eval_snn.py   # Behaviour-cloning distillation of SAC into the SNN
│   ├── phase2_comparison.py    # PD vs SAC vs SNN comparison table
│   ├── test_shield.py          # Shield evaluation on a trained SAC policy
│   ├── dvs_demo.py             # Live DVS visualisation
│   └── dvs_simulator.cpp       # Event-camera emulator (pybind11 module)
├── sim/
│   └── moto_sim.cpp            # C++ trajectory generator (simplified model)
├── web_dashboard/              # Browser dashboards (see below)
├── tests/
│   └── test_model.py           # Automated physics / environment / shield tests
├── PARAMETERS.md               # Model parameters with justification
├── setup.py                    # Builds the dvs_simulator extension
├── run.sh                      # Serves the dashboard on localhost:8080
└── .github/workflows/tests.yml # CI: pytest on every push
```

---

## 🚀 Quick start

**Requirements:** Python 3.10+ and a C++14 compiler (DVS extension and trajectory simulator).

```bash
python -m venv venv && source venv/bin/activate
pip install mujoco gymnasium numpy matplotlib torch snntorch stable-baselines3 pybind11 pytest
```

<table>
<tr><th>Goal</th><th>Command</th></tr>
<tr><td>✅ Run the test suite</td><td>

```bash
python -m pytest tests -q
```

</td></tr>
<tr><td>🔧 Build the DVS extension</td><td>

```bash
python setup.py build_ext --inplace
```

</td></tr>
<tr><td>🛡️ Evaluate the shield <i>(no trained model needed)</i></td><td>

```bash
python src/eval_shield.py
```

</td></tr>
<tr><td>🌐 Open the dashboards</td><td>

```bash
./run.sh      # or: python -m http.server 8080
```

</td></tr>
<tr><td>🛤️ Generate a C++ trajectory</td><td>

```bash
g++ -O3 -std=c++14 sim/moto_sim.cpp -o sim/moto_sim && ./sim/moto_sim   # writes trajectory.json
```

</td></tr>
</table>

### Train the policies

> [!TIP]
> Train and evaluate at a speed where control is actually required (2.5–4 m/s). Set it in the environment, e.g. `StreetBikeEnv(target_vel=3.5)`. At the default 5 m/s the bike almost balances itself (see [Physical model](#-physical-model)).

```bash
python src/train_rl.py            # SAC            -> models/sac_street_bike.zip
python src/train_and_eval_snn.py  # distil SAC into the SNN
python src/phase2_comparison.py   # PD vs SAC vs SNN
python src/test_shield.py         # SAC with and without the shield
```

---

## 🌍 The environment

`StreetBikeEnv(xml_path="mujoco_models/motorcycle.xml", target_vel=5.0)` is a [Gymnasium](https://gymnasium.farama.org/) environment.

| | |
|---|---|
| 👁️ **Observation** (5) | `roll`, `roll_rate`, `steer_angle`, `steer_rate`, `forward_speed` |
| 🎮 **Action** (2, in [-1, 1]) | steering torque (×15 N·m), drive force (×500 N, along the forward axis) |
| 🏆 **Reward** | `−(v_target − v)² − 5·roll² − 0.001·(steer² + drive²)` |
| 💥 **Termination** | `\|roll\| > 0.8 rad` or chassis height `< 0.3 m` |
| ⏱️ **Truncation** | 1000 steps (5 s at dt = 5 ms) |
| 🌬️ **Disturbance** | ±50 N·m roll torque with 5 % probability per step (wind gust) |
| 🎲 **Randomisation** | chassis mass ×0.75–1.15 (inertia scaled consistently), tyre friction μ ∈ [0.7, 1.1] on floor *and* wheels |

> [!NOTE]
> Conventions: the bike moves along **+Y**; `roll` is the rotation about the forward axis (positive = lean right); `forward_speed` is the velocity projected on the body forward axis.

---

## ⚙️ Physical model

All parameters are justified in [`PARAMETERS.md`](PARAMETERS.md).

| Parameter | Value |
|---|---|
| Total mass (bike + rider) | **290 kg** (nominal) |
| Wheelbase | **1.45 m** |
| Wheel | R = 0.30 m · 12 kg (rear) · 10 kg (front) |
| Centre-of-mass height | ≈ **0.62 m** |
| Steering rake | **25°** |
| Trail | ≈ **0.095 m** |
| Fork offset | **0.04 m** |
| Tyre profile | Ellipsoid (rounded, allows lean) |

### The self-stability window

Like real motorcycles, the model is **unstable at low speed** and nearly self-stable above ≈ 5 m/s. Measured with zero steering control, 20 episodes of 5 s each:

```diff
- 2.5 m/s   20 / 20 falls     unstable      <-- train and evaluate here
- 3.5 m/s   20 / 20 falls     unstable      <-- train and evaluate here
! 5.0 m/s    2 / 20 falls     borderline    (default target speed)
+ 7.0 m/s    0 / 20 falls     self-stable
+ 10  m/s    0 / 20 falls     self-stable
```

> [!WARNING]
> At the default `target_vel = 5.0` a learned controller has little to prove. Use 2.5–4 m/s for meaningful results.

**Damping matters.** The baseline PD with `Kd = 5` is under-damped (12 / 20 falls at 3.5 m/s); `Kd = 20` gives **0 / 20**.

**Geometry check.** `src/geometry.py` computes rake, fork offset and trail from the compiled model, and the tests assert they lie in realistic ranges (trail 0.08–0.11 m).

---

## 🛡️ Safety shield

The shield enforces the STL specification

$$\mathbf{G}\,\big(\,|\text{roll}| < 0.8\ \text{rad}\,\big)$$

at runtime, using **predictive robustness**:

$$\rho = \rho_{\max} - \left|\,\text{roll} + \tau\cdot\dot{\text{roll}}\,\right|, \qquad \tau = 0.2\ \text{s}$$

```mermaid
flowchart TD
    A["Policy action a_π"] --> B{"ρ ≥ margin ?"}
    B -- "yes · safe" --> C["Pass a_π unchanged"]
    B -- "no · risk predicted" --> D["Steering ← PD recovery<br/>Kp = 15 · Kd = 20<br/>(drive command preserved)"]
    C --> E["Environment"]
    D --> E

    classDef ok fill:#102a1a,stroke:#2ea44f,color:#d9ffd9;
    classDef bad fill:#2b0f12,stroke:#D62828,color:#ffd6d6;
    class C ok
    class D bad
```

- **Default margin = 0.75** → the shield acts as soon as the predicted lean exceeds ≈ 0.05 rad (*early intervention*).
- `mode="override"` replaces the steering command; `mode="blend"` mixes policy and recovery continuously.
- In our experiments **blending with a poor policy was not enough; early override was.**

<details>
<summary><b>Why the previous shield was replaced</b></summary>

The legacy design applied a constant maximum torque once a threshold was crossed. With the corrected model it did not reduce falls and could increase them. It is kept as `stl_shield_legacy.py` so `eval_shield.py` can compare all three configurations (no shield / legacy / new).

</details>

`src/eval_shield.py` evaluates weak stand-in policies (zero steering, under-damped PD, random actions) at 2.5 and 3.5 m/s and reports falls with **Wilson 95 % confidence intervals** plus the share of steps with intervention.

> [!CAUTION]
> The shield is a classical Simplex-style fallback. Showing that it protects *weak* policies is **not** evidence about the quality of the SAC or SNN policies. Expect a high intervention rate at low speed, where the open-loop plant is unstable.

---

## 🧠 Learned controllers

| | **SAC** | **SNN actor** |
|---|---|---|
| Library | Stable-Baselines3 | snnTorch + PyTorch |
| Architecture | MLP actor-critic | 3 × leaky integrate-and-fire layers |
| Neuron | — | β = 0.9 (learnable), threshold 0.5, fast-sigmoid surrogate gradient |
| Training | Off-policy RL on `StreetBikeEnv` | Behaviour cloning from the SAC policy |
| Activity metric | — | Spike counts per step (activity proxy) |

Inputs to the SNN are scaled ×10 so small continuous observations can cross the firing threshold.

> [!IMPORTANT]
> **Retraining required.** Both policies must be retrained on the corrected environment. Any figure obtained with the earlier environment — including spikes per step — is obsolete.

---

## 📷 Event camera (DVS)

`src/dvs_simulator.cpp` is a **pybind11** module that emits ON/OFF events when state variables change by more than a contrast threshold, producing sparse, asynchronous output. `src/dvs_demo.py` visualises it alongside the controller.

The browser simulator contains a separate emulation that thresholds log-luminance changes of the rendered frame, adds threshold noise and background activity, and renders an exponentially decaying **time surface** (🔴 ON · 🔵 OFF).

Both are *emulations of event-camera behaviour*, not models of a specific sensor (no pixel latency, refractory period or bias calibration).

---

## 🖥️ Web dashboards

Located in `web_dashboard/`:

| File | What it does |
|---|---|
| 🎞️ `index.html` | Three.js viewer for the C++ `trajectory.json`. |
| 🏍️ `simulator.html` | Standalone 3D simulator: curved road, lane changes, overtaking, reactive traffic, potholes, oil, puddles, brake tests, cut-ins, g-g diagram, DVS and SNN panels, NeuroSymbolic vs human-assisted comparison. |
| 🧪 `validation.html` | In-browser verification suite, Monte Carlo evaluation with confidence intervals and parameter sweeps. |
| 🎛️ `scenarios.html` | Scenario calculator: sliders for mass, gravity, grip, wind, obstacle density, traffic and model error; random or fixed seeds; sensitivity sweeps. |

> [!NOTE]
> `simulator.html`, `validation.html` and `scenarios.html` run a **JavaScript reimplementation** of a simplified single-track model with its own controller. They are **not** the MuJoCo environment and do **not** run the SAC/SNN policies. Use them for exploration and scenario logic; use `tests/` and `src/` for claims about this project's physics and policies.

---

## ✅ Validation

### Automated tests (CI on every push)

`tests/test_model.py` checks:

- [x] Mass, wheelbase and centre-of-mass height within realistic ranges
- [x] Steering geometry: rake, trail and fork offset
- [x] Wheel mass and rotational inertia
- [x] No ground penetration and no spurious contacts
- [x] Roll measured about the forward axis, not the lateral axis
- [x] Randomisation scales inertia with mass; effective friction equals the sampled μ
- [x] Reproducible episodes for a fixed seed
- [x] The bike falls without control at low speed, and PD damping matters
- [x] Shield unit behaviour and a fall-reduction check at 3.5 m/s

### Browser validation

`validation.html` adds analytic checks (steady-state lean `atan(v²κ/g)`, integrator convergence, determinism, invariants), Monte Carlo runs with Wilson intervals and parameter sweeps — for the JavaScript model.

### Auditability and falsification
- `python -m pytest tests -q` writes `audit/traceability_latest.md` (requirement → tests → outcome, with commit).
- `python src/eval_shield.py` and `python src/falsify.py` write audit records (commit, seeds, versions, metrics) and shield intervention traces to `audit/`.
- `python src/falsify.py --replay audit/counterexamples/<file>.json` reproduces an archived counterexample.
- Each intervention carries a message such as `rho=0.750 < margin 0.75 | roll=+0.014 rad ... override: steer +0.00 -> -0.38 (PD Kp=15.0, Kd=20.0 ...)`.

### What is **not** validated

- [ ] Comparison against measured data from a real motorcycle
- [ ] Validation against the full Whipple / Meijaard benchmark
- [ ] Learned policies evaluated on the corrected environment

---

## ⚠️ Known limitations

- **Rigid-body model:** no suspension, tyre temperature, hydroplaning, engine gyroscopics or realistic traction (drive force acts at the centre of mass).
- **Short episodes:** 5 s of simulated time; only straight-line speed tracking is trained. Lane changes, overtaking and obstacle avoidance exist only in the JavaScript simulator.
- **Constant friction per episode**, sampled in a dry-asphalt range.
- **Typical, not bike-specific parameters.** Replace them with a datasheet for a target motorcycle and re-run the tests.
- **Perception not modelled end to end:** the controller receives state, not event streams; the DVS is a visualisation and an activity proxy.
- **Frequent shield intervention** at low speed, because the open-loop plant is unstable there.

---

## 🗺️ Roadmap

- [ ] Make the SAC converge (more steps, frame skip, PD warm start); retrain the SNN with adversarial gusts and several training seeds; keep reporting fall rate **and** intervention rate
- [ ] Evaluate learned policies with and without the shield (intervention rate, fall reduction)
- [ ] Speed-varying curriculum and target speed in the observation
- [ ] Model mismatch (mass, CoG, friction estimation error) in the MuJoCo evaluation
- [ ] Validate dynamics against the Meijaard benchmark and, ideally, measured IMU data
- [ ] Feed event streams to the policy instead of the state vector

---

## 🔁 Reproducibility

- Episodes are seeded: `env.reset(seed=...)`.
- Shield and controller evaluations use fixed seed ranges — **report the seeds with any result**.
- Pin dependency versions (`pip freeze`) alongside any published numbers.
- CI runs the full test suite on every push and pull request.

---

## 📖 References

- Todorov, Erez, Tassa. *MuJoCo: A physics engine for model-based control.* IROS, 2012.
- Haarnoja et al. *Soft Actor-Critic: Off-Policy Maximum Entropy Deep RL with a Stochastic Actor.* ICML, 2018.
- Eshraghian et al. *Training Spiking Neural Networks Using Lessons From Deep Learning.* Proc. IEEE, 2023 (snnTorch).
- Maler, Nickovic. *Monitoring Temporal Properties of Continuous Signals.* FORMATS, 2004 (Signal Temporal Logic).
- Sha. *Using Simplicity to Control Complexity.* IEEE Software, 2001 (Simplex architecture).
- Meijaard et al. *Linearized dynamics equations for the balance and steer of a bicycle: a benchmark and review.* Proc. R. Soc. A, 2007.
- Cossalter. *Motorcycle Dynamics.* 2nd ed., 2006.
- Gallego et al. *Event-based Vision: A Survey.* IEEE TPAMI, 2022.

---

## 📄 License

Released under the [MIT License](LICENSE).

> [!WARNING]
> This is a **research prototype**. It has not been validated against real vehicle data and must **not** be used to control, or to make safety decisions about, a real motorcycle or any road vehicle.

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=12,20,24&height=100&section=footer" alt="footer" width="100%"/>

**Built to answer one question honestly: can a neuromorphic controller keep an unstable bike upright — and can we prove it stays safe?**

</div>
