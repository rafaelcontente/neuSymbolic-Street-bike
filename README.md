<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=12,20,24&height=200&section=header&text=NeuroSymbolic%20Street%20Bike&fontSize=48&fontColor=ffffff&animation=fadeIn&desc=Spiking%20neural%20control%20%C2%B7%20Runtime%20safety%20shield%20%C2%B7%20Event-camera%20sensing&descSize=18&descAlignY=72" alt="NeuroSymbolic Street Bike" width="100%"/>

# Can a spiking neural network keep an unstable motorcycle upright —<br/>and how do you *test* that it stays safe?

**An open, reproducible testbed for learned balance control with a formal-logic safety layer.**<br/>
MuJoCo physics · snnTorch · Signal Temporal Logic · C++ event-camera emulation

[![Tests](https://img.shields.io/github/actions/workflow/status/rafaelcontente/neuSymbolic-Street-bike/tests.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=white&label=tests&color=2ea44f)](https://github.com/rafaelcontente/neuSymbolic-Street-bike/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![MuJoCo](https://img.shields.io/badge/Physics-MuJoCo-FF6F00?style=for-the-badge)
![C++](https://img.shields.io/badge/C%2B%2B-14-00599C?style=for-the-badge&logo=cplusplus&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![snnTorch](https://img.shields.io/badge/snnTorch-Spiking%20NN-8A2BE2?style=flat-square)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-SAC-1E90FF?style=flat-square)
![Three.js](https://img.shields.io/badge/Three.js-Dashboards-000000?style=flat-square&logo=threedotjs&logoColor=white)
![STL](https://img.shields.io/badge/Safety-Signal%20Temporal%20Logic-D62828?style=flat-square)

<a href="#-try-it-in-60-seconds"><b>Try it</b></a> &nbsp;·&nbsp;
<a href="#-results-the-honest-numbers"><b>Results</b></a> &nbsp;·&nbsp;
<a href="#-architecture"><b>Architecture</b></a> &nbsp;·&nbsp;
<a href="#-safety-shield"><b>Safety shield</b></a> &nbsp;·&nbsp;
<a href="#-live-dashboards"><b>Dashboards</b></a> &nbsp;·&nbsp;
<a href="#-roadmap"><b>Roadmap</b></a>

<!-- DEMO: uncomment when docs/media/demo.gif exists (bike balancing + shield intervening).
<img src="docs/media/demo.gif" alt="Demo: SNN controller balancing the bike while the STL shield intervenes" width="85%"/>
-->

</div>

---

> [!IMPORTANT]
> **Status in one sentence:** the physical model, safety shield, tests and tooling are **verified by automated tests, within the limitations listed below** (no comparison with real vehicle data).
> The SAC converged at 500k steps (0/40 falls). The SNN was behaviour-cloned from the PD teacher (0/40 nominal). Falls **without** the shield under 80 N·m adversarial gusts: released checkpoint (`models/snn_actor.pt`): 139/200 (69.5%); five separately trained seeds (`audit/multiseed/`): 165-187/200 (82.5-93.5%).
> Requirement → test → result: [`spec/requirements.md`](spec/requirements.md) · [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) · [`docs/HAZARD_LOG.md`](docs/HAZARD_LOG.md).

---

## 🎯 Why this exists

A motorcycle at low speed is an **inverted pendulum with a steering wheel**: without control it falls in under a second. That makes it a brutally clean benchmark for a question the field keeps asking:

> *Learned controllers are powerful but opaque. Spiking networks are efficient but hard to train. How do you put either one near a safety-critical system — and how would you even know it's safe?*

This repo is a small, fully open answer. It combines three ideas that rarely appear together:

| 🧠 Learned | 🛡️ Symbolic | 📷 Neuromorphic |
|---|---|---|
| PD teacher → **spiking actor** (LIF neurons, snnTorch), plus an SAC (RL) baseline | **STL runtime shield** with predictive robustness (Simplex architecture) | **Event-camera (DVS) emulator** in C++/pybind11 |

The shield sits between *any* policy and the plant, so PD, SAC and SNN controllers are all judged under **identical safety conditions**.

---

## 🏆 What makes it different

- **Falsification, not just success rates.** Every claim ships with seeds, commit hash, Wilson 95% confidence intervals and archived counterexamples you can replay.
- **Requirement → test → result traceability.** Each run regenerates `audit/traceability_latest.md`.
- **It tells you where it breaks.** A hazard log, a model card and an explicit "not validated" list. No hidden caveats.
- **Physics that is checked, not assumed.** Rake, trail, inertia scaling and roll axis are asserted by the test suite (CI on every push).
- **One shield, three controller families:** classical, deep RL and spiking.
- **Runs in your browser.** Four dashboards, no install.

---

## 🚦 Project status

| Component | State | Notes |
|---|---|---|
| MuJoCo bike model | ![tested](https://img.shields.io/badge/-verified%20by%20tests-2ea44f?style=flat-square) | Realistic mass, wheelbase, rake, trail and friction; no real-vehicle data. |
| `StreetBikeEnv` | ![verified](https://img.shields.io/badge/-verified-2ea44f?style=flat-square) | Roll about the forward axis, inertia-consistent randomisation, configurable `target_vel`. |
| STL safety shield | ![tested](https://img.shields.io/badge/-verified%20by%20tests-2ea44f?style=flat-square) | Early PD override with 0.3 s hysteresis; no counterexample found inside the Supported Envelope, counterexamples exist outside it. |
| SAC policy | ![converged](https://img.shields.io/badge/-converged%20(500k)-2ca02c?style=flat-square) | 500k steps at 3.5 m/s: 0/40 falls without the shield, 0/100 under adversarial falsification. |
| SNN policy | ![partial](https://img.shields.io/badge/-trained%20(PD%20clone)-F4A300?style=flat-square) | 0/40 nominal. Under 80 N·m gusts without the shield: 139/200 falls (released checkpoint), 165-187/200 (five seeds). Shield required for safety. |
| DVS emulator | ![functional](https://img.shields.io/badge/-functional-1E90FF?style=flat-square) | Event generation from state changes (see [limitations](#-known-limitations)). |
| C++ trajectory simulator | ![functional](https://img.shields.io/badge/-functional-1E90FF?style=flat-square) | Simplified pendulum model, independent from MuJoCo. |
| Dashboards | ![functional](https://img.shields.io/badge/-functional-1E90FF?style=flat-square) | Trajectory viewer, standalone JS simulator, validator and scenario calculator. |

---

## 📊 Results (the honest numbers)

3.5 m/s target speed (where the open-loop bike is unstable), seeded episodes, reproducible via the commands below.

| Controller | Nominal (no shield) | Adversarial 80 N·m gusts (no shield) |
|---|---|---|
| Zero control | 20/20 falls at 2.5 and 3.5 m/s | n/a |
| PD (Kd = 20) | 0/20 falls | n/a |
| **SAC** (500k steps) | **0/40 falls** · 0/100 under adversarial falsification | n/a |
| **SNN** (behaviour-cloned from PD) | **0/40 falls** | 139/200 falls (released checkpoint) · 165-187/200 across 5 independent seeds |
| **SNN + STL shield** | _pending_ | _pending_ |

**How to read this:** the spiking actor balances the bike nominally, but without a safety layer it is fragile under strong disturbances. That is exactly the gap the shield is designed to close, and why this repo treats safety as a first-class component, not an afterthought.

### Self-stability window (zero control, 20 episodes × 5 s)

```diff
- 2.5 m/s   20/20 falls   unstable      <-- train and evaluate here
- 3.5 m/s   20/20 falls   unstable      <-- train and evaluate here
! 5.0 m/s    2/20 falls   borderline    (default target speed)
+ 7.0 m/s    0/20 falls   self-stable
+ 10  m/s    0/20 falls   self-stable
```

Like a real motorcycle, the model only becomes self-stable at speed. Benchmarking a learned controller at 5+ m/s proves little; this repo trains and tests where control is actually required.

**Damping matters.** The baseline PD with `Kd = 5` is under-damped (12/20 falls at 3.5 m/s); `Kd = 20` gives **0/20**.

---

## ⚡ Try it in 60 seconds

**Requirements:** Python 3.10+ and a C++14 compiler.

```bash
git clone https://github.com/rafaelcontente/neuSymbolic-Street-bike.git
cd neuSymbolic-Street-bike
python -m venv venv && source venv/bin/activate
pip install mujoco gymnasium numpy matplotlib torch snntorch stable-baselines3 pybind11 pytest
```

| I want to… | Command |
|---|---|
| ✅ Run the full test suite | `python -m pytest tests -q` |
| 🛡️ Evaluate the shield (no trained model needed) | `python src/eval_shield.py` |
| 🔧 Build the DVS event-camera extension | `python setup.py build_ext --inplace` |
| 🌐 Open the browser dashboards | `./run.sh` (or `python -m http.server 8080`) → http://localhost:8080 |
| 🧪 Try to *break* the controller | `python src/falsify.py` |
| 🔁 Replay an archived counterexample | `python src/falsify.py --replay audit/counterexamples/<file>.json` |

**Train the policies**

> [!TIP]
> Train and evaluate at 2.5-4 m/s, e.g. `StreetBikeEnv(target_vel=3.5)`. At the default 5 m/s the bike almost balances itself.

```bash
python src/train_rl.py            # SAC                 -> models/sac_street_bike.zip
python src/train_and_eval_snn.py  # behaviour-clone PD into the SNN
python src/phase2_comparison.py   # PD vs SAC vs SNN
python src/test_shield.py         # SAC with and without the shield
```

---

## 🧩 Architecture

```mermaid
flowchart LR
    subgraph POL["Controllers (interchangeable)"]
        PD["Classical PD<br/>baseline / teacher"]
        SAC["SAC<br/>MLP actor-critic"]
        SNN["SNN actor<br/>LIF · snnTorch"]
        PD -. "behaviour cloning" .-> SNN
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

### Repository layout

```text
.
├── mujoco_models/motorcycle.xml   # Bike model (290 kg, 1.45 m wheelbase, 25° rake)
├── src/
│   ├── bike_env.py                # Gymnasium environment (StreetBikeEnv)
│   ├── geometry.py                # Rake / offset / trail from the MJCF model
│   ├── stl_shield.py              # Predictive STL shield (current)
│   ├── stl_shield_legacy.py       # Previous bang-bang shield (comparison)
│   ├── eval_shield.py             # Shield evaluation, Wilson confidence intervals
│   ├── falsify.py                 # Adversarial falsification + counterexample replay
│   ├── snn_policy.py              # Spiking actor (snnTorch LIF layers)
│   ├── train_rl.py / retrain_sac.py
│   ├── train_and_eval_snn.py      # Behaviour cloning into the SNN
│   ├── phase2_comparison.py       # PD vs SAC vs SNN
│   ├── test_shield.py             # Shield evaluation on a trained SAC policy
│   ├── dvs_demo.py                # Live DVS visualisation
│   └── dvs_simulator.cpp          # Event-camera emulator (pybind11)
├── sim/moto_sim.cpp               # C++ trajectory generator (simplified model)
├── web_dashboard/                 # Browser dashboards
├── tests/test_model.py            # Physics / environment / shield tests
├── spec/ · docs/ · audit/         # Requirements, model card, hazard log, audit records
├── PARAMETERS.md                  # Model parameters with justification
└── .github/workflows/tests.yml    # CI: pytest on every push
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
| 🌬️ **Disturbance** | ±50 N·m roll torque with 5% probability per step (wind gust) |
| 🎲 **Randomisation** | chassis mass ×0.75-1.15 (inertia scaled consistently), tyre friction μ ∈ [0.7, 1.1] |

> [!NOTE]
> The bike moves along **+Y**; `roll` is rotation about the forward axis (positive = lean right).

### Physical model

| Parameter | Value |
|---|---|
| Total mass (bike + rider) | **290 kg** (nominal) |
| Wheelbase | **1.45 m** |
| Wheel | R = 0.30 m · 12 kg (rear) · 10 kg (front) |
| Centre-of-mass height | ≈ **0.62 m** |
| Steering rake / trail / fork offset | **25°** / ≈ **0.095 m** / **0.04 m** |
| Tyre profile | Ellipsoid (rounded, allows lean) |

Geometry is computed from the compiled model by `src/geometry.py`, and the tests assert realistic ranges (trail 0.08-0.11 m). All parameters are justified in [`PARAMETERS.md`](PARAMETERS.md).

---

## 🛡️ Safety shield

The shield enforces the Signal Temporal Logic specification

$$\mathbf{G}\,\big(\,|\text{roll}| < 0.8\ \text{rad}\,\big)$$

using **predictive robustness**, so it acts *before* the limit is crossed:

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

- **Early override beats blending.** In our experiments, mixing a poor policy with the recovery controller was not enough; handing over early was. Default margin 0.75 → the shield acts once predicted lean exceeds ≈ 0.05 rad. `mode="blend"` is available for comparison.
- **Explainable interventions.** Every override logs *why*:
  `rho=0.750 < margin 0.75 | roll=+0.014 rad ... override: steer +0.00 -> -0.38 (PD Kp=15.0, Kd=20.0 ...)`
- **Honest scope.** No counterexample was found inside the Supported Envelope; counterexamples *do* exist outside it, and they are archived and replayable. This is falsification, not formal proof.
- **Legacy shield kept.** `stl_shield_legacy.py` (constant max torque past a threshold) did not reduce falls with the corrected model, so it was replaced. `eval_shield.py` compares no shield / legacy / new, with Wilson 95% CIs, on weak stand-in policies (zero steering, under-damped PD, random).

> [!CAUTION]
> Protecting *weak* policies is not evidence about SAC or SNN quality. Expect a high intervention rate at low speed, where the open-loop plant is unstable.

---

## 🧠 Learned controllers

| | **SAC** | **SNN actor** |
|---|---|---|
| Library | Stable-Baselines3 | snnTorch + PyTorch |
| Architecture | MLP actor-critic | 3 × leaky integrate-and-fire layers |
| Neuron | n/a | β = 0.9 (learnable), threshold 0.5, fast-sigmoid surrogate gradient |
| Training | Off-policy RL on `StreetBikeEnv`, 500k steps | Behaviour cloning from the PD teacher |
| Activity metric | n/a | Spikes per step (activity proxy) |

Inputs to the SNN are scaled ×10 so small continuous observations can cross the firing threshold.

---

## 📷 Event camera (DVS) emulation

`src/dvs_simulator.cpp` is a C++ **pybind11** module that emits sparse, asynchronous ON/OFF events whenever state variables change beyond a contrast threshold. `src/dvs_demo.py` visualises it alongside the controller.

The browser version thresholds log-luminance changes of the rendered frame, adds threshold noise and background activity, and renders a decaying **time surface** (🔴 ON · 🔵 OFF).

These are *emulations of event-camera behaviour*, not models of a specific sensor (no pixel latency, refractory period or bias calibration).

---

## 🖥️ Live dashboards

In `web_dashboard/` (no build step):

| Dashboard | What you get |
|---|---|
| 🏍️ `simulator.html` | 3D simulator: curved road, lane changes, overtaking, reactive traffic, potholes, oil, puddles, brake tests, cut-ins, g-g diagram, DVS + SNN panels, NeuroSymbolic vs human-assisted comparison |
| 🧪 `validation.html` | In-browser verification suite, Monte Carlo with confidence intervals, parameter sweeps |
| 🎛️ `scenarios.html` | Sliders for mass, gravity, grip, wind, obstacle density, traffic, model error; fixed or random seeds; sensitivity sweeps |
| 🎞️ `index.html` | Three.js viewer for the C++ `trajectory.json` |

<!-- SCREENSHOTS: add 2-3 images here (simulator, validation, DVS time surface). -->

---

## 🔬 Validation & auditability

**Automated (CI on every push)**: `tests/test_model.py` checks

- [x] Mass, wheelbase and centre-of-mass height in realistic ranges
- [x] Rake, trail and fork-offset geometry
- [x] Wheel mass and rotational inertia
- [x] No ground penetration or spurious contacts
- [x] Roll measured about the forward axis
- [x] Inertia-consistent mass randomisation; effective friction equals sampled μ
- [x] Seed-reproducible episodes
- [x] Falls without control at low speed; PD damping matters
- [x] Shield unit behaviour and fall reduction at 3.5 m/s

**Browser validation:** `validation.html` runs an in-browser verification suite, Monte Carlo evaluation with confidence intervals and parameter sweeps, so anyone can re-check the JS simulator without installing anything.

**Audit trail**
- `pytest` writes `audit/traceability_latest.md` (requirement → tests → outcome, with commit).
- `eval_shield.py` and `falsify.py` write audit records (commit, seeds, versions, metrics) and intervention traces to `audit/`.
- Deep dives: [`spec/requirements.md`](spec/requirements.md) · [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) · [`docs/HAZARD_LOG.md`](docs/HAZARD_LOG.md) · [`PARAMETERS.md`](PARAMETERS.md)

**Not yet validated (stated up front):**
- [ ] Comparison against measured data from a real motorcycle
- [ ] Full Whipple / Meijaard benchmark
- [ ] SNN + shield under adversarial gusts (result pending)

---

## ⚠️ Known limitations

- **Rigid-body model:** no suspension, tyre temperature, hydroplaning or engine gyroscopics; drive force acts at the centre of mass.
- **Short episodes:** 5 s; only straight-line speed tracking is trained. Lane changes, overtaking and obstacles exist only in the JavaScript simulator.
- **Constant friction per episode**, sampled in a dry-asphalt range.
- **Typical, not bike-specific parameters.** Replace with a datasheet for a target motorcycle and re-run the tests.
- **Perception not modelled end to end:** controllers receive state, not event streams; the DVS is a visualisation and activity proxy.
- **Frequent shield intervention** at low speed, because the open-loop plant is unstable there.

---

## 🗺️ Roadmap

- [ ] Report SNN + shield under adversarial gusts (fall rate **and** intervention rate, with seeds and CIs)
- [ ] Retrain the SNN with adversarial gusts and multiple seeds
- [ ] Validate dynamics against the Meijaard 2007 benchmark (ideally measured IMU data)
- [ ] Speed-varying curriculum with target speed in the observation
- [ ] Model mismatch (mass, CoG, friction estimation error)
- [ ] Feed event streams, not state vectors, to the policy
- [ ] Short technical report / preprint

**Good first contributions:** new baseline controllers, disturbance models, extra STL specifications, benchmark scripts. See [CONTRIBUTING.md](CONTRIBUTING.md).

---

## 🔁 Reproducibility

Episodes are seeded (`env.reset(seed=...)`), evaluations use fixed seed ranges, and CI runs the full suite on every push. **Report seeds with any result** and pin versions with `pip freeze`.

---

## 📖 Cite this work

```bibtex
@software{contente_neurosymbolic_street_bike,
  author = {Contente, Rafael},
  title  = {NeuroSymbolic Street Bike: Spiking control with an STL runtime safety shield},
  year   = {2026},
  url    = {https://github.com/rafaelcontente/neuSymbolic-Street-bike}
}
```

## 📚 References

- Todorov, Erez, Tassa. *MuJoCo: A physics engine for model-based control.* IROS, 2012.
- Haarnoja et al. *Soft Actor-Critic.* ICML, 2018.
- Eshraghian et al. *Training Spiking Neural Networks Using Lessons From Deep Learning.* Proc. IEEE, 2023.
- Maler, Nickovic. *Monitoring Temporal Properties of Continuous Signals.* FORMATS, 2004.
- Sha. *Using Simplicity to Control Complexity.* IEEE Software, 2001.
- Meijaard et al. *Linearized dynamics equations for the balance and steer of a bicycle: a benchmark and review.* Proc. R. Soc. A, 2007.
- Cossalter. *Motorcycle Dynamics.* 2nd ed., 2006.
- Gallego et al. *Event-based Vision: A Survey.* IEEE TPAMI, 2022.

---

## 📄 License

[MIT](LICENSE.md).

> [!WARNING]
> Research prototype. Not validated against real vehicle data. Must **not** be used to control, or make safety decisions about, a real motorcycle or any road vehicle.

<div align="center">

⭐ **If this is useful or interesting, a star helps other researchers find it.**

**Built to answer one question honestly: can a neuromorphic controller keep an unstable bike upright, and how far can we test that it stays safe? (Tested by falsification, not formally proven.)**

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=12,20,24&height=100&section=footer" alt="footer" width="100%"/>

</div>
