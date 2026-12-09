# NeuroSymbolic Street Bike

[![tests](https://github.com/rafaelcontente/neuSymbolic-Street-bike/actions/workflows/tests.yml/badge.svg)](https://github.com/rafaelcontente/neuSymbolic-Street-bike/actions/workflows/tests.yml)

A research testbed for **autonomous motorcycle balance and speed control** that combines three ideas:

1. **Learned control**: a Soft Actor-Critic (SAC) policy and a **spiking neural network** (SNN) distilled from it.
2. **Symbolic safety**: a Signal Temporal Logic (STL) **runtime shield** that overrides unsafe actions (Simplex architecture).
3. **Neuromorphic sensing**: an emulated **event camera (DVS)** that produces sparse, asynchronous events from the vehicle state.

A MuJoCo environment provides the physics, a C++ extension implements the DVS emulation, and browser dashboards visualise and stress-test the system.

> **Status in one sentence:** the physical model, shield, tests and tooling are verified (see [Validation](#validation)); the **SAC and SNN policies must be retrained** on the corrected environment, and no learned-policy results are published in this repository yet.

---

## Table of contents

- [Project status](#project-status)
- [Architecture](#architecture)
- [Repository layout](#repository-layout)
- [Quick start](#quick-start)
- [The environment](#the-environment)
- [Physical model](#physical-model)
- [Safety shield](#safety-shield)
- [Learned controllers](#learned-controllers)
- [Event camera (DVS)](#event-camera-dvs)
- [Web dashboards](#web-dashboards)
- [Validation](#validation)
- [Known limitations](#known-limitations)
- [Roadmap](#roadmap)
- [Reproducibility](#reproducibility)
- [References](#references)

---

## Project status

| Component | State | Notes |
|---|---|---|
| MuJoCo bike model | Verified | Realistic mass, wheelbase, rake, trail, friction. Covered by `tests/`. |
| `StreetBikeEnv` | Verified | Roll measured about the forward axis, inertia-consistent randomisation, configurable `target_vel`. |
| STL safety shield | Redesigned and verified | Predictive robustness, early proportional override. Legacy version kept for comparison. |
| SAC policy | **Needs retraining** | Previous checkpoints were trained on the old, incorrect environment. |
| SNN policy | **Needs retraining** | Distilled from SAC; any earlier metrics (e.g. spikes/step) are no longer valid. |
| DVS emulator | Functional | Event generation from state changes; see [limitations](#known-limitations). |
| C++ trajectory simulator | Functional | Simplified pendulum model, independent from MuJoCo. |
| Dashboards | Functional | Trajectory viewer plus standalone JavaScript simulator, validator and scenario calculator. |

---

## Architecture

```
                 ┌──────────────────────────────────────────────┐
                 │                 StreetBikeEnv                │
                 │   MuJoCo physics · 5-D observation · reward  │
                 └───────────────▲──────────────┬───────────────┘
                     action a    │              │  obs = [roll, roll_rate,
                                 │              │         steer, steer_rate, v]
                 ┌───────────────┴──────────────▼───────────────┐
                 │               STL safety shield              │
                 │  rho = max_roll - |roll + tau * roll_rate|   │
                 │  rho >= margin : pass policy action          │
                 │  rho <  margin : PD recovery override        │
                 └───────────────▲──────────────────────────────┘
                                 │ proposed action
          ┌──────────────────────┼───────────────────────┐
          │                      │                       │
   Classical PD            SAC (MLP actor)         SNN actor (LIF, snnTorch)
   (baseline)              (Stable-Baselines3)     distilled from SAC

   obs / state ───────────────►  DVS emulator (C++/pybind11)  ──►  sparse ON/OFF events
```

The shield sits between **any** policy and the environment, so classical, RL and spiking controllers are evaluated under identical safety conditions.

---

## Repository layout

```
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

## Quick start

### Requirements

- Python 3.10+
- A C++14 compiler (for the DVS extension and the trajectory simulator)

```bash
python -m venv venv && source venv/bin/activate
pip install mujoco gymnasium numpy matplotlib torch snntorch stable-baselines3 pybind11 pytest
```

### Run the tests

```bash
python -m pytest tests -q
```

### Build the DVS extension

```bash
python setup.py build_ext --inplace
```

### Evaluate the shield (no trained model needed)

```bash
python src/eval_shield.py
```

### Train the policies

Train and evaluate at a speed where control is actually required (see [Physical model](#physical-model)). Set the environment speed (for example `StreetBikeEnv(target_vel=3.5)`) in the training script, then:

```bash
python src/train_rl.py            # SAC -> models/sac_street_bike.zip
python src/train_and_eval_snn.py  # distil SAC into the SNN
python src/phase2_comparison.py   # PD vs SAC vs SNN
python src/test_shield.py         # SAC with and without the shield
```

### Open the dashboards

```bash
./run.sh   # serves http://localhost:8080/web_dashboard/index.html (macOS: opens the browser)
```

On other platforms run `python -m http.server 8080` and open the URL manually.

### Generate a C++ trajectory for the viewer

```bash
g++ -O3 -std=c++14 sim/moto_sim.cpp -o sim/moto_sim && ./sim/moto_sim   # writes trajectory.json
```

---

## The environment

`StreetBikeEnv(xml_path="mujoco_models/motorcycle.xml", target_vel=5.0)` is a Gymnasium environment.

| | |
|---|---|
| **Observation** (5) | `roll`, `roll_rate`, `steer_angle`, `steer_rate`, `forward_speed` |
| **Action** (2, in [-1, 1]) | steering torque (×15 N·m), drive force (×500 N, applied along the forward axis) |
| **Reward** | `-(v_target - v)² - 5·roll² - 0.001·(steer² + drive²)` |
| **Termination** | `|roll| > 0.8 rad` or chassis height `< 0.3 m` |
| **Truncation** | 1000 steps (5 s at dt = 5 ms) |
| **Disturbance** | roll torque of ±50 N·m applied with 5 % probability per step (wind gust) |
| **Randomisation per episode** | chassis mass ×0.75–1.15 (inertia scaled consistently), tyre friction μ ∈ [0.7, 1.1] on floor and wheels |

Conventions: the bike moves along **+Y**; `roll` is the rotation about the forward axis (positive = lean right); `forward_speed` is the velocity projected on the body forward axis.

---

## Physical model

All parameters are documented and justified in [`PARAMETERS.md`](PARAMETERS.md). Summary:

| Parameter | Value |
|---|---|
| Total mass (bike + rider) | 290 kg (nominal) |
| Wheelbase | 1.45 m |
| Wheel radius | 0.30 m (12 kg rear, 10 kg front) |
| Centre-of-mass height | ≈ 0.62 m |
| Steering rake | 25° |
| Trail | ≈ 0.095 m |
| Fork offset | 0.04 m |
| Tyre profile | Ellipsoid (rounded, allows lean) |

**Self-stability window.** Like real motorcycles, the model is unstable at low speed and nearly self-stable above ≈ 5 m/s. Measured with zero steering control over 20 episodes of 5 s:

| Speed | Falls (no control) |
|---|---|
| 2.5 m/s | 20 / 20 |
| 3.5 m/s | 20 / 20 |
| 5.0 m/s | 2 / 20 |
| ≥ 7 m/s | 0 / 20 |

At the default `target_vel = 5.0` the bike almost balances itself, so a learned controller has little to prove. **Train and evaluate between 2.5 and 4 m/s.**

**Damping matters.** The baseline PD controller with `Kd = 5` is under-damped (12 / 20 falls at 3.5 m/s); `Kd = 20` gives 0 / 20.

**Geometry check.** `src/geometry.py` computes rake, fork offset and trail from the compiled model, and the tests assert they lie in realistic ranges (trail 0.08–0.11 m).

---

## Safety shield

The shield enforces the STL specification **G( |roll| < 0.8 rad )** at runtime.

- **Predictive robustness:** `rho = max_roll - |roll + tau·roll_rate|`, with `tau = 0.2 s`.
- **Pass-through** when `rho >= margin` (default 0.75, i.e. it acts as soon as the predicted lean exceeds ≈ 0.05 rad).
- **Override** otherwise: steering is replaced by a proportional-derivative recovery action (`Kp = 15`, `Kd = 20`); the drive command is preserved.
- A `mode="blend"` option mixes policy and recovery continuously. In our experiments blending with a poor policy was **not** sufficient; early override was.

The previous design applied a constant maximum torque once a threshold was crossed. With the corrected model it did not reduce falls and could increase them, so it was replaced (`stl_shield_legacy.py` is kept for comparison).

`src/eval_shield.py` compares *no shield*, the *legacy shield* and the *new shield* on weak stand-in policies (zero steering, under-damped PD, random actions) at 2.5 and 3.5 m/s, reporting falls with Wilson 95 % confidence intervals and the share of steps with intervention.

> The shield is a classical Simplex-style fallback. Showing that it protects weak policies is **not** evidence about the quality of the SAC or SNN policies. Expect a high intervention rate at low speed.

---

## Learned controllers

**SAC (Stable-Baselines3).** An MLP actor-critic trained on `StreetBikeEnv`.

**SNN actor.** `SpikingActor` (snnTorch) has three leaky integrate-and-fire layers (`beta = 0.9`, threshold 0.5, learnable decay, fast-sigmoid surrogate gradient). Inputs are scaled ×10 so small continuous observations can cross the firing threshold. The network is trained by behaviour cloning from the SAC policy. Spike counts per step are logged as an activity proxy.

> **Retraining required.** Both policies must be retrained on the corrected environment. Any figure obtained with the earlier environment, including spikes per step, is obsolete.

---

## Event camera (DVS)

`src/dvs_simulator.cpp` is a pybind11 module that emits ON/OFF events when state variables change by more than a contrast threshold, producing sparse, asynchronous output. `src/dvs_demo.py` visualises it alongside the controller.

The standalone browser simulator contains a separate DVS emulation that thresholds log-luminance changes of the rendered frame, adds threshold noise and background activity, and shows an exponentially decaying time surface.

Both are **emulations of event-camera behaviour**, not models of a specific sensor (no pixel latency, refractory period or bias calibration).

---

## Web dashboards

In `web_dashboard/`:

| File | Purpose |
|---|---|
| `index.html` | Three.js viewer for the C++ `trajectory.json`. |
| `simulator.html` | Standalone 3D simulator: curved road, lane changes, overtaking, reactive traffic, potholes, oil, puddles, brake tests, cut-ins, g-g diagram, DVS and SNN panels, NeuroSymbolic vs human-assisted comparison. |
| `validation.html` | In-browser verification suite and Monte Carlo evaluation with confidence intervals and parameter sweeps. |
| `scenarios.html` | Scenario calculator: sliders for mass, gravity, grip, wind, obstacle density, traffic and model error; random or fixed seeds; sensitivity sweeps. |

> **Scope note.** `simulator.html`, `validation.html` and `scenarios.html` run a **JavaScript reimplementation** of a simplified single-track model with its own controller. They are **not** the MuJoCo environment and do not run the SAC/SNN policies. Use them for exploration and for testing scenario logic; use `tests/` and `src/` for claims about this project's physics and policies.

---

## Validation

### Automated tests

`tests/test_model.py` (run by CI on every push) checks:

- Mass, wheelbase and centre-of-mass height are within realistic ranges.
- Steering geometry: rake, trail and fork offset.
- Wheel mass and rotational inertia.
- No ground penetration and no spurious contacts.
- Roll is measured about the forward axis, not the lateral axis.
- Randomisation scales inertia with mass; effective friction equals the sampled μ.
- Episodes are reproducible for a fixed seed.
- The bike falls without control at low speed, and PD damping matters.
- Shield unit behaviour and a fall-reduction check at 3.5 m/s.

### Browser validation

`validation.html` additionally runs analytic checks (steady-state lean angle `atan(v²κ/g)`, integrator convergence, determinism, invariants), Monte Carlo runs with Wilson intervals and parameter sweeps for the JavaScript model.

### What is **not** validated

- No comparison against measured data from a real motorcycle.
- No validation against the full Whipple / Meijaard benchmark.
- Learned policies have not been evaluated on the corrected environment.

---

## Known limitations

- **Rigid-body model.** No suspension, tyre temperature, hydroplaning, engine gyroscopics or realistic traction (drive force acts at the centre of mass).
- **Short episodes.** 5 s of simulated time; only straight-line speed tracking is trained. Lane changes, overtaking and obstacle avoidance exist only in the JavaScript simulator.
- **Constant friction per episode**, sampled in a dry-asphalt range.
- **Parameters are typical, not bike-specific.** Replace them with a datasheet for a target motorcycle and re-run the tests.
- **Perception is not modelled** end to end: the controller receives state, not event streams; the DVS is a visualisation and an activity proxy.
- **Shield intervenes frequently** at low speed because the open-loop plant is unstable there.

---

## Roadmap

1. Retrain SAC and the SNN at 2.5–4 m/s; report returns, falls and SNN activity with confidence intervals over fixed seeds.
2. Evaluate learned policies with and without the shield; report intervention rate and fall reduction.
3. Add speed-varying training (curriculum) and the target speed to the observation.
4. Introduce model mismatch (mass, CoG, friction estimation error) in the MuJoCo evaluation.
5. Validate the dynamics against the Meijaard benchmark and, ideally, measured IMU data.
6. Feed event streams to the policy instead of the state vector.

---

## Reproducibility

- Environment episodes are seeded: `env.reset(seed=...)`.
- Shield and controller evaluations use fixed seed ranges; report the seeds with any result.
- Pin dependency versions (`pip freeze`) alongside any published numbers.
- CI runs the full test suite on every push and pull request.

---

## References

- Todorov, Erez, Tassa. *MuJoCo: A physics engine for model-based control.* IROS, 2012.
- Haarnoja et al. *Soft Actor-Critic: Off-Policy Maximum Entropy Deep RL with a Stochastic Actor.* ICML, 2018.
- Eshraghian et al. *Training Spiking Neural Networks Using Lessons From Deep Learning.* Proc. IEEE, 2023 (snnTorch).
- Maler, Nickovic. *Monitoring Temporal Properties of Continuous Signals.* FORMATS, 2004 (Signal Temporal Logic).
- Sha. *Using Simplicity to Control Complexity.* IEEE Software, 2001 (Simplex architecture).
- Meijaard et al. *Linearized dynamics equations for the balance and steer of a bicycle: a benchmark and review.* Proc. R. Soc. A, 2007.
- Cossalter. *Motorcycle Dynamics.* 2nd ed., 2006.
- Gallego et al. *Event-based Vision: A Survey.* IEEE TPAMI, 2022.

---

## License

No license file is currently included. Add one (for example MIT or Apache-2.0) before distributing or accepting contributions.
