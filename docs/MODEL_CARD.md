# Model card — NeuroSymbolic Street Bike

## Overview
A MuJoCo model of a road motorcycle (290 kg, 1.45 m wheelbase, 25° rake), a Gymnasium environment, a predictive STL runtime shield, and
SAC and spiking-network (SNN) policies for speed tracking and balance at 3.5 m/s.

## Intended use
- Research and education on learned control, formal runtime monitors and neuromorphic sensing.
- Comparing controllers (PD, SAC, SNN) under an identical, auditable safety layer.

## Out of scope — do NOT use for
- Controlling, or making safety decisions about, a real motorcycle or any road vehicle.
- Any claim about real-world safety, certification or regulatory compliance.

## What the results mean
- **R1 is about the shield, not the policies.** With the shield active from a predicted roll of 0.05 rad and a 0.3 s hold, the closed loop is mostly the PD recovery
  controller. R1 states that *PD recovery + stand-in policies* did not fall inside the Supported Envelope. It does not state that SAC or the SNN are safe.
- **Always read the fall rate together with the intervention rate.** Measured: SAC 0/40 falls with or without the shield (0% intervention); SNN 0/40 with 10 % overridden under default gusts. Under adversarial falsification (80 N·m gusts), the nominal SNN falls 84/100, adversarial training reduces this to 66/100, but further training hits a generalization ceiling (94/100). The shield is required to reach 0/100 falls (39 % intervention rate).
- **The SNN is a clone of the PD**, trained by behaviour cloning; it inherits its behaviour in benign conditions but not its robustness.
- **The SAC converged** (500k steps, shaped reward). It achieves 0/40 falls and 0/100 under adversarial falsification without the shield, matching the PD baseline.

## Design assumptions
- Rigid-body bike, ellipsoid tyres, constant friction per episode, drive force applied at the centre of mass.
- Wind gusts are a roll torque on the chassis (training: ±50 N·m at 5 % per step). The safety claims hold in the **Supported Envelope** of `spec/requirements.md`
  (3.5–4.5 m/s, μ 0.7–1.1, gusts ≤ 80 N·m).
- Parameters are typical of road motorcycles, not of one specific bike (`PARAMETERS.md`).
- Reward = original terms + alive bonus (+1 per step) and fall penalty (−50): added because the original shape gave no reason to stay upright.

## Evaluation
- 24 automated tests (physics, geometry, randomisation, shield, requirements). Outcome per requirement: CI artifact `audit/traceability_latest.md`.
- Falsification (`src/falsify.py`): 0 counterexamples for PD recovery + stand-in policies inside the SE (2700 simulations, 3 held-out seeds); counterexamples exist outside it.
- Shield comparison with stand-ins (`src/eval_shield.py`, 20 episodes per cell): at 3.5 m/s the new shield 0/20 falls vs 14–20/20 for the legacy shield.
- Learned policies (`src/phase2_comparison.py`, `src/falsify.py --policies snn`): see `spec/requirements.md`, "Learned-policy evidence" (recorded, not reproducible in CI).

## Not validated
- No comparison with measured data from a real motorcycle; no validation against the Whipple/Meijaard benchmark.
- The SAC does not stabilise the bike; the SNN does not stabilise it under adversarial gusts. R8 is **not met**.
- The SNN was trained from the PD teacher only; training used one seed (0) and the numbers have not been repeated across training seeds.
- Falsification is a search, not a proof. Perception (DVS) is not in the control loop.
- The controller knows the true mass, CG and friction (no model mismatch).

## Limitations and failure modes
See `docs/HAZARD_LOG.md`. Main ones: actuator saturation at low speed, shield doing most of the work, fragility of the learned policies to adversarial gusts.

## Maintenance
Every evaluation writes an audit record (`audit/`): commit, dirty flag, seeds, library versions, file hashes, metrics and intervention traces.
In CI the audit folder is uploaded as an artifact; it is not versioned.
