# Model card — NeuroSymbolic Street Bike

## Overview
A MuJoCo model of a road motorcycle (290 kg, 1.45 m wheelbase, 25° rake), a Gymnasium environment, a predictive STL runtime
shield, and (to be retrained) SAC and spiking-network (SNN) policies for speed tracking and balance.

## Intended use
- Research and education on learned control, formal runtime monitors and neuromorphic sensing.
- Comparing controllers (PD, SAC, SNN) under an identical, auditable safety layer.

## Out of scope — do NOT use for
- Controlling, or making safety decisions about, a real motorcycle or any road vehicle.
- Any claim about real-world safety, certification or regulatory compliance.

## Design assumptions
- Rigid-body bike, ellipsoid tyres, constant friction per episode, drive force applied at the centre of mass.
- Wind gusts are a roll torque on the chassis (training: ±50 N·m at 5 % per step). Operating envelope for the safety claims is the
  **Supported Envelope** in `spec/requirements.md` (3.5–4.5 m/s, μ 0.7–1.1, gusts ≤ 80 N·m).
- Parameters are typical of road motorcycles, not of one specific bike (`PARAMETERS.md`).

## Evaluation (what was measured)
- 22 automated tests (physics, geometry, randomisation, shield, requirements). Outcome per requirement: `audit/traceability_latest.md`.
- Falsification search (`src/falsify.py`): 0 counterexamples in the Supported Envelope (3 held-out seeds × 3 stand-in policies × 300 simulations); counterexamples exist outside it.
- Shield comparison with stand-in policies (`src/eval_shield.py`, 20 episodes per cell): at 3.5 m/s the new shield had 0/20 falls
  against 14–20/20 for the legacy shield; at 2.5 m/s 2–5/20; 44–90 % of steps were interventions.

## Not validated
- No comparison with measured data from a real motorcycle; no validation against the Whipple/Meijaard benchmark.
- SAC and SNN have **not** been retrained or evaluated on the corrected environment; no learned-policy results exist yet.
- Stand-in policies (zero / under-damped PD / random) are not trained networks; shield results do not describe SAC/SNN quality.
- Falsification is a search, not a proof. Perception (DVS) is not in the control loop.

## Limitations and failure modes
See `docs/HAZARD_LOG.md`. Main ones: actuator saturation at low speed, high intervention rate, sensitivity to the declared envelope.

## Maintenance
Every evaluation writes an audit record (`audit/`): commit, dirty flag, seeds, library versions, and file hashes.

**What R1 proves — and what it does not.** With the shield active from a predicted roll of 0.05 rad and a 0.3 s hold, the closed loop is
mostly the PD recovery controller. R1 states that *PD recovery + stand-in policies* did not fall inside the Supported Envelope.
It does **not** state that any learned policy (SAC/SNN) is safe. Every result must be reported together with the **intervention rate**
(share of steps where the shield overrode the policy): measured 62% for SAC and 67% for the SNN under adversarial gusts, against 10% for the SNN under the
default random gusts. The SNN alone fell in 99/100 adversarial simulations, the PD alone in 0/100.
