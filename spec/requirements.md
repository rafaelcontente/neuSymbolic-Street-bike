# Requirements and traceability

Each requirement maps to automated tests (`tests/`, linked with `@pytest.mark.req("Rn")`). Run `python -m pytest tests -q`;
the outcome per requirement is written to `audit/traceability_latest.{json,md}` (CI artifact, not versioned) together with the commit.

**Evidence levels used below**
- **CI** — reproduced by `pytest` on every push, no trained models needed.
- **Recorded** — produced by a script that needs trained checkpoints (`models/*`); the audit record is archived, but CI cannot reproduce it.

**Supported envelope (SE)** — the conditions under which R1 and R2 are claimed:
speed 3.5–4.5 m/s · tyre μ 0.7–1.1 · mass ×0.75–1.15 · initial |roll| ≤ 0.05 rad · wind gusts: up to 3 pulses of 0.05–0.5 s,
total roll torque clipped at ±80 N·m · shield `hold = 0.3 s`. This envelope is a design assumption, not a measurement of real wind or traffic.

| ID | Requirement | Verified by | Evidence (measured) | Level | Status |
|---|---|---|---|---|---|
| **R0** | Steering torque changes roll, in opposite directions for opposite torques (counter-steering emerges from rake + trail). | `test_steering_influences_roll` | ±15 N·m give ±3.5° roll in 0.2 s, symmetric. | CI | verified by test |
| **R1** | `G(\|roll\| < 0.8 rad)` holds for *PD recovery + stand-in policies* inside the SE. **It does not claim that SAC or the SNN are safe** (see "What R1 proves"). | `test_r1_no_counterexample_in_supported_envelope[×3]`, `test_r1_falsifier_is_able_to_find_falls_without_shield`, `test_shield_unit`, `test_shield_reduces_falls_at_3p5`; `src/falsify.py` | 0 counterexamples in 2700 simulations (3 held-out seeds × 3 stand-in policies × 300). Without hysteresis: 5/200 and 2/200. | CI + recorded | no counterexample found in SE (search, not proof) |
| **R2** | After a single 80 N·m, 0.3 s gust (either sign): no fall, \|roll\| peak < 0.15 rad, \|roll\| < 0.05 rad again within 4.0 s at 3.5 m/s / 1.0 s at 4.5 m/s (mass ×1.15, μ 0.7). | `test_r2_recovery_after_gust[×4]` | peak ≈ 0.08 rad; settling 3.3–3.4 s at 3.5 m/s, 0.4 s at 4.5 m/s. | CI | verified by test |
| **R3** | Every shield intervention is recorded with instant, state, proposed action, applied action, robustness and a human-readable message. | `test_r3_every_intervention_is_recorded_and_explained` | `STLSafetyShield.events` + JSONL traces in `audit/`. | CI | verified by test |
| **R4** | Runs are reproducible and auditable: fixed seeds give identical results; each run stores commit, dirty flag, seeds, library versions, file hashes and metrics; the environment honours its reset options and never ignores an unknown one. | `test_reproducible_with_seed`, `test_r4_audit_record_has_provenance`, `test_env_honours_reset_options_and_external_torque` | `src/audit.py`; every evaluation/training script writes a record. | CI | verified by test |
| **R5** | The physical model stays inside realistic parameter ranges. | `test_model.py` (7 tests) | See `PARAMETERS.md`. | CI | verified by test |
| **R6** | The agreement between a learned policy and the PD reference is measurable (MAE, correlation, sign agreement, by roll regime). | `src/explain_snn_vs_pd.py` | **Measured:** Nominal SNN imitates well (Steer MAE 0.03). Under 80 N·m gusts, correlation drops to 0.00 and MAE spikes to 0.46 in critical roll regimes (≥0.3 rad), explaining the generalization ceiling. | Recorded | verified |
| **R7** | Every evaluation reports the **fall rate and the shield intervention rate** together, with a 95 % confidence interval, on fixed held-out seeds. | `test_r7_evaluation_reports_fall_rate_and_intervention_rate` | `src/evaluation.py`; used by `phase2_comparison.py`, `test_shield.py`, `train_*`. | CI | verified by test |
| **R8a** | SAC keeps the bike upright at 3.5 m/s **without** the shield. | `src/phase2_comparison.py`, `src/falsify.py --policies sac` | 0/40 falls (nominal), 0/100 falls (adversarial falsification). | Recorded | **met** |
| **R8b** | SNN keeps the bike upright at 3.5 m/s **without** the shield. | `src/phase2_comparison.py`, `src/falsify.py --policies snn` | 0/40 falls (nominal), 139/200 (69.5%) falls (adversarial falsification). Adversarial training reduces but does not eliminate failures. | Recorded | **not met** |

## What R1 proves — and what it does not
With the shield active from a predicted roll of 0.05 rad and a 0.3 s hold, the closed loop is mostly the PD recovery controller.
R1 says that *PD recovery + stand-in policies* did not fall inside the SE. It says nothing about SAC or the SNN. Any result for a learned policy must be
read together with the intervention rate: a low fall rate with a high intervention rate means the shield, not the policy, is stabilising the bike.

## Learned-policy evidence (recorded, needs checkpoints; seeds 5000+ held out)
Default random gusts (±50 N·m, 5 % per step), 3.5 m/s, 40 episodes:

| Controller | Falls without shield | Falls with shield | Shield intervention rate |
|---|---|---|---|
| SAC (500 k steps, shaped reward) | **0/40** | 0/40 | **0 %** |
| SNN (behaviour cloning from the PD, best DAgger round by validation) | 0/40 | 0/40 | 0 % |
| PD (Kp 15, Kd 20) | not recorded here (0/100 under falsification, below) | 0/40 | 0 % |

Adversarial falsification inside the SE (`falsify.py`, 200 simulations per row, seed 1, gusts up to 80 N·m):

| Policy | Shield | Falls | Min Margin | Intervention Rate | Checkpoint |
|---|---|---|---|---|---|
| PD | OFF | 0/200 | +0.439 rad | 0 % | N/A (stand-in) |
| PD | ON | 0/200 | +0.439 rad | 25 % | N/A (stand-in) |
| SAC | OFF | 0/200 | +0.668 rad | 0 % | `sac_actor.pt` (LFS) |
| SAC | ON | 0/200 | +0.539 rad | 27 % | `sac_actor.pt` (LFS) |
| SNN | OFF | 139/200 (69.5 %) | -0.866 rad | 0 % | `snn_actor.pt` (LFS, SHA-256: `9a974559a884146a`) |
| SNN | ON | 0/200 | +0.468 rad | 50 % | `snn_actor.pt` (LFS, SHA-256: `9a974559a884146a`) |

Conclusions that the data supports: the SNN reproduces the PD under benign gusts but is **not robust to adversarial gusts** (139/200 falls, 69.5 %), while its teacher is. This fragility reflects the current training regime limitation (single seed, no adversarial gusts during training, 8-episode validation), not a fundamental limit of behavior cloning. The SAC converged within 500 k steps and is robust to adversarial gusts. With the shield, the SNN does not fall, but the PD recovery controller carries most of the work (50 % intervention rate). Training details: the first SNN training adapted its weights online during each episode and looked good while the frozen network fell 20/20, so it was replaced by offline training; DAgger rounds made the student worse (validation falls 0/8, 2/8, 8/8, 8/8), so round 0 was kept.


## Known falsifications (outside the SE — not supported)
- Speed < 3.5 m/s: counterexamples found (v ≥ 3.0: dozens per 300 simulations; v ≥ 2.5: more).
- μ down to 0.5 with gusts up to 120 N·m at v ≥ 3.5 m/s: 1–5 per 300 simulations for zero/random policies.
- Cause identified: actuator saturation (steering torque ±15 N·m) at low speed, plus hand-off chattering when the policy does not stabilise (mitigated by the hysteresis).
Archive and replay: `python src/falsify.py` writes `audit/counterexamples/*.json`; `python src/falsify.py --replay <file>` replays one.
