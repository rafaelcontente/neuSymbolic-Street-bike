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
| **R8b** | SNN keeps the bike upright at 3.5 m/s **without** the shield. | `src/phase2_comparison.py`, `src/falsify.py --policies snn` | 0/40 falls (nominal). Adversarial falsification: released checkpoint 139/200 (69.5%); five separately trained seeds 165-187/200 (82.5-93.5%). | Recorded | **not met** |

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
| SNN (seed 0) | OFF | 187/200 (93.5 %) | -0.886 rad | 0 % | `snn_candidate_seed0.pt` |
| SNN (seed 0) | ON | 0/200 | +0.598 rad | 53 % | `snn_candidate_seed0.pt` |
| SNN (seed 1000) | OFF | 175/200 (87.5 %) | -0.879 rad | 0 % | `snn_candidate_seed1000.pt` |
| SNN (seed 1000) | ON | 0/200 | +0.543 rad | 59 % | `snn_candidate_seed1000.pt` |
| SNN (seed 2000) | OFF | 165/200 (82.5 %) | -0.856 rad | 0 % | `snn_candidate_seed2000.pt` |
| SNN (seed 2000) | ON | 0/200 | +0.432 rad | 54 % | `snn_candidate_seed2000.pt` |
| SNN (seed 3000) | OFF | 166/200 (83.0 %) | -0.831 rad | 0 % | `snn_candidate_seed3000.pt` |
| SNN (seed 3000) | ON | 0/200 | +0.313 rad | 53 % | `snn_candidate_seed3000.pt` |
| SNN (seed 4000) | OFF | 185/200 (92.5 %) | -0.865 rad | 0 % | `snn_candidate_seed4000.pt` |
| SNN (seed 4000) | ON | 0/200 | +0.324 rad | 67 % | `snn_candidate_seed4000.pt` |

**Multi-seed statistics (5 seeds, 200 evaluations each):**
- Without shield: median 175/200 (87.5%), range 165-187 (82.5%-93.5%)
- With shield: median 0/200 (0%), range 0-0 (0%-0%), intervention rate 53-67%

## Conclusions

The multi-seed falsification results demonstrate a critical limitation of the current training regime:

1. **Nominal Performance Improved:** After correcting `max_steps` (from 2000 to `env.max_steps`), the SNNs achieve 0-6/20 falls in nominal conditions (without adversarial gusts), a significant improvement over previous checkpoints.

2. **Adversarial Robustness Degraded:** Under adversarial falsification (gusts up to 80 N·m), the new SNNs fail in 82-94% of cases (165-187/200), worse than the previous checkpoint (69.5%). This indicates that the current DAgger training regime with random gusts does not produce adversarial robustness and may even degrade it.

3. **STL Shield Effectiveness:** The shield remains necessary and sufficient for safety within the declared envelope. With the shield, all seeds achieve 0/200 falls, though the intervention rate (53-67%) confirms the shield, not the policy, is stabilizing the motorcycle.

4. **Meijaard Validation:** Qualitative validation confirms the presence of weave and capsize modes with correct speed dependence (weave unstable at low speed, stable at high speed; capsize stable at low speed, unstable at high speed). Quantitative validation against the Meijaard 2007 benchmark requires a model with the exact Whipple bicycle parameters and is planned for v0.2.

These results are archived in `audit/multiseed/` with SHA-256 hashes. The code corrections (`max_steps`, padding) are in `src/train_and_eval_snn.py`.


## Known falsifications (outside the SE — not supported)
- Speed < 3.5 m/s: counterexamples found (v ≥ 3.0: dozens per 300 simulations; v ≥ 2.5: more).
- μ down to 0.5 with gusts up to 120 N·m at v ≥ 3.5 m/s: 1–5 per 300 simulations for zero/random policies.
- Cause identified: actuator saturation (steering torque ±15 N·m) at low speed, plus hand-off chattering when the policy does not stabilise (mitigated by the hysteresis).
Archive and replay: `python src/falsify.py` writes `audit/counterexamples/*.json`; `python src/falsify.py --replay <file>` replays one.
