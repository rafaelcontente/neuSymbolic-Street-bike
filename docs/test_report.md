# Test Report — NeuroSymbolic Street Bike

**Generated:** 2026-12-11 22:45:53 UTC
**Commit:** `c989748c8759`
**Branch:** main
**Dirty:** True

## Executive Summary

**Requirement Coverage:** 8/8 requirements verified

- **R0:** ✅ PASS (1 tests)
- **R1:** ✅ PASS (6 tests)
- **R2:** ✅ PASS (4 tests)
- **R3:** ✅ PASS (1 tests)
- **R4:** ✅ PASS (3 tests)
- **R5:** ✅ PASS (7 tests)
- **R6:** ✅ PASS (1 tests)
- **R7:** ✅ PASS (1 tests)

## Detailed Results by Requirement

### R0: PASS

| Test | Outcome |
|---|---|
| `test_steering_influences_roll` | ✅ passed |

### R1: PASS

| Test | Outcome |
|---|---|
| `test_shield_unit` | ✅ passed |
| `test_shield_reduces_falls_at_3p5` | ✅ passed |
| `test_r1_no_counterexample_in_supported_envelope[zero]` | ✅ passed |
| `test_r1_no_counterexample_in_supported_envelope[pd_weak]` | ✅ passed |
| `test_r1_no_counterexample_in_supported_envelope[random]` | ✅ passed |
| `test_r1_falsifier_is_able_to_find_falls_without_shield` | ✅ passed |

### R2: PASS

| Test | Outcome |
|---|---|
| `test_r2_recovery_after_gust[1-3.5-4.0]` | ✅ passed |
| `test_r2_recovery_after_gust[1-4.5-1.0]` | ✅ passed |
| `test_r2_recovery_after_gust[-1-3.5-4.0]` | ✅ passed |
| `test_r2_recovery_after_gust[-1-4.5-1.0]` | ✅ passed |

### R3: PASS

| Test | Outcome |
|---|---|
| `test_r3_every_intervention_is_recorded_and_explained` | ✅ passed |

### R4: PASS

| Test | Outcome |
|---|---|
| `test_reproducible_with_seed` | ✅ passed |
| `test_r4_audit_record_has_provenance` | ✅ passed |
| `test_env_honours_reset_options_and_external_torque` | ✅ passed |

### R5: PASS

| Test | Outcome |
|---|---|
| `test_mass_wheelbase_cg` | ✅ passed |
| `test_steering_geometry_realistic` | ✅ passed |
| `test_wheels_not_heavy` | ✅ passed |
| `test_no_penetration_and_spurious_contacts` | ✅ passed |
| `test_roll_axis` | ✅ passed |
| `test_randomization_scales_inertia_and_friction` | ✅ passed |
| `test_unstable_at_low_speed_and_pd_damping_matters` | ✅ passed |

### R6: PASS

| Test | Outcome |
|---|---|
| `test_r6_agreement_metrics_distinguish_good_and_bad_imitators` | ✅ passed |

### R7: PASS

| Test | Outcome |
|---|---|
| `test_r7_evaluation_reports_fall_rate_and_intervention_rate` | ✅ passed |

## Falsification Results

### Run: falsify

- **Budget:** 300 simulations
- **Seed:** 1
- **Envelope:** `{"mass_scale": [0.75, 1.15], "mu": [0.7, 1.1], "speed": [3.5, 4.5], "init_roll": [-0.05, 0.05], "gust_peak_nm": 80.0, "gust_duration_s": [0.05, 0.5], "gust_start_s": [0.0, 4.5], "n_gusts": 3}`

| Policy | Shield | Evals | Falls Found | Min Margin (rad) |
|---|---|---|---|---|
| zero | ON | 300 | 0 | +0.652 |
| pd_fraco | ON | 300 | 0 | +0.527 |
| aleatória | ON | 300 | 0 | +0.501 |

### Run: falsify

- **Budget:** N/A simulations
- **Seed:** N/A
- **Envelope:** `{}`

| Policy | Shield | Evals | Falls Found | Min Margin (rad) |
|---|---|---|---|---|
| N/A | OFF | 0 | 0 | +0.000 |

### Run: falsify

- **Budget:** N/A simulations
- **Seed:** N/A
- **Envelope:** `{}`

| Policy | Shield | Evals | Falls Found | Min Margin (rad) |
|---|---|---|---|---|
| N/A | OFF | 0 | 0 | +0.000 |

### Run: falsify

- **Budget:** N/A simulations
- **Seed:** N/A
- **Envelope:** `{}`

| Policy | Shield | Evals | Falls Found | Min Margin (rad) |
|---|---|---|---|---|
| N/A | OFF | 0 | 0 | +0.000 |

### Run: falsify

- **Budget:** N/A simulations
- **Seed:** N/A
- **Envelope:** `{}`

| Policy | Shield | Evals | Falls Found | Min Margin (rad) |
|---|---|---|---|---|
| N/A | OFF | 0 | 0 | +0.000 |

### Run: falsify

- **Budget:** N/A simulations
- **Seed:** N/A
- **Envelope:** `{}`

| Policy | Shield | Evals | Falls Found | Min Margin (rad) |
|---|---|---|---|---|
| N/A | OFF | 0 | 0 | +0.000 |

### Run: falsify

- **Budget:** N/A simulations
- **Seed:** N/A
- **Envelope:** `{}`

| Policy | Shield | Evals | Falls Found | Min Margin (rad) |
|---|---|---|---|---|
| N/A | OFF | 0 | 0 | +0.000 |

### Run: falsify

- **Budget:** N/A simulations
- **Seed:** N/A
- **Envelope:** `{}`

| Policy | Shield | Evals | Falls Found | Min Margin (rad) |
|---|---|---|---|---|
| N/A | OFF | 0 | 0 | +0.000 |

### Run: falsify

- **Budget:** N/A simulations
- **Seed:** N/A
- **Envelope:** `{}`

| Policy | Shield | Evals | Falls Found | Min Margin (rad) |
|---|---|---|---|---|
| N/A | OFF | 0 | 0 | +0.000 |

## Shield Evaluation Results

### Run: eval_shield

- **Episodes:** 40
- **Speeds:** [2.5, 3.5]

| Speed | Policy | Shield | Falls | CI 95% | Intervention Rate |
|---|---|---|---|---|---|
| 2.5 m/s | zero | no shield | 40/40 | 91%-100% | 0% |
| 2.5 m/s | zero | legacy shield | 40/40 | 91%-100% | 3% |
| 2.5 m/s | zero | new shield | 11/40 | 16%-43% | 72% |
| 2.5 m/s | pd_fraco | no shield | 40/40 | 91%-100% | 0% |
| 2.5 m/s | pd_fraco | legacy shield | 40/40 | 91%-100% | 3% |
| 2.5 m/s | pd_fraco | new shield | 10/40 | 14%-40% | 66% |
| 2.5 m/s | aleatória | no shield | 40/40 | 91%-100% | 0% |
| 2.5 m/s | aleatória | legacy shield | 40/40 | 91%-100% | 7% |
| 2.5 m/s | aleatória | new shield | 14/40 | 22%-50% | 89% |
| 3.5 m/s | zero | no shield | 40/40 | 91%-100% | 0% |
| 3.5 m/s | zero | legacy shield | 40/40 | 91%-100% | 4% |
| 3.5 m/s | zero | new shield | 0/40 | 0%-9% | 57% |
| 3.5 m/s | pd_fraco | no shield | 28/40 | 55%-82% | 0% |
| 3.5 m/s | pd_fraco | legacy shield | 28/40 | 55%-82% | 2% |
| 3.5 m/s | pd_fraco | new shield | 0/40 | 0%-9% | 45% |
| 3.5 m/s | aleatória | no shield | 40/40 | 91%-100% | 0% |
| 3.5 m/s | aleatória | legacy shield | 40/40 | 91%-100% | 6% |
| 3.5 m/s | aleatória | new shield | 0/40 | 0%-9% | 79% |

## Audit Metadata

### Code Version

- **Git Commit:** `c989748c87599be5b4673f35cbc29338fa277dbf`
- **Git Branch:** main
- **Git Dirty:** True
- **Timestamp:** 2026-12-11T22:45:53Z

### Environment

- **Python:** 3.15.2
- **Platform:** macOS-27.2.1-arm64-arm-64bit-Mach-O

### Dependencies

| Package | Version |
|---|---|
| numpy | 2.5.5 |
| mujoco | 4.1.0 |
| gymnasium | 1.4.0 |
| torch | 2.15.0 |
| snntorch | 1.0.0 |
| stable-baselines3 | 2.9.2 |

### File Integrity (SHA-256)

| File | Hash (first 16 chars) |
|---|---|
| `src/bike_env.py` | `10b2b2328ae60c87` |
| `src/stl_shield.py` | `ab7b7211c6ee82eb` |
| `mujoco_models/motorcycle.xml` | `d146e9896c2cef33` |

## Conclusions

✅ **All requirements verified.** The system meets its safety and performance specifications within the tested envelope.

---

*This report was automatically generated by `src/generate_test_report.py`.
For full reproducibility, use the commit hash above and re-run the test suite.*
