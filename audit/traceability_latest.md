# Traceability (commit b9ae0009, dirty=True, 2026-12-11T10:49:46Z)

| Requirement | Status | Tests |
|---|---|---|
| R0 | PASS | `test_steering_influences_roll` (passed) |
| R1 | PASS | `test_shield_unit` (passed), `test_shield_reduces_falls_at_3p5` (passed), `test_r1_no_counterexample_in_supported_envelope[zero]` (passed), `test_r1_no_counterexample_in_supported_envelope[pd_fraco]` (passed), `test_r1_no_counterexample_in_supported_envelope[aleat\xf3ria]` (passed), `test_r1_falsifier_is_able_to_find_falls_without_shield` (passed) |
| R2 | PASS | `test_r2_recovery_after_gust[1-3.5-4.0]` (passed), `test_r2_recovery_after_gust[1-4.5-1.0]` (passed), `test_r2_recovery_after_gust[-1-3.5-4.0]` (passed), `test_r2_recovery_after_gust[-1-4.5-1.0]` (passed) |
| R3 | PASS | `test_r3_every_intervention_is_recorded_and_explained` (passed) |
| R4 | PASS | `test_reproducible_with_seed` (passed), `test_r4_audit_record_has_provenance` (passed), `test_env_honours_reset_options_and_external_torque` (passed) |
| R5 | PASS | `test_mass_wheelbase_cg` (passed), `test_steering_geometry_realistic` (passed), `test_wheels_not_heavy` (passed), `test_no_penetration_and_spurious_contacts` (passed), `test_roll_axis` (passed), `test_randomization_scales_inertia_and_friction` (passed), `test_unstable_at_low_speed_and_pd_damping_matters` (passed) |
| R6 | PASS | `test_r6_agreement_metrics_distinguish_good_and_bad_imitators` (passed) |
