# Hazard log

Scope: hazards of *this research prototype* (simulation). Severity refers to what the failure would mean if the method were deployed;
it is **not** a deployment claim. Status: `mitigated` = a control exists and is tested; `open` = known, not controlled.

| ID | Hazard | Cause | Effect | Mitigation / control | Verification | Status |
|---|---|---|---|---|---|---|
| H1 | Fall (\|roll\| ≥ 0.8 rad) | policy proposes unsafe steering | loss of balance | STL shield with early PD override | R1 + falsification | mitigated inside the SE |
| H2 | Shield chattering ends in a fall | hand-off between a non-stabilising policy and the shield | oscillation grows, fall after a gust | hysteresis `hold = 0.3 s` | R1 (0/2700 in SE; 5/200 and 2/200 without hold) | mitigated |
| H3 | Actuator saturation at low speed | steering torque ±15 N·m | recovery impossible | declared minimum speed 3.5 m/s | falsification: counterexamples at v < 3.5 | open outside SE |
| H4 | Strong gust beyond the envelope | gust > 80 N·m with low μ | fall | none | falsification: 1–5/300 at μ ≥ 0.5, ≤ 120 N·m | open |
| H5 | Shield hides policy quality | shield overrides 10–67 % of steps | a policy that cannot balance looks safe | R7: always report the intervention rate | `test_r7...`, `evaluation.py` | mitigated (reporting) |
| H6 | Wrong physics invalidates results | model errors (fork through ground, roll about the wrong axis) | meaningless training/evaluation | geometry and physics tests, `PARAMETERS.md` | R5 | mitigated |
| H7 | Obsolete results reused | results from the old environment | wrong conclusions | environment fixed; SNN retrained; SAC retrained to 500k steps; audit records carry commit and file hashes | R4 | **closed** |
| H8 | Optimistic evaluation | stand-in policies, simulation only, envelope chosen by the authors | overstated safety | model card limits; falsification outside the SE documented | docs | open |
| H9 | Controller knows true parameters | no model mismatch in evaluation | optimistic robustness | planned: mass/CG/friction estimation error | roadmap | open |
| H10 | Non-reproducible runs | missing seeds/versions | unauditable results | `AuditLog`, pinned `requirements.txt` | R4 | mitigated |
| H11 | Learned policy fragile to adversarial gusts | SNN is a clone of the PD but not as robust (80 N·m bilateral gusts; released checkpoint: 139/200; five seeds: 165-187/200) | falls whenever the shield is absent under adversarial conditions | shield reduces to 0/200 falls (intervention 50% released, 53-67% seeds) | falsification (recorded) | **open** |
| H12 | SAC convergence was slow | initial 190k steps insufficient | delayed results | extended to 500k steps with shaped reward | `phase2_comparison.py`: 0/40 falls | **closed** |
| H13 | Tests silently ignore options | an environment hook missing (found: `options=` and `external_roll_torque` were absent from the repository) made R1/R2 vacuous | false confidence in the traceability | environment now raises on unknown options; guard test | `test_env_honours_reset_options_and_external_torque` | mitigated |
| H14 | Single-seed training | one training seed | results may not repeat | repeat across seeds (planned) | — | open |
