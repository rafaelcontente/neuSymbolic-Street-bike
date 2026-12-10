# Hazard log

Scope: hazards of *this research prototype* (simulation). Severity refers to what the failure would mean if the method were deployed;
it is **not** a deployment claim. Status: `mitigated` = a control exists and is tested; `open` = known, not controlled.

| ID | Hazard | Cause | Effect | Mitigation / control | Verification | Status |
|---|---|---|---|---|---|---|
| H1 | Fall (\|roll\| ≥ 0.8 rad) | policy proposes unsafe steering | loss of balance | STL shield with early PD override | R1 tests + falsification | mitigated inside the Supported Envelope |
| H2 | Shield chattering ends in a fall | hand-off between a non-stabilising policy and the shield | oscillation grows, fall after a gust | hysteresis `hold = 0.3 s` (found by falsification) | R1 (0/2700 in SE; 5/200 and 2/200 without hold) | mitigated |
| H3 | Actuator saturation at low speed | steering torque limit ±15 N·m, low speed | recovery impossible | declared minimum speed 3.5 m/s | falsification: counterexamples at v < 3.5 | open outside SE |
| H4 | Strong gust beyond the envelope | gust > 80 N·m with low μ | fall | none | falsification: 1–5/300 at μ ≥ 0.5, ≤ 120 N·m | open |
| H5 | Over-reliance on the shield | shield intervenes in 44–90 % of steps at low speed | policy quality hidden by the shield | report intervention rate with every result | `eval_shield.py` output | mitigated (reporting) |
| H6 | Wrong physics invalidates results | model errors (e.g. fork through ground, roll about wrong axis) | meaningless training/evaluation | geometry and physics tests, `PARAMETERS.md` | R5 tests | mitigated |
| H7 | Obsolete results reused | policies trained on the old environment | wrong conclusions | retrain; audit record with commit and file hashes | R4 | open until retraining |
| H8 | Optimistic evaluation | stand-in policies, simulation only, envelope chosen by the authors | overstated safety | model card limits; falsification outside SE documented | docs | open |
| H9 | Controller knows true parameters | no model mismatch in evaluation | optimistic robustness | planned: mass/CG/friction estimation error | roadmap | open |
| H10 | Non-reproducible runs | missing seeds/versions | unauditable results | `AuditLog` | R4 | mitigated |
