# Model parameters and justification

Values are **typical of road motorcycles** (orders of magnitude from textbooks such as Cossalter, *Motorcycle Dynamics*,
and the benchmark of Meijaard et al., 2007). They do **not** describe one specific motorcycle. If you have a datasheet for the
target bike, replace them and re-run `python -m pytest tests -q`.

| Parameter | Original model | Current model | Typical reference | Checked by |
|---|---|---|---|---|
| Total mass (bike + rider) | 358 kg without rider (chassis 240 + two 56.5 kg wheels) | **290 kg** (bike 210 + rider 80) | 200–240 kg bike, 70–90 kg rider | `test_mass_wheelbase_cg` |
| Mass of each wheel | **56.5 kg** (cylinder, density 1000) | **12 kg rear / 10 kg front** | 9–15 kg wheel + tyre + disc | `test_wheels_not_heavy` |
| Wheel inertia about axle | ~1.1 kg·m² | 0.43 kg·m² | 0.3–0.8 kg·m² | `test_wheels_not_heavy` |
| Wheelbase | 1.71 m | **1.45 m** | 1.40–1.50 m | `test_mass_wheelbase_cg` |
| Wheel radius | 0.30 m | 0.30 m | ~0.30 m (17" rim) | — |
| Centre-of-mass height | 0.70 m | **0.62 m** | 0.55–0.70 m | `test_mass_wheelbase_cg` |
| Rake | 25° | 25° | 24–27° | `test_steering_geometry_realistic` |
| Fork offset (perpendicular) | **0.466 m** | **0.04 m** | 0.03–0.05 m | `test_steering_geometry_realistic` |
| Trail | **−0.374 m** (contact ahead of the point where the steering axis meets the ground) | **+0.095 m** | 0.08–0.11 m | `test_steering_geometry_realistic` |
| Tyre–road friction μ | floor 1.5–2.5 sampled, wheel fixed at 2.0 ⇒ effective **2.0–2.5** (MuJoCo takes the maximum) | **0.7–1.1**, applied to floor **and** wheels | 0.7–1.1 dry asphalt | `test_randomization_scales_inertia_and_friction` |
| Mass randomisation | `body_mass` 150–250 kg, inertia unchanged | mass **and** inertia scaled together (×0.75–1.15) | — | same test |
| Operating speed | 5 m/s (borderline self-stable) | configurable `target_vel`; train/evaluate at 2.5–4 m/s | self-stable roughly 4–6 m/s | `test_unstable_at_low_speed_and_pd_damping_matters` |

## Steering geometry
`src/geometry.py` computes rake, offset and trail from the compiled MuJoCo model. Applied to the original XML it gives
offset = 0.466 m and trail = −0.374 m. The sign is negative (the wheel contact lies ahead of the point where the steering axis
meets the ground), which removes the self-centring effect of positive trail on a real motorcycle.
The original fork capsule also penetrated the ground by about 5 cm, and roll was measured about X (pitch) instead of the forward axis Y.

## Limits
Rigid-body model: no suspension, no realistic tyre profile (ellipsoid), no engine or driveline gyroscopics, traction applied at the
centre of mass. The self-stability speed depends on all of these parameters and must be re-evaluated with data from the target bike.
