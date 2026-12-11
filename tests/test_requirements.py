import json, os, sys
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
import falsify
from audit import AuditLog
from bike_env import StreetBikeEnv
from explain_snn_vs_pd import agreement_metrics, pd_steer
from stl_shield import STLSafetyShield


@pytest.fixture()
def supported_envelope():
    """Declared supported envelope for R1/R2 (see spec/requirements.md).
    
    The search() function defaults already enforce the supported envelope:
    - speed: 3.5-4.5 m/s (vmin/vmax parameters)
    - mu: 0.7-1.1 (mumin/mumax parameters)
    - gust_peak: 0-80 N·m (gust_max parameter)
    
    No monkeypatching needed; decode() reads these from function arguments, not ENVELOPE.
    """
    pass


@pytest.mark.req("R1")
@pytest.mark.parametrize("kind", ["zero", "pd_weak", "random"])
def test_r1_no_counterexample_in_supported_envelope(kind, supported_envelope, tmp_path):
    r = falsify.search(kind, True, budget=40, seed=11, archive_dir=str(tmp_path))
    assert r["falls_found"] == 0, f"counterexamples found in {tmp_path}"
    assert r["min_margin_rad"] > 0.1


@pytest.mark.req("R1")
def test_r1_falsifier_is_able_to_find_falls_without_shield(supported_envelope, tmp_path):
    r = falsify.search("zero", False, budget=20, seed=3, archive_dir=str(tmp_path))
    assert r["falls_found"] > 0          # sanity: the search is not blind


def gust_recovery(v, torque, mass, mu, kind="zero"):
    env = StreetBikeEnv(target_vel=v)
    t0, dur = 1.0, 0.3
    env.external_roll_torque = lambda t: torque if t0 <= t < t0 + dur else 0.0
    o, _ = env.reset(seed=0, options={"mass_scale": mass, "mu": mu})
    sh, k, done, peak, last_bad = STLSafetyShield(), 0, False, 0.0, 0.0
    while not done:
        s = 0.0 if kind == "zero" else np.clip(-(15 * o[0] + 5 * o[1]) / 10, -1, 1)
        a, _ = sh.filter_action(o, np.array([s, np.clip(50 * (v - o[4]) / 200, -1, 1)], np.float32), t=k * 0.005)
        o, _, te, tr, _ = env.step(a); k += 1; done = te or tr
        if k * 0.005 >= t0 + dur:
            peak = max(peak, abs(float(o[0])))
            if abs(o[0]) >= 0.05:
                last_bad = k * 0.005 - (t0 + dur)
    return te, peak, last_bad


@pytest.mark.req("R2")
@pytest.mark.parametrize("v,limit_s", [(3.5, 4.0), (4.5, 1.0)])
@pytest.mark.parametrize("sign", [+1, -1])
def test_r2_recovery_after_gust(v, limit_s, sign):
    fell, peak, settle = gust_recovery(v, sign * 80.0, mass=1.15, mu=0.7)
    assert not fell and peak < 0.15 and settle <= limit_s


@pytest.mark.req("R3")
def test_r3_every_intervention_is_recorded_and_explained():
    sh = STLSafetyShield()
    obs = np.array([0.12, 0.40, 0.0, 0.0, 3.5], np.float32)
    a, iv = sh.filter_action(obs, np.array([0.9, 0.2], np.float32), t=1.25)
    assert iv and len(sh.events) == 1
    ev = sh.events[0]
    for k in ("t", "step", "obs", "rho", "predicted_roll", "proposed", "applied", "weight", "message"):
        assert k in ev
    assert ev["t"] == 1.25 and ev["proposed"][0] == pytest.approx(0.9) and ev["applied"][0] < 0
    assert "rho=" in ev["message"] and "predicted roll" in ev["message"] and "PD" in ev["message"]


@pytest.mark.req("R4")
def test_r4_audit_record_has_provenance(tmp_path):
    log = AuditLog("unit", {"seeds": [1, 2]}, out_dir=str(tmp_path))
    log.add_result(metric=1.0)
    log.write_trace("t", [{"message": "x"}], total_interventions=1)
    with open(log.save()) as fh:
        rec = json.load(fh)
    md = rec["metadata"]
    assert {"git_commit", "git_dirty", "python", "packages", "file_sha256", "timestamp_utc", "argv"} <= set(md)
    assert md["packages"]["mujoco"] and md["file_sha256"]["src/stl_shield.py"]
    assert rec["config"]["seeds"] == [1, 2] and rec["traces"][0]["interventions_total"] == 1


@pytest.mark.req("R6")
def test_r6_agreement_metrics_distinguish_good_and_bad_imitators():
    rng = np.random.default_rng(0)
    states = np.column_stack([rng.normal(0, .2, 500), rng.normal(0, .5, 500), np.zeros(500), np.zeros(500), np.full(500, 3.5)])
    good = agreement_metrics(lambda s: pd_steer(s) + 0.01, states)
    bad = agreement_metrics(lambda s: 0.0, states)
    assert good["mae"] < 0.05 and good["sign_agreement"] > 0.99
    assert bad["mae"] > good["mae"] * 5 and len(good["by_regime"]) == 3


@pytest.mark.req("R4")
def test_env_honours_reset_options_and_external_torque():
    e = StreetBikeEnv()
    e.reset(seed=0, options={"mass_scale": 0.8, "mu": 0.6, "init_roll": 0.1})
    assert e.model.body_mass[e.CH] == pytest.approx(0.8 * e.m0)
    assert all(e.model.geom_friction[g, 0] == pytest.approx(0.6) for g in e.fric_geoms)
    assert e._get_obs()[0] == pytest.approx(0.1, abs=1e-3)
    
    # Test external_roll_torque: usar torque maior e mais steps
    e.reset(seed=0)
    e.external_roll_torque = lambda t: 200.0 if t < 0.5 else 0.0  # 200 N·m por 0.5s
    for _ in range(200):  # 1 segundo a 5ms/step
        o, *_ = e.step(np.zeros(2, np.float32))
    
    e2 = StreetBikeEnv()
    e2.reset(seed=0)
    e2.external_roll_torque = lambda t: 0.0
    for _ in range(200):
        o2, *_ = e2.step(np.zeros(2, np.float32))
    
    # Deve haver diferença significativa no roll
    assert abs(o[0] - o2[0]) > 0.05, f"Roll diff too small: {abs(o[0] - o2[0])}"
    
    with pytest.raises(ValueError):
        e.reset(options={"massa": 1.0})

@pytest.mark.req("R7")
def test_r7_evaluation_reports_fall_rate_and_intervention_rate():
    """Every shielded evaluation must expose BOTH numbers, so a high intervention rate cannot hide behind a low fall rate."""
    from controllers import PDController
    from evaluation import evaluate
    weak = PDController(3.5, kp=0.0, kd=0.0)                      # a controller that never steers: the shield has to act
    off = evaluate(weak, 3.5, [1, 2, 3], use_shield=False)
    on = evaluate(weak, 3.5, [1, 2, 3], use_shield=True)
    for r in (off, on):
        assert {"falls", "fall_ci95", "intervention_rate", "episodes", "seeds"} <= set(r)
    assert off["intervention_rate"] == 0.0
    assert on["intervention_rate"] > 0.05                         # the shield is doing real work here ...
    assert on["falls"] < off["falls"]                             # ... and the number that exposes it is reported
