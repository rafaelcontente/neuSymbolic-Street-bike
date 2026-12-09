import os, sys
import numpy as np
import mujoco
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)  # o env usa o caminho relativo do XML

from bike_env import StreetBikeEnv
from geometry import steering_geometry
from stl_shield import STLSafetyShield


@pytest.fixture(scope="module")
def env():
    e = StreetBikeEnv()
    e.reset(seed=0)
    return e


def nominal(env):
    m, d = env.model, env.data
    m.body_mass[env.CH] = env.m0
    m.body_inertia[env.CH] = env.I0
    mujoco.mj_setConst(m, d)
    mujoco.mj_forward(m, d)
    return m, d


def fall(v, kp, kd, n=12, sign=-1):
    e = StreetBikeEnv(target_vel=v)
    f = 0
    for s in range(n):
        o, _ = e.reset(seed=s)
        done = False
        while not done:
            st = np.clip(sign * (kp * o[0] + kd * o[1]) / 10, -1, 1) if kp else 0.0
            o, _, te, tr, _ = e.step(np.array([st, np.clip(50 * (v - o[4]) / 200, -1, 1)], np.float32))
            done = te or tr
        f += te
    return f


def test_mass_wheelbase_cg(env):
    m, d = nominal(env)
    assert abs(m.body_mass.sum() - 290) < 5
    assert abs(d.xpos[m.body("front_wheel").id][1] - d.xpos[m.body("rear_wheel").id][1] - 1.45) < 0.03
    com = (m.body_mass[:, None] * d.xipos).sum(0) / m.body_mass.sum()
    assert 0.55 <= com[2] <= 0.70


def test_steering_geometry_realistic(env):
    g = steering_geometry(env.model)
    assert 22 <= g["rake_deg"] <= 28
    assert 0.08 <= g["trail_m"] <= 0.11
    assert g["offset_m"] <= 0.06


def test_wheels_not_heavy(env):
    m, _ = nominal(env)
    for n in ("rear_wheel", "front_wheel"):
        b = m.body(n).id
        assert 8 <= m.body_mass[b] <= 16
        assert 0.3 <= m.body_inertia[b].max() <= 0.8


def test_no_penetration_and_spurious_contacts(env):
    m, d = nominal(env)
    assert min([c.dist for c in d.contact[:d.ncon]] + [0]) > -0.01
    assert all("wheel" in m.geom(c.geom1).name + m.geom(c.geom2).name for c in d.contact[:d.ncon])


def test_roll_axis(env):
    for ax, exp in (((0, 1, 0), 0.3), ((1, 0, 0), 0.0)):
        q = np.zeros(4)
        mujoco.mju_axisAngle2Quat(q, np.array(ax, float), 0.3)
        env.data.qpos[3:7] = q
        mujoco.mj_forward(env.model, env.data)
        assert abs(env._get_obs()[0] - exp) < 0.01


def test_randomization_scales_inertia_and_friction():
    e = StreetBikeEnv()
    for s in range(10):
        e.reset(seed=s)
        k = e.model.body_mass[e.CH] / e.m0
        assert np.allclose(e.model.body_inertia[e.CH], e.I0 * k)
        mus = [e.model.geom_friction[g, 0] for g in e.fric_geoms]
        assert max(mus) - min(mus) < 1e-9 and 0.7 <= mus[0] <= 1.1


def test_reproducible_with_seed():
    def run():
        e = StreetBikeEnv()
        o, _ = e.reset(seed=7)
        for _ in range(300):
            o, *_ = e.step(np.array([0.1, 0.2], np.float32))
        return o
    assert np.allclose(run(), run())


def test_unstable_at_low_speed_and_pd_damping_matters():
    assert fall(2.5, 0, 0) == 12                       # sem controlo cai
    assert fall(3.5, 15, 20) == 0                      # PD bem amortecido segura
    assert fall(3.5, 15, 5) > fall(3.5, 15, 20)        # PD do repo (pouco amortecido) é pior
    assert fall(5, 15, 5, sign=+1) == 12               # sinal invertido cai sempre


def test_shield_unit():
    sh = STLSafetyShield()
    a = np.array([0.9, 0.3], np.float32)
    out, iv = sh.filter_action(np.array([0., 0., 0., 0., 3.5], np.float32), a)
    assert not iv and out[0] == a[0]
    out, iv = sh.filter_action(np.array([0.3, 0.5, 0, 0, 3.5], np.float32), a)
    assert iv and out[0] < 0 and out[1] == a[1]        # corrige contra o roll e preserva a tração
    assert abs(out[0]) <= 1.0


def test_shield_reduces_falls_at_3p5():
    def run(shield):
        e = StreetBikeEnv(target_vel=3.5)
        rng = np.random.default_rng(0)
        f = 0
        for s in range(12):
            o, _ = e.reset(seed=s)
            done = False
            while not done:
                a = np.array([rng.uniform(-1, 1), np.clip(50 * (3.5 - o[4]) / 200, -1, 1)], np.float32)
                if shield:
                    a, _ = shield.filter_action(o, a)
                o, _, te, tr, _ = e.step(a)
                done = te or tr
            f += te
        return f
    assert run(STLSafetyShield()) < run(None)