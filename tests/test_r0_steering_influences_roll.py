"""R0 — Steering influences roll (counter-steering emerges from rake + trail).

Physical expectation: a steering torque to one side makes the bike roll one way; the opposite torque
makes it roll the other way. Roll is the rotation about the FORWARD axis (+Y), i.e. qvel[4] (body frame).
"""
import os
import mujoco
import numpy as np
import pytest

XML = os.path.join(os.path.dirname(__file__), "..", "mujoco_models", "motorcycle.xml")
V = 5.0
R = 0.30


def roll_response(torque, n_steps=40):
    m = mujoco.MjModel.from_xml_path(XML)
    d = mujoco.MjData(m)
    d.qpos[0:7] = [0, 0, 0.65, 1, 0, 0, 0]
    d.qvel[0:6] = [0, V, 0, 0, 0, 0]
    for j in ("rear_spin", "front_spin"):
        d.qvel[m.joint(j).dofadr[0]] = V / R
    for _ in range(n_steps):
        d.ctrl[0] = torque
        mujoco.mj_step(m, d)
    rot = d.xmat[m.body("chassis").id].reshape(3, 3)
    return -np.arcsin(np.clip(rot[2, 0], -1, 1)), d.qvel[4]


def test_steering_influences_roll():
    roll_pos, rate_pos = roll_response(+15.0)
    roll_neg, rate_neg = roll_response(-15.0)
    roll_zero, _ = roll_response(0.0)
    assert abs(roll_pos - roll_neg) > np.radians(0.5), "steering torque must change the roll angle"
    assert np.sign(roll_pos - roll_zero) != np.sign(roll_neg - roll_zero), "opposite torques must roll opposite ways"
    assert np.sign(rate_pos) != np.sign(rate_neg)
