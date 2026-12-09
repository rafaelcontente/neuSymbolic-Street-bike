#!/usr/bin/env python3
"""
Teste R0: A direção influencia o roll (contra-direção)

Estratégia: inicializar as rodas a girar (v/raio) para evitar derrapagem,
e medir a aceleração angular de roll (qvel[3]) após 1 step.

Critério: roll_rate(steer+) e roll_rate(steer-) devem ter sinais opostos.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import mujoco
import numpy as np

def run_sim(steer_value, n_steps=1):
    xml_path = os.path.join(os.path.dirname(__file__), '..', 'mujoco_models', 'motorcycle.xml')
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)

    # Estado inicial: upright, moving forward at 5 m/s
    d.qpos[0:7] = [0, 0, 0.9, 1, 0, 0, 0]
    d.qvel[0:6] = [0, 5, 0, 0, 0, 0]
    
    # CRITICAL: Initialize wheel spin velocities (v/radius = 5/0.3 ≈ 16.67 rad/s)
    # Joint order: root(0-5), rear_spin(6), steer(7), front_spin(8)
    d.qvel[6] = 5.0 / 0.3  # rear wheel
    d.qvel[8] = 5.0 / 0.3  # front wheel

    # Encontrar steer joint
    steer_qpos_idx = None
    for i in range(m.njnt):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i)
        if name == 'steer':
            steer_qpos_idx = m.jnt_qposadr[i]
            break
    assert steer_qpos_idx is not None
    d.qpos[steer_qpos_idx] = steer_value

    # Simular n_steps
    for _ in range(n_steps):
        mujoco.mj_step(m, d)

    # qvel[3] = wx = roll rate (rad/s)
    return d.qvel[3]

def test_steering_influences_roll():
    print("Teste R0: contra-direção com rodas a girar\n")

    # Medir roll_rate após 1, 2, 5 steps
    for n in [1, 2, 5, 10]:
        rr_zero = run_sim(0.0, n)
        rr_pos = run_sim(+0.3, n)
        rr_neg = run_sim(-0.3, n)

        print(f"  Após {n} step(s) ({n*5}ms):")
        print(f"    Steer  0.0 → roll_rate = {np.degrees(rr_zero):+.4f} °/s")
        print(f"    Steer +0.3 → roll_rate = {np.degrees(rr_pos):+.4f} °/s")
        print(f"    Steer -0.3 → roll_rate = {np.degrees(rr_neg):+.4f} °/s")

        if n == 1:
            rr_pos_1 = rr_pos
            rr_neg_1 = rr_neg

    print()

    # Verificação final
    if np.sign(rr_pos_1) != np.sign(rr_neg_1) and abs(rr_pos_1) > 1e-6:
        print("✅ TESTE R0 APROVADO: steer+ e steer- produzem roll_rates de sinais opostos")
        print(f"   (contra-direção emerge da geometria caster+trail)")
        return True
    else:
        print("❌ TESTE R0 FALHOU")
        if abs(rr_pos_1) < 1e-6 and abs(rr_neg_1) < 1e-6:
            print("   → roll_rate ≈ 0: trail=0 ou caster não inclina o eixo")
        elif np.sign(rr_pos_1) == np.sign(rr_neg_1):
            print("   → mesmo sinal: possivelmente devido a instabilidade numérica ou assimetria oculta")
        return False

if __name__ == '__main__':
    ok = test_steering_influences_roll()
    sys.exit(0 if ok else 1)
