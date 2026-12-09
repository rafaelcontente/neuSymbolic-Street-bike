"""Geometria de direção calculada a partir do modelo MuJoCo (rake, offset, trail)."""
import numpy as np
import mujoco


def steering_geometry(model, steer_joint="steer", wheel_body="front_wheel"):
    """Rake (graus), offset perpendicular do eixo (m) e trail (m), com a mota na vertical."""
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    j = model.joint(steer_joint).id
    axis = d.xaxis[j].copy()
    axis /= np.linalg.norm(axis)
    if axis[2] < 0:
        axis = -axis                                    # aponta para cima
    p0 = d.xanchor[j].copy()                            # ponto do eixo de direção
    wc = d.xpos[model.body(wheel_body).id].copy()       # centro da roda da frente
    rake = np.degrees(np.arccos(abs(axis[2])))          # inclinação do eixo face à vertical
    perp = (wc - p0) - np.dot(wc - p0, axis) * axis     # componente perpendicular ao eixo
    offset = np.linalg.norm(perp)
    t = -p0[2] / axis[2]
    ground_axis = p0 + t * axis                         # onde o eixo corta o chão
    trail = ground_axis[1] - wc[1]                      # >0: eixo corta o chão à frente do contacto (autocentrante)
    return {"rake_deg": rake, "offset_m": offset, "trail_m": trail}