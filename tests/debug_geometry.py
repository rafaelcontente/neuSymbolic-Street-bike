#!/usr/bin/env python3
"""Debug: verificar geometria real do modelo MuJoCo"""

import mujoco
import numpy as np

xml_path = 'mujoco_models/motorcycle.xml'
m = mujoco.MjModel.from_xml_path(xml_path)
d = mujoco.MjData(m)

# Estado inicial
d.qpos[0:7] = [0, 0, 0.9, 1, 0, 0, 0]
mujoco.mj_forward(m, d)

print("=== GEOMETRIA DO MODELO ===\n")

# Posições dos corpos no mundo
print("Posições dos corpos (x, y, z):")
for i in range(m.nbody):
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i)
    if name:
        pos = d.xpos[i]
        print(f"  {name}: {pos}")

print()

# Verificar trail
# O eixo de steer passa por front_fork com direção (0,0,1) no referencial do garfo
# Após euler="15 0 0", a direção no mundo é:
caster_rad = np.radians(15)
steer_axis_local = np.array([0, 0, 1])
# Rotação de 15° em torno de X
R_x = np.array([
    [1, 0, 0],
    [0, np.cos(caster_rad), -np.sin(caster_rad)],
    [0, np.sin(caster_rad), np.cos(caster_rad)]
])
steer_axis_world = R_x @ steer_axis_local
print(f"Eixo de steer no mundo: {steer_axis_world}")

# Posição do front_fork no mundo
fork_pos = d.xpos[3]  # body 3 = front_fork
print(f"Posição do front_fork: {fork_pos}")

# Ponto onde o eixo de steer interseta o chão (z=0)
# fork_pos + t * steer_axis_world, com z=0
t = -fork_pos[2] / steer_axis_world[2]
axis_ground = fork_pos + t * steer_axis_world
print(f"Eixo de steer no chão: {axis_ground}")

# Posição da roda da frente no mundo
wheel_pos = d.xpos[4]  # body 4 = front_wheel
print(f"Posição da roda da frente: {wheel_pos}")

# Trail = distância ao longo de Y entre o eixo no chão e a roda
trail = wheel_pos[1] - axis_ground[1]
print(f"\nTRAIL: {trail*100:.1f} cm")
print(f"  (positivo = roda atrás do eixo = estável)")
print(f"  (negativo = roda à frente do eixo = instável)")
print(f"  (zero = sem trail = sem contra-direção)")

# Verificar simetria
print("\n=== TESTE DE SIMETRIA ===\n")

# Steer +0.3
d.qpos[0:7] = [0, 0, 0.9, 1, 0, 0, 0]
d.qpos[8] = 0.3
mujoco.mj_forward(m, d)
wheel_pos_pos = d.xpos[4].copy()
print(f"Steer +0.3: roda em {wheel_pos_pos}")

# Steer -0.3
d.qpos[0:7] = [0, 0, 0.9, 1, 0, 0, 0]
d.qpos[8] = -0.3
mujoco.mj_forward(m, d)
wheel_pos_neg = d.xpos[4].copy()
print(f"Steer -0.3: roda em {wheel_pos_neg}")

# Diferença
diff = wheel_pos_pos - wheel_pos_neg
print(f"\nDiferença entre posições: {diff}")
print(f"  Δx: {diff[0]*100:.2f} cm")
print(f"  Δy: {diff[1]*100:.2f} cm")
print(f"  Δz: {diff[2]*100:.2f} cm")

if abs(diff[0]) < 0.001:
    print("\n❌ PROBLEMA: A roda não se move lateralmente com steer!")
    print("   Isso significa que o eixo de steer está vertical no mundo")
    print("   (não inclinado pelo caster angle)")
