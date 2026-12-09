import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

class StreetBikeEnv(gym.Env):
    def __init__(self, xml_path="mujoco_models/motorcycle.xml"):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32)
        self.max_steps = 1000
        self.current_step = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.current_step = 0
        
        # MuJoCo free joint qpos: [x, y, z, qw, qx, qy, qz]  (w PRIMEIRO)
        # qw=1 → identidade (mota upright, virada para +y)
        self.data.qpos[0:7] = [0.0, 0.0, 0.6, 1.0, 0.0, 0.0, 0.0]
        
        # free joint qvel: [vx, vy, vz, wx, wy, wz]
        self.data.qvel[0:6] = [0.0, 5.0, 0.0, 0.0, 0.0, 0.0]
        
        # Domain Randomization
        self.model.body_mass[1] = np.random.uniform(150, 250)
        self.model.geom_friction[0, 0] = np.random.uniform(1.5, 2.5)
        
        return self._get_obs(), {}

    def _get_obs(self):
        # MuJoCo: qpos[3:7] = (qw, qx, qy, qz) — escalar primeiro
        qw = self.data.qpos[3]
        qx = self.data.qpos[4]
        qy = self.data.qpos[5]
        qz = self.data.qpos[6]
        
        # Roll (rotação em torno do eixo X do mundo) a partir do quaternião (w,x,y,z)
        # Fórmula padrão de conversão quaternion → Euler (ZYX convention)
        sinr_cosp = 2.0 * (qw * qx + qy * qz)
        cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
        roll_angle = np.arctan2(sinr_cosp, cosr_cosp)
        
        # Roll rate: wx é a velocidade angular no corpo em torno do eixo X
        roll_rate = self.data.qvel[3]
        
        # Steering: joint steer é o 8º elemento de qpos (índice 7)
        steer_angle = self.data.qpos[7]
        steer_rate = self.data.qvel[6]
        
        # Velocidade linear no eixo Y (frente da mota)
        vel_y = self.data.qvel[1]
        
        return np.array([roll_angle, roll_rate, steer_angle, steer_rate, vel_y], dtype=np.float32)

    def step(self, action):
        steer_act = action[0] * 15.0
        drive_act = action[1] * 500.0
        
        self.data.ctrl[0] = steer_act
        self.data.ctrl[1] = drive_act
        
        # Perturbação lateral: torque em torno do eixo X (wx, índice 3)
        if np.random.rand() < 0.05:
            self.data.qfrc_applied[3] = np.random.uniform(-50, 50)
        else:
            self.data.qfrc_applied[3] = 0.0

        mujoco.mj_step(self.model, self.data)
        self.current_step += 1
        
        obs = self._get_obs()
        roll_angle = obs[0]
        vel_y = obs[4]
        
        target_vel = 5.0
        vel_error = target_vel - vel_y
        
        # Recompensa LQR escalonada
        reward = -1.0 * (vel_error ** 2) - 5.0 * (roll_angle ** 2) - 0.001 * (steer_act ** 2 + drive_act ** 2)
        
        # Terminação: roll > ~45° OU chassis penetra o chão (z < 0.2)
        terminated = abs(roll_angle) > 0.8 or self.data.qpos[2] < 0.2
        truncated = self.current_step >= self.max_steps
        
        return obs, reward, terminated, truncated, {}

    def render(self, mode="human"):
        pass
