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
        
        # free joint qpos: [x, y, z, qx, qy, qz, qw]
        self.data.qpos[0:7] = [0.0, 0.0, 0.6, 0.0, 0.0, 0.0, 1.0]
        
        # Começar a 5.0 m/s no eixo Y
        self.data.qvel[0:6] = [0.0, 5.0, 0.0, 0.0, 0.0, 0.0]
        
        # Domain Randomization
        self.model.body_mass[1] = np.random.uniform(150, 250)
        self.model.geom_friction[0, 0] = np.random.uniform(1.5, 2.5)
        
        return self._get_obs(), {}

    def _get_obs(self):
        # Extrair roll do quatérnio
        qx, qy, qz, qw = self.data.qpos[3], self.data.qpos[4], self.data.qpos[5], self.data.qpos[6]
        roll_angle = np.arctan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
        
        roll_rate = self.data.qvel[3]   # wx
        steer_angle = self.data.qpos[7] # joint steer (8º elemento)
        steer_rate = self.data.qvel[6]  # steer rate
        vel_y = self.data.qvel[1]       # vy
        
        return np.array([roll_angle, roll_rate, steer_angle, steer_rate, vel_y], dtype=np.float32)

    def step(self, action):
        steer_act = action[0] * 15.0  # torque de direção (Nm)
        drive_act = action[1] * 500.0 # força no eixo Y
        
        self.data.ctrl[0] = steer_act
        self.data.ctrl[1] = drive_act
        
        # Perturbação lateral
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
        
        # Recompensa LQR
        reward = -1.0 * (vel_error ** 2) - 5.0 * (roll_angle ** 2) - 0.001 * (steer_act ** 2 + drive_act ** 2)
        
        terminated = abs(roll_angle) > 0.8 or self.data.qpos[2] < 0.2
        truncated = self.current_step >= self.max_steps
        
        return obs, reward, terminated, truncated, {}

    def render(self, mode="human"):
        pass
