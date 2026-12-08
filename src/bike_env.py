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
        
        # Start upright
        self.data.qpos[0] = 0.0  # forward position
        self.data.qpos[1] = 0.0  # roll angle
        
        # CRITICAL FIX: Start at target velocity to break the "standing still" local optimum!
        self.data.qvel[0] = 5.0  # Initial forward velocity (m/s)
        
        # Domain Randomization
        self.model.body_mass[1] = np.random.uniform(150, 250)
        self.model.geom_friction[0, 0] = np.random.uniform(1.5, 2.5)
        
        return self._get_obs(), {}

    def _get_obs(self):
        roll_angle = self.data.qpos[1]
        roll_rate = self.data.qvel[1]
        steer_angle = self.data.qpos[3]
        steer_rate = self.data.qvel[3]
        vel_y = self.data.qvel[0]
        return np.array([roll_angle, roll_rate, steer_angle, steer_rate, vel_y], dtype=np.float32)

    def step(self, action):
        steer_act = action[0] * 10.0
        drive_act = action[1] * 200.0  # Increased max torque to 200 Nm to maintain speed
        
        self.data.ctrl[0] = steer_act
        self.data.ctrl[1] = drive_act
        
        # Lateral perturbation (wind/push)
        if np.random.rand() < 0.05:
            self.data.qfrc_applied[1] = np.random.uniform(-15, 15)
        else:
            self.data.qfrc_applied[1] = 0.0

        mujoco.mj_step(self.model, self.data)
        self.current_step += 1
        
        obs = self._get_obs()
        roll_angle = obs[0]
        vel_y = obs[4]
        
        # Massive reward for maintaining velocity, heavy penalty for leaning
        reward = 10.0 * vel_y - 5.0 * (roll_angle ** 2) - 0.001 * (steer_act ** 2 + drive_act ** 2)
        
        terminated = abs(roll_angle) > 0.8 
        truncated = self.current_step >= self.max_steps
        
        return obs, reward, terminated, truncated, {}

    def render(self, mode="human"):
        pass
