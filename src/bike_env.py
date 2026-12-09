import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

class StreetBikeEnv(gym.Env):
    IDX_STEER_QPOS = 8
    IDX_STEER_QVEL = 7
    IDX_ROOT_QPOS = slice(0, 7)
    IDX_ROOT_QVEL = slice(0, 6)

    def __init__(self, xml_path="mujoco_models/motorcycle.xml"):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        assert self.model.njnt == 4, f"Expected 4 joints, got {self.model.njnt}"
        assert self.model.nq >= 10, f"Expected >=10 qpos, got {self.model.nq}"
        assert self.model.nv >= 9, f"Expected >=9 qvel, got {self.model.nv}"

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32)
        self.max_steps = 1000
        self.current_step = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.current_step = 0

        self.data.qpos[self.IDX_ROOT_QPOS] = [0.0, 0.0, 0.9, 1.0, 0.0, 0.0, 0.0]
        self.data.qvel[self.IDX_ROOT_QVEL] = [0.0, 5.0, 0.0, 0.0, 0.0, 0.0]

        self.model.body_mass[1] = self.np_random.uniform(150, 250)
        self.model.geom_friction[0, 0] = self.np_random.uniform(1.5, 2.5)

        return self._get_obs(), {}

    def _get_obs(self):
        qw = self.data.qpos[3]
        qx = self.data.qpos[4]
        qy = self.data.qpos[5]
        qz = self.data.qpos[6]

        sinr_cosp = 2.0 * (qw * qx + qy * qz)
        cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
        roll_angle = np.arctan2(sinr_cosp, cosr_cosp)

        roll_rate = self.data.qvel[3]
        steer_angle = self.data.qpos[self.IDX_STEER_QPOS]
        steer_rate = self.data.qvel[self.IDX_STEER_QVEL]
        vel_y = self.data.qvel[1]

        return np.array(
            [roll_angle, roll_rate, steer_angle, steer_rate, vel_y],
            dtype=np.float32,
        )

    def step(self, action):
        steer_act = action[0] * 15.0
        drive_act = action[1] * 500.0

        # Atuador de direção
        self.data.ctrl[0] = steer_act

        # Tração no referencial local da mota (eixo +Y do corpo)
        qw, qx, qy, qz = self.data.qpos[3], self.data.qpos[4], self.data.qpos[5], self.data.qpos[6]
        forward_x = 2.0 * (qx * qy - qw * qz)
        forward_y = 1.0 - 2.0 * (qx * qx + qz * qz)
        forward_z = 2.0 * (qy * qz + qw * qx)
        self.data.qfrc_applied[0:3] = np.array([forward_x, forward_y, forward_z]) * drive_act

        # Perturbação lateral
        if self.np_random.random() < 0.05:
            self.data.qfrc_applied[3] = self.np_random.uniform(-50, 50)
        else:
            self.data.qfrc_applied[3] = 0.0

        mujoco.mj_step(self.model, self.data)
        self.current_step += 1

        obs = self._get_obs()
        roll_angle = obs[0]
        vel_y = obs[4]

        target_vel = 5.0
        vel_error = target_vel - vel_y

        reward = (
            -1.0 * (vel_error ** 2)
            - 5.0 * (roll_angle ** 2)
            - 0.001 * (steer_act ** 2 + drive_act ** 2)
        )

        terminated = abs(roll_angle) > 0.8 or self.data.qpos[2] < 0.5
        truncated = self.current_step >= self.max_steps

        return obs, reward, terminated, truncated, {}

    def render(self, mode="human"):
        pass
