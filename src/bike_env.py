import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np


class StreetBikeEnv(gym.Env):
    IDX_STEER_QPOS = 8
    IDX_STEER_QVEL = 7
    IDX_ROOT_QPOS = slice(0, 7)
    IDX_ROOT_QVEL = slice(0, 6)

    def __init__(self, xml_path="mujoco_models/motorcycle.xml", target_vel=5.0, alive_bonus=1.0, fall_penalty=50.0):
        super().__init__()
        self.target_vel = target_vel
        self.alive_bonus, self.fall_penalty = alive_bonus, fall_penalty
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        assert self.model.njnt == 4, f"Expected 4 joints, got {self.model.njnt}"
        assert self.model.nq >= 10, f"Expected >=10 qpos, got {self.model.nq}"
        assert self.model.nv >= 9, f"Expected >=9 qvel, got {self.model.nv}"

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32)
        self.max_steps = 1000

        # Valores nominais para a randomização (massa e inércia escalam juntas)
        self.CH = self.model.body("chassis").id
        self.m0 = float(self.model.body_mass[self.CH])
        self.I0 = self.model.body_inertia[self.CH].copy()
        self.fric_geoms = [self.model.geom(n).id for n in ("floor", "rear_wheel_geom", "front_wheel_geom")]
        self.WHEEL_R = 0.30
        self.current_step = 0
        self.external_roll_torque = None   # callable(t_seconds) -> N·m; sobrepõe a rajada aleatória

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.current_step = 0

        self.data.qpos[self.IDX_ROOT_QPOS] = [0.0, 0.0, 0.65, 1.0, 0.0, 0.0, 0.0]
        self.data.qvel[self.IDX_ROOT_QVEL] = [0.0, self.target_vel, 0.0, 0.0, 0.0, 0.0]
        # Rodas já a girar à velocidade de rolamento (senão arrastam e travam a mota)
        for j in ("rear_spin", "front_spin"):
            self.data.qvel[self.model.joint(j).dofadr[0]] = self.target_vel / self.WHEEL_R

        opts = options or {}
        unknown = set(opts) - {'mass_scale', 'mu', 'init_roll'}
        if unknown:
            raise ValueError(f'unknown reset options: {sorted(unknown)}')
        k = self.np_random.uniform(0.75, 1.15)
        k = opts.get('mass_scale', k)
        self.model.body_mass[self.CH] = self.m0 * k
        self.model.body_inertia[self.CH] = self.I0 * k     # a inércia acompanha a massa
        mu = self.np_random.uniform(0.7, 1.1)
        mu = opts.get('mu', mu)
        for g in self.fric_geoms:                          # chão E rodas (MuJoCo usa o máximo dos dois)
            self.model.geom_friction[g, 0] = mu
        mujoco.mj_setConst(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)


        if 'init_roll' in opts:
            q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, np.array([0.0, 1.0, 0.0]), opts['init_roll'])
            self.data.qpos[3:7] = q
            mujoco.mj_forward(self.model, self.data)
        return self._get_obs(), {}

    def _get_obs(self):
        # Roll = rotação em torno do eixo de avanço (+Y do corpo).
        R = self.data.xmat[self.CH].reshape(3, 3)
        roll_angle = -np.arcsin(np.clip(R[2, 0], -1.0, 1.0))

        roll_rate = self.data.qvel[4]                      # velocidade angular em torno de Y local
        steer_angle = self.data.qpos[self.IDX_STEER_QPOS]
        steer_rate = self.data.qvel[self.IDX_STEER_QVEL]
        vel_y = float(self.data.qvel[0:3] @ R[:, 1])       # velocidade ao longo do eixo de avanço

        return np.array([roll_angle, roll_rate, steer_angle, steer_rate, vel_y], dtype=np.float32)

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
        if self.external_roll_torque is not None:
            self.data.qfrc_applied[4] = self.external_roll_torque(self.current_step * self.model.opt.timestep)
        elif self.np_random.random() < 0.05:
            self.data.qfrc_applied[4] = self.np_random.uniform(-50, 50)
        else:
            self.data.qfrc_applied[4] = 0.0

        # Perturbação: binário de rolamento (rajada de vento)
        if self.np_random.random() < 0.05:
            self.data.qfrc_applied[4] = self.np_random.uniform(-50, 50)
        else:
            self.data.qfrc_applied[4] = 0.0

        mujoco.mj_step(self.model, self.data)
        self.current_step += 1

        obs = self._get_obs()
        roll_angle = obs[0]
        vel_y = obs[4]
        vel_error = self.target_vel - vel_y

        reward = (
            -1.0 * (vel_error ** 2)
            - 5.0 * (roll_angle ** 2)
            - 0.001 * (steer_act ** 2 + drive_act ** 2)
        )

        terminated = abs(roll_angle) > 0.8 or self.data.qpos[2] < 0.3
        truncated = self.current_step >= self.max_steps

        reward += self.alive_bonus - (self.fall_penalty if terminated else 0.0)

        return obs, reward, terminated, truncated, {}

    def render(self, mode="human"):
        pass