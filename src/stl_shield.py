import numpy as np


class STLSafetyShield:
    """
    Escudo de segurança (arquitetura Simplex) para a especificação STL  G( |roll| < max_roll ).

    - Robustez PREDITIVA:  rho = max_roll - |roll + tau * roll_rate|
    - rho >= margin -> a ação da política passa intacta.
    - rho <  margin -> a direção passa a ser a de um PD de recuperação (proporcional, não bang-bang).
      mode="override": substitui a direção; mode="blend": mistura contínua.
    Medido: misturar com uma política má não basta; o override precoce sim.
    kd elevado é essencial: PD(15,5) cai 12/20 a 3,5 m/s; PD(15,20) cai 0/20.
    """
    def __init__(self, margin=0.75, max_roll=0.8, tau=0.2, kp=15.0, kd=20.0, mode="override"):
        # margin=0.75 e tau=0.2 -> atua quando |roll previsto| > 0,05 rad
        self.margin, self.max_roll, self.tau, self.kp, self.kd, self.mode = margin, max_roll, tau, kp, kd, mode

    def evaluate_robustness(self, obs):
        roll, roll_rate = obs[0], obs[1]
        return self.max_roll - abs(roll + self.tau * roll_rate)

    def filter_action(self, obs, rl_action):
        rho = self.evaluate_robustness(obs)
        if rho >= self.margin:
            return rl_action, False
        w = 1.0 if self.mode == "override" else float(np.clip((self.margin - rho) / self.margin, 0.0, 1.0))
        recovery = np.clip(-(self.kp * obs[0] + self.kd * obs[1]) / 10.0, -1.0, 1.0)
        safe = np.array([(1 - w) * rl_action[0] + w * recovery, rl_action[1]], dtype=np.float32)
        return safe, True