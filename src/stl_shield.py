import numpy as np


class STLSafetyShield:
    """
    Runtime safety shield (Simplex architecture) for the STL specification  G( |roll| < max_roll ).

    - Predictive robustness:  rho = max_roll - |roll + tau * roll_rate|     (rho < 0  =>  violation predicted within tau s)
    - rho >= margin : the policy action passes through unchanged.
    - rho <  margin : steering is replaced by a PD recovery action (mode="override"), or mixed with it (mode="blend").
      Drive command is always preserved.
    - Hysteresis: after a trigger the recovery stays active for `hold` seconds. Found by automated falsification
      (src/falsify.py): without it, hand-off chattering with a non-stabilising policy could end in a fall.

    Every intervention is recorded in `self.events` with a human-readable `message` (see `explain`).
    Call `filter_action(obs, action, t=<seconds>)` so events carry a time stamp.
    """
    def __init__(self, margin=0.75, max_roll=0.8, tau=0.2, kp=15.0, kd=20.0, mode="override", hold=0.3, dt=0.005, max_events=100000):
        self.margin, self.max_roll, self.tau, self.kp, self.kd, self.mode = margin, max_roll, tau, kp, kd, mode
        self.events, self.max_events, self.calls = [], max_events, 0
        self.hold_calls, self._hold = int(round(hold / dt)), 0     # hysteresis: stay in recovery for `hold` seconds after a trigger

    def evaluate_robustness(self, obs):
        roll, roll_rate = obs[0], obs[1]
        return self.max_roll - abs(roll + self.tau * roll_rate)

    def predicted_roll(self, obs):
        return float(obs[0] + self.tau * obs[1])

    def filter_action(self, obs, rl_action, t=None):
        self.calls += 1
        rho = self.evaluate_robustness(obs)
        if rho < self.margin:
            self._hold = self.hold_calls
        elif self._hold > 0:
            self._hold -= 1                                          # still holding the recovery controller
        else:
            return rl_action, False
        w = 1.0 if self.mode == "override" else float(np.clip((self.margin - rho) / self.margin, 0.0, 1.0))
        recovery = float(np.clip(-(self.kp * obs[0] + self.kd * obs[1]) / 10.0, -1.0, 1.0))
        safe = np.array([(1 - w) * rl_action[0] + w * recovery, rl_action[1]], dtype=np.float32)
        if len(self.events) < self.max_events:
            ev = {"t": None if t is None else float(t), "step": self.calls - 1,
                  "obs": [float(x) for x in obs], "rho": float(rho), "predicted_roll": self.predicted_roll(obs),
                  "proposed": [float(x) for x in rl_action], "applied": [float(x) for x in safe], "weight": w}
            ev["message"] = self.explain(ev)
            self.events.append(ev)
        return safe, True

    def explain(self, ev):
        """One-line, human-readable reason for an intervention."""
        return (f"rho={ev['rho']:.3f} < margin {self.margin} | roll={ev['obs'][0]:+.3f} rad, rate={ev['obs'][1]:+.2f} rad/s "
                f"-> predicted roll {ev['predicted_roll']:+.3f} rad in {self.tau}s | "
                f"{self.mode}: steer {ev['proposed'][0]:+.2f} -> {ev['applied'][0]:+.2f} (PD Kp={self.kp}, Kd={self.kd}, weight {ev['weight']:.2f}); drive kept")

    def reset_events(self):
        self.events, self.calls, self._hold = [], 0, 0