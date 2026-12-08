import numpy as np

class STLSafetyShield:
    """
    Neurosymbolic Safety Shield using Signal Temporal Logic (STL) principles.
    Enforces the safety predicate: |roll_angle| < 0.8 rad at all times.
    """
    def __init__(self, safety_threshold=0.6, max_roll=0.8):
        self.safety_threshold = safety_threshold  # Start intervening before hard limit
        self.max_roll = max_roll

    def evaluate_robustness(self, obs):
        """
        Calculates STL robustness. 
        Positive value = safe, Negative value = specification violated.
        """
        roll_angle = obs[0]
        return self.max_roll - abs(roll_angle)

    def filter_action(self, obs, rl_action):
        """
        Intercepts the RL action. If robustness is low, it projects the action 
        onto the safe set using symbolic rules.
        """
        robustness = self.evaluate_robustness(obs)
        
        # If robustness drops below the buffer zone, the neural policy is risking a violation
        if robustness < (self.max_roll - self.safety_threshold):
            roll_angle = obs[0]
            
            # Symbolic override: Apply maximum corrective steering torque
            # Normalize back to [-1, 1] range expected by the environment
            corrective_steer = -np.sign(roll_angle) * 1.0
            
            # Preserve the neural network's drive (acceleration) intention
            safe_action = np.array([corrective_steer, rl_action[1]], dtype=np.float32)
            return safe_action, True  # Action was modified by the shield
            
        return rl_action, False  # Action is safe, pass through unchanged
