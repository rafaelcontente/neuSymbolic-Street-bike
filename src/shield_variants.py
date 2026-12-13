#!/usr/bin/env python3
"""Shield variants: Override (current), Blend, and Minimal Change (control barrier)."""
import numpy as np
from typing import Tuple


class BlendShield:
    """Blend shield: mixes policy action with safe action based on robustness margin."""
    
    def __init__(self, margin: float = 0.75, hold: float = 0.3, blend_alpha: float = 0.5):
        self.margin = margin
        self.hold = hold
        self.blend_alpha = blend_alpha
        self._hold_counter = 0
        self._last_intervention = False
    
    def filter_action(
        self,
        obs: np.ndarray,
        action_policy: np.ndarray,
        t: float = 0.0
    ) -> Tuple[np.ndarray, bool]:
        roll, roll_rate = obs[0], obs[1]
        predicted_roll = roll + 0.2 * roll_rate
        rho = 0.8 - abs(predicted_roll)
        
        intervention = False
        action_safe = np.array([
            -15.0 * roll - 20.0 * roll_rate,  # PD recovery
            action_policy[1]  # Keep drive
        ])
        
        if rho < self.margin or self._hold_counter > 0:
            intervention = True
            # Blend: alpha * policy + (1-alpha) * safe
            action_final = self.blend_alpha * action_policy + (1 - self.blend_alpha) * action_safe
            self._hold_counter = int(self.hold / 0.02)  # 0.3s at 50Hz
        else:
            action_final = action_policy
        
        if self._hold_counter > 0:
            self._hold_counter -= 1
        
        return action_final.astype(np.float32), intervention
    
    def reset(self):
        self._hold_counter = 0


class MinimalChangeShield:
    """Minimal change shield: adjusts policy action minimally to satisfy STL constraint."""
    
    def __init__(self, margin: float = 0.75, hold: float = 0.3):
        self.margin = margin
        self.hold = hold
        self._hold_counter = 0
    
    def filter_action(
        self,
        obs: np.ndarray,
        action_policy: np.ndarray,
        t: float = 0.0
    ) -> Tuple[np.ndarray, bool]:
        roll, roll_rate = obs[0], obs[1]
        predicted_roll = roll + 0.2 * roll_rate
        rho = 0.8 - abs(predicted_roll)
        
        intervention = False
        
        if rho < self.margin or self._hold_counter > 0:
            intervention = True
            # Minimal change: only adjust steering to satisfy constraint
            # Target: make predicted_roll = 0 (upright)
            target_roll_rate = -roll / 0.2  # What roll_rate would make predicted_roll = 0
            roll_rate_error = target_roll_rate - roll_rate
            
            # PD correction to achieve target roll_rate
            steer_correction = -15.0 * roll - 20.0 * roll_rate_error
            
            # Apply minimal change: only modify steering, keep drive
            action_final = action_policy.copy()
            action_final[0] = steer_correction
            action_final[1] = action_policy[1]  # Keep drive
            
            self._hold_counter = int(self.hold / 0.02)
        else:
            action_final = action_policy
        
        if self._hold_counter > 0:
            self._hold_counter -= 1
        
        return action_final.astype(np.float32), intervention
    
    def reset(self):
        self._hold_counter = 0


class OverrideShield:
    """Override shield (current implementation): replaces policy action with safe action."""
    
    def __init__(self, margin: float = 0.75, hold: float = 0.3):
        self.margin = margin
        self.hold = hold
        self._hold_counter = 0
    
    def filter_action(
        self,
        obs: np.ndarray,
        action_policy: np.ndarray,
        t: float = 0.0
    ) -> Tuple[np.ndarray, bool]:
        roll, roll_rate = obs[0], obs[1]
        predicted_roll = roll + 0.2 * roll_rate
        rho = 0.8 - abs(predicted_roll)
        
        intervention = False
        action_safe = np.array([
            -15.0 * roll - 20.0 * roll_rate,
            action_policy[1]
        ])
        
        if rho < self.margin or self._hold_counter > 0:
            intervention = True
            action_final = action_safe
            self._hold_counter = int(self.hold / 0.02)
        else:
            action_final = action_policy
        
        if self._hold_counter > 0:
            self._hold_counter -= 1
        
        return action_final.astype(np.float32), intervention
    
    def reset(self):
        self._hold_counter = 0
