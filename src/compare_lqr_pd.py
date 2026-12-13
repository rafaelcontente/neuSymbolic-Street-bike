#!/usr/bin/env python3
"""Compare LQR vs PD controller robustness under adversarial gusts."""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bike_env import StreetBikeEnv
from stl_shield import STLSafetyShield
from lqr_controller import LQRController


class PDController:
    """PD controller matching the teacher."""
    def __init__(self, kp_roll=15.0, kd_roll=20.0):
        self.kp_roll = kp_roll
        self.kd_roll = kd_roll

    def act(self, obs):
        roll, roll_rate = obs[0], obs[1]
        speed = obs[4] if len(obs) > 4 else 3.5
        steer = -self.kp_roll * roll - self.kd_roll * roll_rate
        drive = 2.0 * (3.5 - speed)  # Simple P controller for speed
        return np.array([steer, drive], dtype=np.float32)

    def reset(self):
        pass


def evaluate_controller(
    controller,
    controller_name: str,
    n_episodes: int = 50,
    use_shield: bool = False,
    seed: int = 42
) -> dict:
    """Evaluate controller under adversarial gusts."""
    env = StreetBikeEnv(target_vel=3.5)
    shield = STLSafetyShield(margin=0.75, hold=0.3) if use_shield else None
    
    rng = np.random.default_rng(seed)
    
    falls = 0
    total_interventions = 0
    total_reward = 0.0
    total_steps = 0
    max_roll = 0.0
    
    for ep in range(n_episodes):
        env_seed = int(rng.integers(0, 2**31))
        obs, _ = env.reset(seed=env_seed)
        controller.reset()
        if shield and hasattr(shield, 'reset'):
            shield.reset()
        
        ep_reward = 0.0
        ep_steps = 0
        ep_interventions = 0
        ep_max_roll = 0.0
        
        for t in range(1000):
            action = controller.act(obs)
            
            if shield:
                action_shield, intervention = shield.filter_action(
                    obs, action, t=t * env.unwrapped.model.opt.timestep
                )
                if intervention:
                    ep_interventions += 1
            else:
                action_shield = action
            
            obs, reward, terminated, truncated, _ = env.step(action_shield)
            
            roll = abs(obs[0])
            ep_max_roll = max(ep_max_roll, roll)
            
            ep_reward += reward
            ep_steps += 1
            
            if terminated:
                falls += 1
                break
            if truncated:
                break
        
        total_interventions += ep_interventions
        total_reward += ep_reward
        total_steps += ep_steps
        max_roll = max(max_roll, ep_max_roll)
    
    return {
        'controller': controller_name,
        'shield': use_shield,
        'episodes': n_episodes,
        'falls': falls,
        'fall_rate': falls / n_episodes,
        'total_interventions': total_interventions,
        'intervention_rate': total_interventions / max(1, total_steps),
        'avg_reward': total_reward / n_episodes,
        'max_roll': float(max_roll)
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lqr-path', default='models/lqr_gain.json')
    ap.add_argument('--episodes', type=int, default=50)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', default='audit/lqr_vs_pd_comparison.json')
    a = ap.parse_args()
    
    print("Loading LQR gain...")
    with open(a.lqr_path) as f:
        lqr_data = json.load(f)
    K = np.array(lqr_data['K'])
    lqr = LQRController(K, target_vel=3.5)
    
    print("Creating PD controller...")
    pd = PDController(kp_roll=15.0, kd_roll=20.0)
    
    results = []
    
    for ctrl, name in [(lqr, 'LQR'), (pd, 'PD')]:
        print(f"\nEvaluating {name}...")
        for shield in [False, True]:
            res = evaluate_controller(ctrl, name, a.episodes, shield, a.seed)
            results.append(res)
            
            shield_tag = 'ON ' if shield else 'OFF'
            print(f"  {name:4s} shield={shield_tag} falls={res['falls']}/{res['episodes']} "
                  f"({res['fall_rate']:.1%}) interventions={res['intervention_rate']:.1%} "
                  f"max_roll={res['max_roll']:.3f} rad")
    
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Results saved to {a.out}")


if __name__ == '__main__':
    main()
