#!/usr/bin/env python3
"""Compare shield variants: Override, Blend, Minimal Change."""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bike_env import StreetBikeEnv
from shield_variants import OverrideShield, BlendShield, MinimalChangeShield
from controllers import load_snn


def evaluate_shield_variant(
    policy,
    shield,
    shield_name: str,
    n_episodes: int = 50,
    seed: int = 42
) -> dict:
    """Evaluate a shield variant and return metrics."""
    env = StreetBikeEnv(target_vel=3.5)
    
    rng = np.random.default_rng(seed)
    
    falls = 0
    total_interventions = 0
    total_reward = 0.0
    total_steps = 0
    max_roll = 0.0
    avg_speed_error = 0.0
    total_control_effort = 0.0
    
    for ep in range(n_episodes):
        env_seed = int(rng.integers(0, 2**31))
        obs, _ = env.reset(seed=env_seed)
        policy.reset()
        shield.reset()
        
        ep_reward = 0.0
        ep_steps = 0
        ep_interventions = 0
        ep_max_roll = 0.0
        ep_speed_errors = []
        ep_control_efforts = []
        
        for t in range(1000):
            action_policy = policy.act(obs)
            action_shield, intervention = shield.filter_action(
                obs, action_policy, t=t * env.unwrapped.model.opt.timestep
            )
            
            if intervention:
                ep_interventions += 1
            
            obs, reward, terminated, truncated, info = env.step(action_shield)
            
            roll = abs(obs[0])
            ep_max_roll = max(ep_max_roll, roll)
            
            # Speed error (target is 3.5 m/s)
            speed = obs[4] if len(obs) > 4 else 0.0
            ep_speed_errors.append(abs(speed - 3.5))
            
            # Control effort (steering torque magnitude)
            ep_control_efforts.append(abs(action_shield[0]))
            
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
        avg_speed_error += np.mean(ep_speed_errors) if ep_speed_errors else 0.0
        total_control_effort += np.sum(ep_control_efforts)
    
    return {
        'shield': shield_name,
        'episodes': n_episodes,
        'falls': falls,
        'fall_rate': falls / n_episodes,
        'total_interventions': total_interventions,
        'intervention_rate': total_interventions / max(1, total_steps),
        'avg_reward': total_reward / n_episodes,
        'max_roll_observed': max_roll,
        'avg_speed_error': avg_speed_error / n_episodes,
        'total_control_effort': total_control_effort
    }



def to_native(obj):
    """Convert numpy types to native Python types for JSON serialization."""
    import numpy as np
    if isinstance(obj, dict):
        return {k: to_native(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [to_native(v) for v in obj]
    elif isinstance(obj, (np.floating, float)):
        return float(obj)
    elif isinstance(obj, (np.integer, int)):
        return int(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--snn-path', default='models/snn_candidate_seed0.pt')
    ap.add_argument('--episodes', type=int, default=50)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', default='audit/shield_variants_comparison.json')
    a = ap.parse_args()
    
    print(f"Loading SNN from {a.snn_path}...")
    policy = load_snn(a.snn_path)
    
    shields = [
        ('Override', OverrideShield(margin=0.75, hold=0.3)),
        ('Blend (α=0.5)', BlendShield(margin=0.75, hold=0.3, blend_alpha=0.5)),
        ('Minimal Change', MinimalChangeShield(margin=0.75, hold=0.3))
    ]
    
    results = []
    
    for shield_name, shield in shields:
        print(f"\nEvaluating {shield_name} shield...")
        result = evaluate_shield_variant(policy, shield, shield_name, a.episodes, a.seed)
        results.append(result)
        
        print(f"  Falls: {result['falls']}/{result['episodes']} ({result['fall_rate']:.1%})")
        print(f"  Intervention rate: {result['intervention_rate']:.1%}")
        print(f"  Max roll: {result['max_roll_observed']:.3f} rad")
        print(f"  Avg speed error: {result['avg_speed_error']:.3f} m/s")
        print(f"  Total control effort: {result['total_control_effort']:.1f}")
    
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w') as f:
        json.dump(to_native(results), f, indent=2)
    print(f"\n✓ Results saved to {a.out}")


if __name__ == '__main__':
    main()
