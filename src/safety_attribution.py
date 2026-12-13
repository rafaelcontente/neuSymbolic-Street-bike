#!/usr/bin/env python3
"""Safety attribution analysis.

Separates safety violations before and after the shield filter.
Measures:
- Near-falls without shield (policy's intrinsic safety)
- Near-falls with shield (residual risk)
- Shield's safety contribution
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bike_env import StreetBikeEnv
from stl_shield import STLSafetyShield
from controllers import load_snn


def analyze_safety_attribution(
    policy,
    n_episodes: int = 50,
    roll_threshold: float = 0.8,
    seed: int = 42
) -> dict:
    """Run episodes with and without shield, track near-falls."""
    env = StreetBikeEnv(target_vel=3.5)
    shield = STLSafetyShield(margin=0.75, hold=0.3)
    
    rng = np.random.default_rng(seed)
    
    # Metrics without shield
    without_shield_near_falls = 0
    without_shield_max_roll = 0.0
    without_shield_falls = 0
    
    # Metrics with shield
    with_shield_near_falls = 0
    with_shield_max_roll = 0.0
    with_shield_falls = 0
    with_shield_interventions = 0
    
    for ep in range(n_episodes):
        env_seed = int(rng.integers(0, 2**31))
        
        # Run WITHOUT shield
        obs, _ = env.reset(seed=env_seed)
        policy.reset()
        ep_max_roll_without = 0.0
        ep_near_fall_without = False
        
        for t in range(1000):
            action = policy.act(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            
            roll = abs(obs[0])
            ep_max_roll_without = max(ep_max_roll_without, roll)
            
            if roll > roll_threshold * 0.9:  # 90% of threshold = near-fall
                ep_near_fall_without = True
            
            if terminated:
                without_shield_falls += 1
                break
            if truncated:
                break
        
        if ep_near_fall_without:
            without_shield_near_falls += 1
        without_shield_max_roll = max(without_shield_max_roll, ep_max_roll_without)
        
        # Run WITH shield
        obs, _ = env.reset(seed=env_seed)
        policy.reset()
        if hasattr(shield, 'reset'):
            shield.reset()
        
        ep_max_roll_with = 0.0
        ep_near_fall_with = False
        ep_interventions = 0
        
        for t in range(1000):
            action_policy = policy.act(obs)
            action_shield, intervention = shield.filter_action(
                obs, action_policy, t=t * env.unwrapped.model.opt.timestep
            )
            
            if intervention:
                ep_interventions += 1
            
            obs, reward, terminated, truncated, _ = env.step(action_shield)
            
            roll = abs(obs[0])
            ep_max_roll_with = max(ep_max_roll_with, roll)
            
            if roll > roll_threshold * 0.9:
                ep_near_fall_with = True
            
            if terminated:
                with_shield_falls += 1
                break
            if truncated:
                break
        
        if ep_near_fall_with:
            with_shield_near_falls += 1
        with_shield_max_roll = max(with_shield_max_roll, ep_max_roll_with)
        with_shield_interventions += ep_interventions
    
    return {
        'episodes': n_episodes,
        'roll_threshold': roll_threshold,
        'without_shield': {
            'falls': without_shield_falls,
            'fall_rate': without_shield_falls / n_episodes,
            'near_falls': without_shield_near_falls,
            'near_fall_rate': without_shield_near_falls / n_episodes,
            'max_roll_observed': without_shield_max_roll
        },
        'with_shield': {
            'falls': with_shield_falls,
            'fall_rate': with_shield_falls / n_episodes,
            'near_falls': with_shield_near_falls,
            'near_fall_rate': with_shield_near_falls / n_episodes,
            'max_roll_observed': with_shield_max_roll,
            'total_interventions': with_shield_interventions
        },
        'shield_contribution': {
            'falls_prevented': without_shield_falls - with_shield_falls,
            'near_falls_prevented': without_shield_near_falls - with_shield_near_falls,
            'max_roll_reduction': without_shield_max_roll - with_shield_max_roll
        }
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
    ap.add_argument('--roll-threshold', type=float, default=0.8)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', default='audit/safety_attribution.json')
    a = ap.parse_args()
    
    print(f"Loading SNN from {a.snn_path}...")
    policy = load_snn(a.snn_path)
    
    print(f"\nAnalyzing safety attribution over {a.episodes} episodes...")
    results = analyze_safety_attribution(policy, a.episodes, a.roll_threshold, a.seed)
    
    print(f"\n{'='*60}")
    print(f"Safety Attribution Analysis")
    print(f"{'='*60}")
    print(f"Roll threshold: {a.roll_threshold} rad")
    print(f"Near-fall threshold: {a.roll_threshold * 0.9:.2f} rad (90% of threshold)")
    print(f"\nWithout Shield:")
    print(f"  Falls: {results['without_shield']['falls']}/{results['episodes']} ({results['without_shield']['fall_rate']:.1%})")
    print(f"  Near-falls: {results['without_shield']['near_falls']}/{results['episodes']} ({results['without_shield']['near_fall_rate']:.1%})")
    print(f"  Max roll observed: {results['without_shield']['max_roll_observed']:.3f} rad")
    print(f"\nWith Shield:")
    print(f"  Falls: {results['with_shield']['falls']}/{results['episodes']} ({results['with_shield']['fall_rate']:.1%})")
    print(f"  Near-falls: {results['with_shield']['near_falls']}/{results['episodes']} ({results['with_shield']['near_fall_rate']:.1%})")
    print(f"  Max roll observed: {results['with_shield']['max_roll_observed']:.3f} rad")
    print(f"  Total interventions: {results['with_shield']['total_interventions']}")
    print(f"\nShield Contribution:")
    print(f"  Falls prevented: {results['shield_contribution']['falls_prevented']}")
    print(f"  Near-falls prevented: {results['shield_contribution']['near_falls_prevented']}")
    print(f"  Max roll reduction: {results['shield_contribution']['max_roll_reduction']:.3f} rad")
    print(f"{'='*60}")
    
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w') as f:
        json.dump(to_native(results), f, indent=2)
    print(f"\n✓ Results saved to {a.out}")


if __name__ == '__main__':
    main()
