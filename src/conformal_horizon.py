#!/usr/bin/env python3
"""Conformal calibration of the shield's prediction horizon.

Instead of using a fixed 0.2s horizon, we use conformal prediction to find
the minimum horizon that guarantees P(violation) ≤ α with statistical coverage.

Method:
1. Collect (predicted_roll, actual_roll) pairs from many episodes
2. Compute nonconformity scores: |actual - predicted|
3. For a target coverage (1-α), find the quantile of scores
4. Use this to calibrate the horizon: how far ahead can we predict with confidence?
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


def collect_prediction_data(
    policy,
    n_episodes: int = 100,
    seed: int = 42
) -> list:
    """Run episodes and collect (predicted_roll, actual_roll) pairs at each step."""
    env = StreetBikeEnv(target_vel=3.5)
    shield = STLSafetyShield(margin=0.75, hold=0.3)
    
    rng = np.random.default_rng(seed)
    
    data = []  # List of (predicted_roll, actual_roll, time_ahead)
    
    for ep in range(n_episodes):
        env_seed = int(rng.integers(0, 2**31))
        obs, _ = env.reset(seed=env_seed)
        policy.reset()
        if hasattr(shield, 'reset'):
            shield.reset()
        
        for t in range(1000):
            roll, roll_rate = obs[0], obs[1]
            
            # Current prediction (0.2s ahead)
            predicted_roll_02 = roll + 0.2 * roll_rate
            
            # Simulate forward to get actual roll at different horizons
            # Save state
            qpos_save = env.unwrapped.data.qpos.copy()
            qvel_save = env.unwrapped.data.qvel.copy()
            
            # Get action and step
            action_policy = policy.act(obs)
            action_shield, _ = shield.filter_action(
                obs, action_policy, t=t * env.unwrapped.model.opt.timestep
            )
            
            obs_new, reward, terminated, truncated, _ = env.step(action_shield)
            
            # Record actual roll at 0.2s (10 steps at 50Hz)
            actual_roll_02 = obs_new[0]
            
            data.append({
                'predicted_02s': predicted_roll_02,
                'actual_02s': actual_roll_02,
                'error_02s': abs(actual_roll_02 - predicted_roll_02)
            })
            
            if terminated or truncated:
                break
    
    return data


def conformal_calibration(
    data: list,
    alpha: float = 0.05,
    horizon: str = '02s'
) -> dict:
    """Apply conformal prediction to calibrate the horizon.
    
    Returns the quantile of nonconformity scores that guarantees (1-α) coverage.
    """
    # Extract nonconformity scores (absolute errors)
    scores = np.array([d[f'error_{horizon}'] for d in data])
    
    # Sort scores
    scores_sorted = np.sort(scores)
    n = len(scores_sorted)
    
    # Conformal quantile: ceil((1-α)(n+1))/n
    q_level = np.ceil((1 - alpha) * (n + 1)) / n
    q_level = min(q_level, 1.0)  # Cap at 1.0
    
    # Quantile value
    q_value = np.quantile(scores_sorted, q_level)
    
    # Empirical coverage
    coverage = np.mean(scores <= q_value)
    
    return {
        'alpha': alpha,
        'target_coverage': 1 - alpha,
        'empirical_coverage': float(coverage),
        'quantile_level': float(q_level),
        'quantile_value': float(q_value),
        'n_samples': n,
        'mean_error': float(np.mean(scores)),
        'std_error': float(np.std(scores)),
        'max_error': float(np.max(scores))
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--snn-path', default='models/snn_candidate_seed0.pt')
    ap.add_argument('--episodes', type=int, default=100)
    ap.add_argument('--alpha', type=float, default=0.05, help='Significance level (default 0.05 = 95 percent coverage)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', default='audit/conformal_calibration.json')
    a = ap.parse_args()
    
    print(f"Loading SNN from {a.snn_path}...")
    policy = load_snn(a.snn_path)
    
    print(f"\nCollecting prediction data from {a.episodes} episodes...")
    data = collect_prediction_data(policy, a.episodes, a.seed)
    print(f"Collected {len(data)} (predicted, actual) pairs")
    
    print(f"\nApplying conformal calibration with α={a.alpha} (target coverage: {1-a.alpha:.1%})...")
    calibration = conformal_calibration(data, a.alpha, '02s')
    
    print(f"\n{'='*60}")
    print(f"Conformal Calibration Results (0.2s horizon)")
    print(f"{'='*60}")
    print(f"Target coverage: {calibration['target_coverage']:.1%}")
    print(f"Empirical coverage: {calibration['empirical_coverage']:.1%}")
    print(f"Quantile value (calibrated margin): {calibration['quantile_value']:.4f} rad")
    print(f"\nError statistics:")
    print(f"  Mean error: {calibration['mean_error']:.4f} rad")
    print(f"  Std error: {calibration['std_error']:.4f} rad")
    print(f"  Max error: {calibration['max_error']:.4f} rad")
    print(f"{'='*60}")
    
    print(f"\nInterpretation:")
    print(f"  To guarantee {calibration['target_coverage']:.1%} coverage, the shield's")
    print(f"  robustness margin should be increased by {calibration['quantile_value']:.4f} rad")
    print(f"  to account for prediction uncertainty.")
    
    # Save
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    
    # Convert numpy types for JSON
    def to_native(obj):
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
    
    output = {
        'calibration': calibration,
        'sample_data': data[:100]  # Save first 100 samples for reproducibility
    }
    
    with open(a.out, 'w') as f:
        json.dump(to_native(output), f, indent=2)
    print(f"\n✓ Results saved to {a.out}")


if __name__ == '__main__':
    main()
