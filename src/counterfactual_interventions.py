#!/usr/bin/env python3
"""Counterfactual analysis of shield interventions.

For each episode with shield interventions, simulate the SAME episode (same seed)
WITHOUT shield to determine if interventions were necessary or false alarms.

If the episode falls without shield → all interventions in that episode were necessary
If the episode doesn't fall without shield → all interventions were false alarms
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


def run_episode_with_shield(env, policy, shield, seed: int) -> dict:
    """Run episode with shield, return interventions count and episode outcome."""
    obs, _ = env.reset(seed=seed)
    policy.reset()
    if hasattr(shield, 'reset'):
        shield.reset()
    
    interventions = 0
    fell = False
    
    for t in range(1000):
        action_policy = policy.act(obs)
        action_shield, intervention = shield.filter_action(
            obs, action_policy, t=t * env.unwrapped.model.opt.timestep
        )
        
        if intervention:
            interventions += 1
        
        obs, reward, terminated, truncated, _ = env.step(action_shield)
        
        if terminated:
            fell = True
            break
        if truncated:
            break
    
    return {
        'interventions': interventions,
        'fell': fell,
        'steps': t + 1
    }


def run_episode_without_shield(env, policy, seed: int) -> dict:
    """Run episode WITHOUT shield, return if it falls."""
    obs, _ = env.reset(seed=seed)
    policy.reset()
    
    fell = False
    
    for t in range(1000):
        action = policy.act(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        
        if terminated:
            fell = True
            break
        if truncated:
            break
    
    return {
        'fell': fell,
        'steps': t + 1
    }


def analyze_interventions(
    policy,
    n_episodes: int = 50,
    seed: int = 42
) -> dict:
    """Run episodes with and without shield, classify interventions."""
    env = StreetBikeEnv(target_vel=3.5)
    shield = STLSafetyShield(margin=0.75, hold=0.3)
    
    rng = np.random.default_rng(seed)
    
    total_interventions = 0
    necessary_interventions = 0
    false_alarm_interventions = 0
    
    episodes_fell_without_shield = 0
    episodes_with_interventions = 0
    
    episode_details = []
    
    for ep in range(n_episodes):
        env_seed = int(rng.integers(0, 2**31))
        
        # Run with shield
        result_with = run_episode_with_shield(env, policy, shield, env_seed)
        
        if result_with['interventions'] > 0:
            episodes_with_interventions += 1
            total_interventions += result_with['interventions']
            
            # Run WITHOUT shield (same seed)
            result_without = run_episode_without_shield(env, policy, env_seed)
            
            if result_without['fell']:
                # Episode falls without shield → interventions were necessary
                necessary_interventions += result_with['interventions']
                intervention_type = 'necessary'
            else:
                # Episode doesn't fall without shield → interventions were false alarms
                false_alarm_interventions += result_with['interventions']
                intervention_type = 'false_alarm'
            
            episode_details.append({
                'episode': ep,
                'seed': env_seed,
                'interventions': result_with['interventions'],
                'type': intervention_type,
                'fell_without_shield': result_without['fell'],
                'steps_without_shield': result_without['steps']
            })
        else:
            episode_details.append({
                'episode': ep,
                'seed': env_seed,
                'interventions': 0,
                'type': 'no_intervention',
                'fell_without_shield': None,
                'steps_without_shield': None
            })
    
    return {
        'total_episodes': n_episodes,
        'episodes_with_interventions': episodes_with_interventions,
        'total_interventions': total_interventions,
        'necessary_interventions': necessary_interventions,
        'false_alarm_interventions': false_alarm_interventions,
        'necessary_rate': necessary_interventions / max(1, total_interventions),
        'false_alarm_rate': false_alarm_interventions / max(1, total_interventions),
        'episodes_fell_without_shield': episodes_fell_without_shield,
        'episode_details': episode_details
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--snn-path', default='models/snn_candidate_seed0.pt')
    ap.add_argument('--episodes', type=int, default=50)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', default='audit/counterfactual_interventions.json')
    a = ap.parse_args()
    
    print(f"Loading SNN from {a.snn_path}...")
    policy = load_snn(a.snn_path)
    
    print(f"\nAnalyzing {a.episodes} episodes (counterfactual: same seed, no shield)...")
    results = analyze_interventions(policy, a.episodes, a.seed)
    
    print(f"\n{'='*60}")
    print(f"Counterfactual Intervention Analysis")
    print(f"{'='*60}")
    print(f"Total episodes: {results['total_episodes']}")
    print(f"Episodes with interventions: {results['episodes_with_interventions']}")
    print(f"Total interventions: {results['total_interventions']}")
    print(f"  Necessary (episode falls without shield): {results['necessary_interventions']} ({results['necessary_rate']:.1%})")
    print(f"  False alarms (episode survives without shield): {results['false_alarm_interventions']} ({results['false_alarm_rate']:.1%})")
    print(f"{'='*60}")
    
    # Save
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Results saved to {a.out}")


if __name__ == '__main__':
    main()
