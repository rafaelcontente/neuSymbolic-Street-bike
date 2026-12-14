#!/usr/bin/env python3
"""Measure SNN spikes in real trajectories (nominal and adversarial)."""
import argparse
import json
import os
import sys
import numpy as np
import torch  # MOVED TO TOP

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bike_env import StreetBikeEnv
from controllers import load_snn
from train_and_eval_snn import setup_adversarial_gusts

def measure_spikes(policy, env, n_episodes=50, seed=42):
    rng = np.random.default_rng(seed)
    spike_counts = []
    roll_regimes = []
    
    for ep in range(n_episodes):
        env_seed = int(rng.integers(0, 2**31))
        obs, _ = env.reset(seed=env_seed)
        policy.reset()
        
        for t in range(1000):
            action = policy.act(obs)
            
            with torch.no_grad():
                obs_t = torch.FloatTensor(obs).unsqueeze(0)
                _ = policy.net(obs_t, *policy._init_mem())
                
                total_spikes = 0
                for module in policy.net.modules():
                    if hasattr(module, 'spike_count'):
                        total_spikes += module.spike_count.item()
                
                spike_counts.append(total_spikes)
                roll_regimes.append(abs(obs[0]))
            
            obs, reward, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
    
    roll_bins = [(0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 0.8)]
    binned_spikes = {}
    for low, high in roll_bins:
        mask = [(low <= r < high) for r in roll_regimes]
        if any(mask):
            binned_spikes[f"{low}-{high}"] = float(np.mean([s for s, m in zip(spike_counts, mask) if m]))
    
    return {
        'mean_spikes': float(np.mean(spike_counts)),
        'std_spikes': float(np.std(spike_counts)),
        'by_roll_regime': binned_spikes,
        'n_measurements': len(spike_counts)
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--snn-path', default='models/snn_candidate_seed0.pt')
    ap.add_argument('--episodes', type=int, default=50)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', default='audit/spike_measurements.json')
    a = ap.parse_args()
    
    print(f"Loading SNN from {a.snn_path}...")
    policy = load_snn(a.snn_path)
    
    print("\nMeasuring spikes in NOMINAL trajectories...")
    env_nominal = StreetBikeEnv(target_vel=3.5)
    nominal = measure_spikes(policy, env_nominal, a.episodes, seed=a.seed)
    
    print("\nMeasuring spikes in ADVERSARIAL trajectories...")
    env_adv = StreetBikeEnv(target_vel=3.5)
    setup_adversarial_gusts(env_adv, 1000, np.random.default_rng(a.seed))
    adversarial = measure_spikes(policy, env_adv, a.episodes, seed=a.seed)
    
    results = {'nominal': nominal, 'adversarial': adversarial}
    
    print(f"\n{'='*60}")
    print(f"Spike Measurements (real trajectories)")
    print(f"{'='*60}")
    print(f"Nominal: {nominal['mean_spikes']:.1f} ± {nominal['std_spikes']:.1f} spikes/step")
    print(f"Adversarial: {adversarial['mean_spikes']:.1f} ± {adversarial['std_spikes']:.1f} spikes/step")
    print(f"{'='*60}")
    
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Results saved to {a.out}")

if __name__ == '__main__':
    main()
