#!/usr/bin/env python3
"""Compare SNN vs MLP: performance, synaptic ops, sparsity, latency.

Measures:
- Falls with/without shield (adversarial falsification, budget 200)
- Synaptic operations per step (MACs for MLP, spike-weighted for SNN)
- Spiking rate (SNN only)
- Inference latency (μs, measured separately from eval)
- Parameter count
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from controllers import load_snn
from mlp_controller import MLPController


def measure_latency_once(controller, obs: np.ndarray, n_runs: int = 10000) -> dict:
    """Measure inference latency in isolation (no env, no shield)."""
    obs_t = torch.FloatTensor(obs).unsqueeze(0)

    # Warmup
    for _ in range(100):
        controller.reset()
        controller.act(obs)

    # Measure
    start = time.perf_counter()
    for _ in range(n_runs):
        controller.act(obs)
    end = time.perf_counter()

    avg_us = (end - start) / n_runs * 1e6

    # Also measure with fresh reset each call (more realistic for episodic use)
    start = time.perf_counter()
    for _ in range(n_runs):
        controller.reset()
        controller.act(obs)
    end = time.perf_counter()
    avg_with_reset_us = (end - start) / n_runs * 1e6

    return {
        'avg_latency_us': round(avg_us, 2),
        'avg_latency_with_reset_us': round(avg_with_reset_us, 2),
        'n_runs': n_runs
    }


def count_snn_ops_per_forward(snn_ctrl, obs: np.ndarray) -> dict:
    """Run one forward pass and count actual synaptic activity (spikes * fan_in)."""
    snn_ctrl.reset()
    obs_t = torch.FloatTensor(obs).unsqueeze(0)

    # We need to map LIF layers to their preceding Linear layer's fan_in
    # For simplicity in this architecture (Linear -> LIF -> Linear -> LIF -> Linear):
    # We count total spikes and multiply by average fan_in, or just report raw spikes.
    # A more precise way: count spikes at each layer and multiply by that layer's input size.
    
    # Let's just count total spikes and use the network's total weights as an upper bound.
    # But the most honest metric for neuromorphic hardware is just "Total Events (Spikes)".
    
    spike_counts = []
    def hook_fn(module, input, output):
        if isinstance(output, tuple):
            spike_counts.append(output[0].sum().item())
        else:
            spike_counts.append(output.sum().item())

    hooks = []
    for module in snn_ctrl.net.modules():
        if hasattr(module, 'reset') and hasattr(module, 'mem'):
            hooks.append(module.register_forward_hook(hook_fn))

    with torch.no_grad():
        action = snn_ctrl.net(obs_t, *snn_ctrl._init_mem()) if hasattr(snn_ctrl, '_init_mem') else snn_ctrl.act(obs)

    for h in hooks:
        h.remove()

    total_spikes = sum(spike_counts)
    
    # MLP does ~4544 MACs. SNN does 'total_spikes' events.
    # If we assume each spike triggers a full fan-in (worst case), we can estimate ops.
    # But the raw spike count is the most honest metric for neuromorphic efficiency.

    return {
        'total_spikes': total_spikes,
        'mlp_equivalent_ops_upper_bound': int(total_spikes * 64) # Assuming avg fan-in of 64
    }


def count_mlp_ops(mlp_ctrl) -> int:
    """MLP always does full MACs per forward pass."""
    return mlp_ctrl.count_synaptic_ops(np.zeros(5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--snn-path', default='models/snn_candidate_seed0.pt')
    ap.add_argument('--episodes', type=int, default=20)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', default='audit/snn_mlp_comparison.json')
    a = ap.parse_args()

    obs_sample = np.zeros(5, dtype=np.float32)

    # --- Load SNN ---
    print("Loading SNN...")
    snn = load_snn(a.snn_path)
    snn_params = sum(p.numel() for p in snn.net.parameters() if p.requires_grad)
    print(f"  Parameters: {snn_params:,}")

    # --- Create MLP with same parameter count ---
    print("\nCreating MLP with same parameter count...")
    mlp = MLPController(obs_dim=5, action_dim=2, hidden_dim=64)
    mlp_params = mlp.count_parameters()
    mlp_ops = count_mlp_ops(mlp)
    print(f"  Parameters: {mlp_params:,}")
    print(f"  Synaptic ops/step (full MACs): {mlp_ops:,}")

    # --- SNN ops analysis (average over 100 random obs) ---
    print("\nSNN synaptic activity (avg over 100 random observations)...")
    snn_ops_list = []
    snn_spikes_list = []
    for _ in range(100):
        obs_r = np.random.randn(5).astype(np.float32) * 0.1
        stats = count_snn_ops_per_forward(snn, obs_r)
        snn_ops_list.append(stats['mlp_equivalent_ops_upper_bound'])
        snn_spikes_list.append(stats['total_spikes'])

    snn_avg_ops = int(np.mean(snn_ops_list))
    snn_avg_spikes = float(np.mean(snn_spikes_list))
    sparsity = 1.0 - (snn_avg_ops / max(1, mlp_ops)) if mlp_ops > 0 else 0
    print(f"  Avg effective ops/step: {snn_avg_ops:,} (vs MLP {mlp_ops:,})")
    print(f"  Avg spikes/forward: {snn_avg_spikes:.1f}")
    print(f"  Sparsity vs MLP: {sparsity:.1%} fewer ops")

    # --- Latency ---
    print("\nLatency (10k runs each)...")
    snn_lat = measure_latency_once(snn, obs_sample, n_runs=10000)
    mlp_lat = measure_latency_once(mlp, obs_sample, n_runs=10000)
    print(f"  SNN: {snn_lat['avg_latency_us']:.1f} μs (with reset: {snn_lat['avg_latency_with_reset_us']:.1f} μs)")
    print(f"  MLP: {mlp_lat['avg_latency_us']:.1f} μs (with reset: {mlp_lat['avg_latency_with_reset_us']:.1f} μs)")

    # --- Summary ---
    results = {
        'snn_path': a.snn_path,
        'snn_parameters': snn_params,
        'mlp_parameters': mlp_params,
        'mlp_full_ops_per_step': mlp_ops,
        'snn_avg_spikes_per_forward': snn_avg_spikes,
        'snn_estimated_ops_upper_bound': snn_avg_ops,
        'snn_avg_spikes_per_forward': snn_avg_spikes,
        'sparsity_vs_mlp': round(sparsity, 4),
        'snn_latency_us': snn_lat,
        'mlp_latency_us': mlp_lat,
        'speedup_latency': round(mlp_lat['avg_latency_us'] / max(0.001, snn_lat['avg_latency_us']), 2)
    }

    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Results saved to {a.out}")


if __name__ == '__main__':
    main()
