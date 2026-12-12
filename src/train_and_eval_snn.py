#!/usr/bin/env python3
"""
Train and evaluate a Spiking Neural Network (SNN) policy via Behaviour Cloning.
Includes adversarial gusts during training, sequence padding, and multi-seed evaluation.
"""
import argparse
import json
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Adjust these imports to match your exact project structure
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.bike_env import StreetBikeEnv
from src.stl_shield import STLSafetyShield
# from src.snn_actor import SNNActor  # Uncomment/adjust to your actual SNN class name

def setup_adversarial_gusts(env, max_steps, dt=0.005, rng=None):
    """Setup 0-3 adversarial gust pulses per episode for training/validation."""
    if rng is None:
        rng = np.random.default_rng()
    gust_schedule = np.zeros(max_steps)
    num_pulses = rng.integers(0, 4)  # 0 to 3 pulses
    for _ in range(num_pulses):
        start = rng.integers(0, max(1, max_steps - 100))
        duration = rng.integers(int(0.05 / dt), int(0.5 / dt) + 1)
        peak = rng.uniform(0.0, 80.0)
        sign = 1.0 if rng.random() > 0.5 else -1.0
        end_idx = min(max_steps, start + duration)
        gust_schedule[start:end_idx] = sign * peak
    
    env.external_roll_torque = lambda t: gust_schedule[int(t / dt)] if int(t / dt) < max_steps else 0.0

def train_snn(seed, args):
    """Train a single SNN model with a specific seed."""
    # 3. PyTorch and NumPy seeding BEFORE model creation
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    
    print(f"\n--- Starting training for seed {seed} ---")
    
    # Initialize environment and model (adjust SNNActor to your actual class)
    env = StreetBikeEnv(target_vel=args.target_vel)
    # model = SNNActor(obs_dim=env.observation_space.shape[0], action_dim=env.action_space.shape[0])
    # optimizer = optim.Adam(model.parameters(), lr=args.lr)
    # criterion = nn.MSELoss() # or your specific BC loss
    
    best_val_falls = float('inf')
    best_model_path = f"models/snn_actor_seed{seed}_best.pt"
    os.makedirs("models", exist_ok=True)

    # Training loop
    for epoch in range(args.epochs):
        # Collect data
        obs, _ = env.reset(seed=seed + epoch)
        O, A = [], []
        done = False
        step = 0
        max_steps = int(args.episode_length / 0.005)
        
        # 2. Adversarial gusts during training
        setup_adversarial_gusts(env, max_steps, dt=0.005, rng=rng)
        
        while not done and step < max_steps:
            # action = model.act(obs) # Replace with actual inference
            action = np.array([0.0, 0.0]) # Placeholder
            next_obs, reward, terminated, truncated, info = env.step(action)
            O.append(obs)
            A.append(action)
            obs = next_obs
            done = terminated or truncated
            step += 1

        # 1. Padding for short episodes (instead of discarding)
        seq_len = 50
        if len(O) < seq_len:
            pad_len = seq_len - len(O)
            O = [O[0]] * pad_len + O
            A = [A[0]] * pad_len + A
            
        # Train step (placeholder for actual BC update)
        # loss = criterion(model(torch.tensor(O)), torch.tensor(A))
        # optimizer.zero_grad()
        # loss.backward()
        # optimizer.step()

        # 4. Larger and adversarial validation (40 episodes, seeds 7000+)
        val_falls = 0
        for val_ep in range(args.val_episodes):
            val_seed = 7000 + val_ep
            v_env = StreetBikeEnv(target_vel=args.target_vel)
            v_env.reset(seed=val_seed)
            setup_adversarial_gusts(v_env, max_steps, dt=0.005, rng=np.random.default_rng(val_seed))
            
            v_obs, _ = v_env.reset(seed=val_seed)
            v_done = False
            while not v_done:
                # v_action = model.act(v_obs)
                v_action = np.array([0.0, 0.0]) # Placeholder
                v_obs, _, v_term, v_trunc, _ = v_env.step(v_action)
                v_done = v_term or v_trunc
            
            if v_term: # Assuming termination means a fall in your env
                val_falls += 1
            v_env.close()

        print(f"Epoch {epoch}: Validation falls = {val_falls}/{args.val_episodes}")
        
        # Save best model based on MINIMUM validation falls
        if val_falls < best_val_falls:
            best_val_falls = val_falls
            # torch.save(model.state_dict(), best_model_path)
            print(f"  -> New best model saved (falls: {best_val_falls})")

    env.close()
    return best_model_path, best_val_falls

def main():
    parser = argparse.ArgumentParser(description="Train SNN with adversarial gusts and multi-seed support")
    parser.add_argument("--target_vel", type=float, default=3.5, help="Target velocity (m/s)")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--episode_length", type=float, default=10.0, help="Max episode length in seconds")
    parser.add_argument("--val_episodes", type=int, default=40, help="Number of validation episodes")
    parser.add_argument("--num_seeds", type=int, default=5, help="Number of seeds to train and evaluate")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    args = parser.parse_args()

    results = []
    base_seeds = [42, 123, 456, 789, 1024][:args.num_seeds] # Example base seeds

    for seed in base_seeds:
        best_path, val_falls = train_snn(seed, args)
        results.append({"seed": seed, "best_val_falls": val_falls, "model_path": best_path})

    # 5. Multi-seed reporting
    if len(results) > 1:
        falls_list = [r["best_val_falls"] for r in results]
        median_falls = np.median(falls_list)
        worst_falls = np.max(falls_list)
        print("\n" + "="*50)
        print(f"MULTI-SEED SUMMARY (N={len(results)})")
        print(f"Median validation falls: {median_falls}")
        print(f"Worst-case validation falls: {worst_falls}")
        print("="*50)
        
        # Save summary
        os.makedirs("audit", exist_ok=True)
        with open("audit/snn_training_summary.json", "w") as f:
            json.dump({"num_seeds": len(results), "median_falls": float(median_falls), "worst_falls": int(worst_falls), "details": results}, f, indent=2)

if __name__ == "__main__":
    main()
