import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from bike_env import StreetBikeEnv
from stable_baselines3 import SAC
from snn_policy import SpikingActor
from stl_shield import STLSafetyShield

def train_snn_bc(env, sac_model, snn_model, episodes=500):
    print("🧠 Training Spiking Neural Network (SNN) via Behavioral Cloning from SAC...")
    optimizer = optim.Adam(snn_model.parameters(), lr=0.005)
    mse_loss = nn.MSELoss()
    
    for ep in range(episodes):
        obs, _ = env.reset()
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
        
        # Initialize membrane potentials
        mem1 = snn_model.lif1.init_leaky()
        mem2 = snn_model.lif2.init_leaky()
        mem_out = snn_model.lif_out.init_leaky()
        
        ep_loss = 0
        steps = 0
        done = False
        
        while not done:
            # 1. Get target action from the already-trained, stable SAC model
            sac_action, _ = sac_model.predict(obs, deterministic=True)
            target_action = torch.FloatTensor(sac_action).unsqueeze(0)
            
            # 2. Forward pass through SNN
            action_val, mem1, mem2, mem_out, spk1, spk2, spk_out = snn_model(
                obs_tensor, mem1, mem2, mem_out
            )
            
            # CRITICAL FIX: Detach membranes to prevent the computational graph from growing across time steps
            mem1 = mem1.detach()
            mem2 = mem2.detach()
            mem_out = mem_out.detach()
            
            # SNN outputs unbounded values; we apply tanh to match SAC's output space [-1, 1]
            snn_action = torch.tanh(action_val)
            
            # 3. Loss: Mean Squared Error between SNN action and SAC target action
            loss = mse_loss(snn_action, target_action)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            ep_loss += loss.item()
            steps += 1
            
            # Step environment with SNN action to keep states realistic and diverse
            action_np = snn_action.detach().numpy()[0]
            next_obs, reward, terminated, truncated, _ = env.step(action_np)
            obs_tensor = torch.FloatTensor(next_obs).unsqueeze(0)
            
            done = terminated or truncated
            
        if ep % 100 == 0:
            print(f"  Episode {ep} | Mean MSE Loss: {ep_loss/max(1, steps):.4f}")
            
    print("✅ SNN Behavioral Cloning Training complete.")
    return snn_model

def evaluate_snn(env, model, use_shield=False, episodes=20):
    print("\n📊 Evaluating SNN Policy...")
    shield = STLSafetyShield() if use_shield else None
    
    total_rewards = []
    violations = 0
    total_spikes = 0  # Proxy for neuromorphic energy consumption
    steps_count = 0

    for ep in range(episodes):
        obs, _ = env.reset()
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
        
        mem1 = model.lif1.init_leaky()
        mem2 = model.lif2.init_leaky()
        mem_out = model.lif_out.init_leaky()
        
        ep_reward = 0
        done = False
        
        while not done:
            action_val, mem1, mem2, mem_out, spk1, spk2, spk_out = model(
                obs_tensor, mem1, mem2, mem_out
            )
            
            # Count spikes for energy proxy (sum of all spikes in this timestep)
            total_spikes += (spk1.sum().item() + spk2.sum().item() + spk_out.sum().item())
            steps_count += 1
            
            action = torch.tanh(action_val).detach().numpy()[0]
            
            if use_shield:
                safe_action, _ = shield.filter_action(obs, action)
            else:
                safe_action = action

            next_obs, reward, terminated, truncated, _ = env.step(safe_action)
            obs_tensor = torch.FloatTensor(next_obs).unsqueeze(0)
            
            if abs(next_obs[0]) >= 0.8:
                violations += 1
                
            ep_reward += reward
            done = terminated or truncated
            
        total_rewards.append(ep_reward)

    avg_spikes_per_step = total_spikes / max(1, steps_count)
    print(f"Mean Reward: {np.mean(total_rewards):.2f} | Violations: {violations}")
    print(f"⚡ Neuromorphic Energy Proxy: {avg_spikes_per_step:.2f} spikes/step")
    
    return np.mean(total_rewards), violations, avg_spikes_per_step

if __name__ == "__main__":
    print("🏍️ Loading environment and baseline SAC model...")
    env = StreetBikeEnv()
    sac_model = SAC.load("models/sac_street_bike")
    
    # obs_dim=5 (roll, roll_rate, steer, steer_rate, vel), action_dim=2 (steer_torque, drive_torque)
    snn_model = SpikingActor(obs_dim=5, action_dim=2, hidden_dim=64)
    
    # 1. Train the SNN to mimic the SAC policy
    trained_snn = train_snn_bc(env, sac_model, snn_model, episodes=500)

    # Save checkpoint for explainability tooling (src/explain_snn_vs_pd.py)
    os.makedirs("models", exist_ok=True)
    torch.save(trained_snn.state_dict(), "models/snn_actor.pt")
    from audit import AuditLog
    log = AuditLog("train_snn", {"episodes": 500, "hidden_dim": 64, "teacher": "models/sac_street_bike", "env_speed": env.target_vel})
    log.add_result(checkpoint="models/snn_actor.pt")
    print("audit record:", log.save())
    
    # 2. Evaluate WITHOUT shield
    print("\n--- 1. Evaluating SNN (No Shield) ---")
    evaluate_snn(env, trained_snn, use_shield=False, episodes=20)
    
    # 3. Evaluate WITH neurosymbolic shield
    print("\n--- 2. Evaluating SNN + STL Shield ---")
    evaluate_snn(env, trained_snn, use_shield=True, episodes=20)
    
    print("\n🎉 Neuromorphic evaluation complete! Check the spike metrics above.")
