import sys
import os
import time
import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from bike_env import StreetBikeEnv
from stable_baselines3 import SAC
from snn_policy import SpikingActor

class PDController:
    def __init__(self, kp_roll=15.0, kd_roll=5.0, kp_vel=5.0):
        self.kp_roll = kp_roll
        self.kd_roll = kd_roll
        self.kp_vel = kp_vel
        self.target_vel = 5.0

    def get_action(self, obs):
        roll_angle, roll_rate, steer_angle, steer_rate, vel_y = obs
        steer_action = -(self.kp_roll * roll_angle + self.kd_roll * roll_rate)
        vel_error = self.target_vel - vel_y
        drive_action = self.kp_vel * vel_error
        return np.clip([steer_action / 10.0, drive_action / 20.0], -1.0, 1.0).astype(np.float32)

def evaluate_controller(env, controller_type, model=None, snn_model=None, episodes=10):
    total_rewards = []
    tracking_errors = []
    latencies_ms = []
    total_spikes = 0
    steps_count = 0
    target_vel = 5.0

    for ep in range(episodes):
        obs, _ = env.reset()
        ep_reward = 0
        done = False
        
        if controller_type == "SNN":
            mem1 = snn_model.lif1.init_leaky()
            mem2 = snn_model.lif2.init_leaky()
            mem_out = snn_model.lif_out.init_leaky()
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)

        while not done:
            start_time = time.perf_counter()
            
            if controller_type == "PD":
                action = PDController().get_action(obs)
            elif controller_type == "SAC":
                action, _ = model.predict(obs, deterministic=True)
            elif controller_type == "SNN":
                with torch.no_grad():
                    action_val, mem1, mem2, mem_out, spk1, spk2, spk_out = snn_model(
                        obs_tensor, mem1, mem2, mem_out
                    )
                    # FIX: Count spikes per step
                    total_spikes += (spk1.sum().item() + spk2.sum().item() + spk_out.sum().item())
                    action = torch.tanh(action_val).detach().numpy()[0]
            
            latency = (time.perf_counter() - start_time) * 1000
            latencies_ms.append(latency)
            steps_count += 1  # FIX: Increment step count
            
            next_obs, reward, terminated, truncated, _ = env.step(action)
            
            current_vel = next_obs[4]
            tracking_errors.append(abs(target_vel - current_vel))
            
            ep_reward += reward
            obs = next_obs
            if controller_type == "SNN":
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
                
            done = terminated or truncated
            
        total_rewards.append(ep_reward)

    avg_latency = np.mean(latencies_ms)
    avg_tracking_error = np.mean(tracking_errors)
    # FIX: Divide by actual steps_count
    avg_spikes = total_spikes / max(1, steps_count) if controller_type == "SNN" else 0.0

    return {
        "Reward": np.mean(total_rewards),
        "Track Err (m/s)": avg_tracking_error,
        "Latency (ms)": avg_latency,
        "Spikes/Step": avg_spikes
    }

if __name__ == "__main__":
    print("🏍️ Initializing Phase 2: Controller Comparison...\n")
    env = StreetBikeEnv()
    
    print("⚙️ Evaluating Classical PD Controller...")
    pd_results = evaluate_controller(env, "PD", episodes=10)
    
    print("🧠 Evaluating RL (SAC) Controller...")
    sac_model = SAC.load("models/sac_street_bike")
    sac_results = evaluate_controller(env, "SAC", model=sac_model, episodes=10)
    
    print("⚡ Evaluating Neuromorphic (SNN) Controller...")
    snn_model = SpikingActor(obs_dim=5, action_dim=2, hidden_dim=64)
    
    # Quick Behavioral Cloning warm-up to ensure valid spikes and movement
    optimizer = torch.optim.Adam(snn_model.parameters(), lr=0.01)
    mse_loss = torch.nn.MSELoss()
    for ep in range(200):
        obs, _ = env.reset()
        obs_t = torch.FloatTensor(obs).unsqueeze(0)
        m1, m2, mo = snn_model.lif1.init_leaky(), snn_model.lif2.init_leaky(), snn_model.lif_out.init_leaky()
        for _ in range(100):
            target, _ = sac_model.predict(obs, deterministic=True)
            val, m1, m2, mo, _, _, _ = snn_model(obs_t, m1, m2, mo)
            m1, m2, mo = m1.detach(), m2.detach(), mo.detach()
            loss = mse_loss(torch.tanh(val), torch.FloatTensor(target).unsqueeze(0))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            obs, _, term, trun, _ = env.step(torch.tanh(val).detach().numpy()[0])
            obs_t = torch.FloatTensor(obs).unsqueeze(0)
            if term or trun: break

    snn_results = evaluate_controller(env, "SNN", snn_model=snn_model, episodes=10)
    
    print("\n" + "="*75)
    print(f"{'CONTROLLER':<18} | {'REWARD':<10} | {'TRACK ERR (m/s)':<17} | {'LATENCY (ms)':<12} | {'SPIKES/STEP':<12}")
    print("-" * 75)
    print(f"{'Classical (PD)':<18} | {pd_results['Reward']:<10.2f} | {pd_results['Track Err (m/s)']:<17.4f} | {pd_results['Latency (ms)']:<12.4f} | {'N/A':<12}")
    print(f"{'RL (SAC)':<18} | {sac_results['Reward']:<10.2f} | {sac_results['Track Err (m/s)']:<17.4f} | {sac_results['Latency (ms)']:<12.4f} | {'N/A':<12}")
    print(f"{'Neuromorphic (SNN)':<18} | {snn_results['Reward']:<10.2f} | {snn_results['Track Err (m/s)']:<17.4f} | {snn_results['Latency (ms)']:<12.4f} | {snn_results['Spikes/Step']:<12.2f}")
    print("="*75)
    print("\n✅ Phase 2 Comparison Complete. Metrics are now physically accurate.")
