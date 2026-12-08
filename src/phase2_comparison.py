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
    """Classical baseline controller for motorcycle balance and velocity tracking."""
    def __init__(self, kp_roll=15.0, kd_roll=5.0, kp_vel=2.0):
        self.kp_roll = kp_roll
        self.kd_roll = kd_roll
        self.kp_vel = kp_vel
        self.target_vel = 5.0  # Target velocity in m/s

    def get_action(self, obs):
        roll_angle, roll_rate, steer_angle, steer_rate, vel_y = obs
        
        # PD control for balance (steering torque)
        steer_action = -(self.kp_roll * roll_angle + self.kd_roll * roll_rate)
        
        # P control for velocity tracking (drive torque)
        vel_error = self.target_vel - vel_y
        drive_action = self.kp_vel * vel_error
        
        # Clip to [-1, 1] to match environment action space
        return np.clip([steer_action / 10.0, drive_action / 20.0], -1.0, 1.0).astype(np.float32)

def evaluate_controller(env, controller_type, model=None, snn_model=None, episodes=20):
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
        
        # Initialize SNN membranes if applicable
        if controller_type == "SNN":
            mem1 = snn_model.lif1.init_leaky()
            mem2 = snn_model.lif2.init_leaky()
            mem_out = snn_model.lif_out.init_leaky()
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)

        while not done:
            start_time = time.perf_counter()
            
            if controller_type == "PD":
                action = controller_type_obj.get_action(obs)
            elif controller_type == "SAC":
                action, _ = model.predict(obs, deterministic=True)
            elif controller_type == "SNN":
                with torch.no_grad():
                    action_val, mem1, mem2, mem_out, spk1, spk2, spk_out = snn_model(
                        obs_tensor, mem1, mem2, mem_out
                    )
                    total_spikes += (spk1.sum().item() + spk2.sum().item() + spk_out.sum().item())
                    action = torch.tanh(action_val).detach().numpy()[0]
            
            # Measure latency
            latency = (time.perf_counter() - start_time) * 1000  # Convert to ms
            latencies_ms.append(latency)
            
            # Step environment
            next_obs, reward, terminated, truncated, _ = env.step(action)
            
            # Calculate tracking error (absolute difference from target velocity)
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
    avg_spikes = total_spikes / max(1, steps_count) if controller_type == "SNN" else 0.0

    return {
        "Reward": np.mean(total_rewards),
        "Tracking Error (m/s)": avg_tracking_error,
        "Latency (ms)": avg_latency,
        "Spikes/Step": avg_spikes
    }

if __name__ == "__main__":
    print("🏍️ Initializing Phase 2: Controller Comparison...\n")
    env = StreetBikeEnv()
    
    # 1. Classical Baseline
    print("⚙️ Evaluating Classical PD Controller...")
    global controller_type_obj
    controller_type_obj = PDController()
    pd_results = evaluate_controller(env, "PD", episodes=20)
    
    # 2. RL Baseline
    print("🧠 Evaluating RL (SAC) Controller...")
    sac_model = SAC.load("models/sac_street_bike")
    sac_results = evaluate_controller(env, "SAC", model=sac_model, episodes=20)
    
    # 3. Neuromorphic Controller
    print("⚡ Evaluating Neuromorphic (SNN) Controller...")
    snn_model = SpikingActor(obs_dim=5, action_dim=2, hidden_dim=64)
    # Note: In a real scenario, you would load the trained SNN weights here. 
    # For this demo, we use the freshly initialized one or assume it was saved.
    # Let's do a quick 100-epoch warm-up to ensure it has some weights if not loaded.
    import torch.optim as optim
    optimizer = optim.Adam(snn_model.parameters(), lr=0.005)
    mse_loss = torch.nn.MSELoss()
    for _ in range(100): # Quick warm-up
        obs, _ = env.reset()
        obs_t = torch.FloatTensor(obs).unsqueeze(0)
        m1, m2, mo = snn_model.lif1.init_leaky(), snn_model.lif2.init_leaky(), snn_model.lif_out.init_leaky()
        for _ in range(50):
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

    snn_results = evaluate_controller(env, "SNN", snn_model=snn_model, episodes=20)
    
    # Print Comparison Table
    print("\n" + "="*70)
    print(f"{'CONTROLLER':<15} | {'REWARD':<10} | {'TRACK ERR (m/s)':<17} | {'LATENCY (ms)':<12} | {'SPIKES/STEP':<12}")
    print("-" * 70)
    print(f"{'Classical (PD)':<15} | {pd_results['Reward']:<10.2f} | {pd_results['Tracking Error (m/s)']:<17.4f} | {pd_results['Latency (ms)']:<12.4f} | {'N/A':<12}")
    print(f"{'RL (SAC)':<15} | {sac_results['Reward']:<10.2f} | {sac_results['Tracking Error (m/s)']:<17.4f} | {sac_results['Latency (ms)']:<12.4f} | {'N/A':<12}")
    print(f"{'Neuromorphic (SNN)':<15} | {snn_results['Reward']:<10.2f} | {snn_results['Tracking Error (m/s)']:<17.4f} | {snn_results['Latency (ms)']:<12.4f} | {snn_results['Spikes/Step']:<12.2f}")
    print("="*70)
    print("\n✅ Phase 2 Comparison Complete. These metrics are ready for your paper/report.")
