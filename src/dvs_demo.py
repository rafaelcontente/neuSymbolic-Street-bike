import sys
import os

# Adicionar a raiz do projeto ao sys.path para encontrar o dvs_simulator.so
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import time

from bike_env import StreetBikeEnv
from stable_baselines3 import SAC
from snn_policy import SpikingActor
import dvs_simulator

def run_dvs_demo():
    print("🎥 Initializing DVS Demo...")
    
    # Load environment and models
    env = StreetBikeEnv()
    sac_model = SAC.load("models/sac_street_bike")
    
    # Initialize SNN
    snn_model = SpikingActor(obs_dim=5, action_dim=2, hidden_dim=64)
    
    # Quick SNN warm-up
    optimizer = torch.optim.Adam(snn_model.parameters(), lr=0.01)
    mse_loss = torch.nn.MSELoss()
    for ep in range(100):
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
    
    # Initialize DVS
    dvs = dvs_simulator.DVSSimulator(50, 50, 0.05)
    
    # Setup visualization
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
    
    # Event frame accumulator
    event_frame = np.zeros((50, 50))
    
    # Data storage for plotting
    roll_history = []
    vel_history = []
    spike_history = []
    
    def update(frame_num):
        nonlocal event_frame
        
        # Reset environment
        obs, _ = env.reset()
        dvs.reset()
        
        mem1 = snn_model.lif1.init_leaky()
        mem2 = snn_model.lif2.init_leaky()
        mem_out = snn_model.lif_out.init_leaky()
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
        
        total_spikes = 0
        
        # Run for 200 steps
        for step in range(200):
            # Get SNN action
            with torch.no_grad():
                action_val, mem1, mem2, mem_out, spk1, spk2, spk_out = snn_model(
                    obs_tensor, mem1, mem2, mem_out
                )
                action = torch.tanh(action_val).detach().numpy()[0]
                total_spikes += (spk1.sum().item() + spk2.sum().item() + spk_out.sum().item())
            
            # Step environment
            obs, reward, terminated, truncated, _ = env.step(action)
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            
            if terminated or truncated:
                break
            
            # Generate DVS events
            roll, roll_rate, steer, steer_rate, vel = obs
            events = dvs.generate_events(roll, steer, vel)
            
            # Accumulate events
            for e in events:
                event_frame[e.y, e.x] += e.polarity * 0.5
            
            # Decay event frame
            event_frame *= 0.95
        
        # Store history
        roll_history.append(roll)
        vel_history.append(vel)
        spike_history.append(total_spikes / 200.0)
        
        # Clear axes
        ax1.clear()
        ax2.clear()
        ax3.clear()
        
        # Plot 1: Event frame
        im = ax1.imshow(event_frame, cmap='hot', vmin=-1, vmax=1)
        ax1.set_title('DVS Event Frame')
        ax1.set_xlabel('Steer (X)')
        ax1.set_ylabel('Roll (Y)')
        
        # Plot 2: Roll and Velocity over time
        ax2.plot(roll_history[-50:], label='Roll (rad)', color='red')
        ax2.plot(vel_history[-50:], label='Velocity (m/s)', color='blue')
        ax2.set_title('State Over Time')
        ax2.set_xlabel('Episode')
        ax2.legend()
        ax2.grid(True)
        
        # Plot 3: Spike activity
        ax3.plot(spike_history[-50:], label='Spikes/Step', color='green')
        ax3.set_title('Neuromorphic Activity')
        ax3.set_xlabel('Episode')
        ax3.set_ylabel('Spikes/Step')
        ax3.legend()
        ax3.grid(True)
        
        plt.tight_layout()
        
        # Decay event frame for next iteration
        event_frame *= 0.5
    
    # Create animation
    ani = FuncAnimation(fig, update, frames=20, interval=100, repeat=False)
    
    plt.show()
    print("✅ DVS Demo complete!")

if __name__ == "__main__":
    run_dvs_demo()
