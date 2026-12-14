#!/usr/bin/env python3
"""Train MLP baseline with proper DAgger (teacher labels in all rounds)."""
import argparse
import os
import sys
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bike_env import StreetBikeEnv
from controllers import PDController

class MLPController(nn.Module):
    def __init__(self, obs_dim=5, action_dim=2, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh()
        )
    
    def forward(self, x):
        return self.net(x)
    
    def act(self, obs):
        with torch.no_grad():
            obs_t = torch.FloatTensor(obs).unsqueeze(0)
            action = self.net(obs_t).squeeze(0).numpy()
        return action.astype(np.float32)
    
    def reset(self):
        pass

def train_mlp_dagger(teacher, student, env, episodes=120, max_steps=1000, noise=0.3):
    optimizer = torch.optim.Adam(student.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    
    for round_idx in range(4):
        print(f"  Round {round_idx}...")
        dataset = []
        per_round = max(2, episodes // 4)
        
        for ep in range(per_round):
            obs, _ = env.reset(seed=ep + round_idx * 1000)
            teacher.reset()
            student.reset()
            
            for t in range(max_steps):
                # Student generates trajectory, but teacher provides labels
                student_action = student.act(obs)
                teacher_action = teacher.act(obs)
                
                # Round 0: use teacher action with noise
                # Rounds 1-3: use student action to explore, but label with teacher
                if round_idx == 0:
                    action = teacher_action + noise * np.random.randn(*teacher_action.shape)
                else:
                    # Mix student and teacher actions for exploration
                    alpha = 0.5  # 50% student, 50% teacher
                    action = alpha * student_action + (1 - alpha) * teacher_action
                
                # Always label with teacher action (DAgger)
                dataset.append((obs.copy(), teacher_action.copy()))
                
                obs, reward, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    break
        
        print(f"    Dataset size: {len(dataset)}")
        
        student.train()
        for epoch in range(10):
            total_loss = 0.0
            all_obs = np.array([x[0] for x in dataset])
            all_actions = np.array([x[1] for x in dataset])
            
            for batch_start in range(0, len(dataset), 32):
                batch_obs = torch.FloatTensor(all_obs[batch_start:batch_start+32])
                batch_actions = torch.FloatTensor(all_actions[batch_start:batch_start+32])
                
                pred = student(batch_obs)
                loss = criterion(pred, batch_actions)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
            print(f"    Epoch {epoch}: loss {total_loss/len(dataset):.6f}")
    
    return student

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=120)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', default='models/mlp_baseline.pt')
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    
    print("Creating teacher (PD) and student (MLP)...")
    teacher = PDController()
    student = MLPController()
    env = StreetBikeEnv(target_vel=3.5)
    
    print(f"\nTraining MLP with DAgger ({a.episodes} episodes, 4 rounds, noise=0.3)...")
    student = train_mlp_dagger(teacher, student, env, a.episodes)
    
    torch.save(student.state_dict(), a.out)
    print(f"\n✓ MLP saved to {a.out}")

if __name__ == '__main__':
    main()
