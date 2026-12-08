import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from bike_env import StreetBikeEnv
from stable_baselines3 import SAC
from stl_shield import STLSafetyShield

def evaluate_policy(env, model, use_shield=False, episodes=20):
    shield = STLSafetyShield() if use_shield else None
    total_rewards = []
    violations = 0
    shield_interventions = 0

    for ep in range(episodes):
        obs, _ = env.reset()
        ep_reward = 0
        done = False
        
        while not done:
            rl_action, _ = model.predict(obs, deterministic=True)
            
            if use_shield:
                safe_action, intervened = shield.filter_action(obs, rl_action)
                if intervened:
                    shield_interventions += 1
            else:
                safe_action = rl_action

            obs, reward, terminated, truncated, _ = env.step(safe_action)
            ep_reward += reward
            
            # Check for hard violation (roll >= 0.8 rad)
            if abs(obs[0]) >= 0.8:
                violations += 1
                
            done = terminated or truncated
            
        total_rewards.append(ep_reward)

    return np.mean(total_rewards), violations, shield_interventions

if __name__ == "__main__":
    print("🛡️ Loading trained model and evaluating safety...")
    env = StreetBikeEnv()
    model = SAC.load("models/sac_street_bike")

    print("\n--- 1. Evaluating BASELINE (RL Only) ---")
    base_reward, base_violations, _ = evaluate_policy(env, model, use_shield=False, episodes=20)
    print(f"Mean Reward: {base_reward:.2f} | Safety Violations: {base_violations}")

    print("\n--- 2. Evaluating NEUROSYMBOLIC (RL + STL Shield) ---")
    shield_reward, shield_violations, interventions = evaluate_policy(env, model, use_shield=True, episodes=20)
    print(f"Mean Reward: {shield_reward:.2f} | Safety Violations: {shield_violations} | Shield Interventions: {interventions}")

    print("\n✅ Evaluation complete. A successful shield will show 0 or significantly fewer violations.")
