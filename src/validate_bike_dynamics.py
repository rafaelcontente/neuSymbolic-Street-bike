"""Validate bike dynamics using the existing StreetBikeEnv.
Tests stability across speed range by simulating with PD controller.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bike_env import StreetBikeEnv
from controllers import PDController

def test_stability_at_speed(speed, duration=10.0, pd_kp=15.0, pd_kd=20.0):
    """Test if bike can maintain balance at given speed with PD controller."""
    env = StreetBikeEnv(target_vel=speed)
    pd = PDController(speed, kp=pd_kp, kd=pd_kd)
    
    obs, _ = env.reset(seed=42)
    
    n_steps = int(duration / env.model.opt.timestep)
    max_roll = 0
    fall = False
    
    for _ in range(n_steps):
        action = pd.act(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        
        roll = obs[0]
        max_roll = max(max_roll, abs(roll))
        
        if terminated:
            fall = True
            break
    
    return {
        'stable': not fall,
        'max_roll': float(max_roll),
        'fell': fall
    }

def validate_dynamics(output_path=None):
    """Test stability across speed range."""
    speeds = [2.0, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0]
    results = []
    
    print("Validating bike dynamics with PD controller across speed range...")
    print(f"{'Speed (m/s)':<12} {'Stable':<10} {'Max Roll (rad)':<15}")
    print("-" * 40)
    
    for speed in speeds:
        result = test_stability_at_speed(speed)
        results.append({'speed': float(speed), **result})
        
        stable_str = "YES" if result['stable'] else "NO"
        print(f"{speed:<12.1f} {stable_str:<10} {result['max_roll']:<15.3f}")
    
    # Summary
    stable_speeds = [r['speed'] for r in results if r['stable']]
    if stable_speeds:
        print(f"\n✓ Stable speed range with PD: {min(stable_speeds):.1f} - {max(stable_speeds):.1f} m/s")
    else:
        print("\n⚠ No stable speed range found")
    
    if output_path:
        with open(output_path, 'w') as f:
            json.dump({'speeds': speeds, 'results': results}, f, indent=2)
        print(f"✓ Results saved to {output_path}")
    
    return results

def main():
    output_path = 'audit/bike_dynamics_validation.json'
    os.makedirs('audit', exist_ok=True)
    validate_dynamics(output_path)

if __name__ == '__main__':
    main()
