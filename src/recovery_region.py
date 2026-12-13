#!/usr/bin/env python3
"""Recovery region map: which initial states can PD+shield recover from?

Sweeps a grid of (roll, roll_rate) initial conditions at fixed speed and gust,
and records whether the controller recovers without:
- Falling (|roll| > 1.2 rad)
- Saturating actuators (|steer| > 15 N·m for > 0.5s)
- Exceeding STL margin (|roll| > 0.8 rad)

Output: 2D heatmap (roll vs roll_rate) of recovery success/failure.
"""
import argparse
import json
import os
import sys

import mujoco
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bike_env import StreetBikeEnv
from stl_shield import STLSafetyShield


class PDController:
    """Simple PD controller matching the teacher used in training."""
    def __init__(self, kp_roll=15.0, kd_roll=20.0, kp_speed=2.0):
        self.kp_roll = kp_roll
        self.kd_roll = kd_roll
        self.kp_speed = kp_speed
        self.target_speed = 3.5

    def act(self, obs):
        roll, roll_rate = obs[0], obs[1]
        speed = obs[4] if len(obs) > 4 else 3.5
        steer = -self.kp_roll * roll - self.kd_roll * roll_rate
        drive = self.kp_speed * (self.target_speed - speed)
        return np.array([steer, drive], dtype=np.float32)

    def reset(self):
        pass


def simulate_recovery(
    env, controller, shield,
    initial_roll: float,
    initial_roll_rate: float,
    gust_torque: float,
    gust_duration_s: float = 0.5,
    max_steps: int = 500,  # 10s at 50Hz
    actuator_limit: float = 15.0,
    saturation_window: int = 25  # 0.5s at 50Hz
) -> dict:
    """Simulate from initial state, return recovery outcome."""
    # Reset env
    obs, _ = env.reset(seed=42)
    controller.reset()
    if hasattr(shield, 'reset'):
        shield.reset()

    # Set initial conditions by applying impulses (approximate)
    # We'll use a simpler approach: reset with custom qpos/qvel
    env.unwrapped.data.qpos[2] = initial_roll  # roll (check your model's qpos layout)
    env.unwrapped.data.qvel[2] = initial_roll_rate
    mujoco.mj_forward(env.unwrapped.model, env.unwrapped.data)

    # Track metrics
    max_roll = abs(initial_roll)
    max_actuator = 0.0
    saturation_count = 0
    fell = False
    violated_stl = False
    recovered = False

    gust_steps = int(gust_duration_s / env.unwrapped.model.opt.timestep)

    for t in range(max_steps):
        obs = env._get_obs() if hasattr(env, '_get_obs') else env.unwrapped._get_obs()

        # Apply gust during first gust_steps
        if t < gust_steps and gust_torque != 0:
            # Apply torque to roll DOF (index depends on model, typically 2 or 3)
            # Try to find the roll joint index
            roll_joint_idx = 2  # Default assumption
            if roll_joint_idx < len(env.unwrapped.data.qfrc_applied):
                env.unwrapped.data.qfrc_applied[roll_joint_idx] = gust_torque

        # Get action
        action = controller.act(obs)
        action_shield, intervention = shield.filter_action(
            obs, action, t=t * env.unwrapped.model.opt.timestep
        )

        # Check actuator saturation
        steer = action_shield[0]
        max_actuator = max(max_actuator, abs(steer))
        if abs(steer) > actuator_limit:
            saturation_count += 1

        # Step
        obs, reward, terminated, truncated, _ = env.step(action_shield)

        roll = abs(obs[0])
        max_roll = max(max_roll, roll)

        if roll > 0.8:
            violated_stl = True
        if roll > 1.2:
            fell = True
            break

        # Reset applied force
        env.unwrapped.data.qfrc_applied[:] = 0.0

    # Recovery criterion: roll < 0.1 rad at end, no fall, no STL violation
    final_roll = abs(obs[0])
    saturated = saturation_count > saturation_window
    recovered = (final_roll < 0.1) and (not fell) and (not violated_stl) and (not saturated)

    return {
        'recovered': recovered,
        'fell': fell,
        'violated_stl': violated_stl,
        'saturated': saturated,
        'max_roll': float(max_roll),
        'final_roll': float(final_roll),
        'max_actuator': float(max_actuator)
    }


def sweep_recovery_region(
    controller, shield,
    roll_range=(-0.5, 0.5, 21),
    roll_rate_range=(-2.0, 2.0, 21),
    speed: float = 3.5,
    gust_torque: float = 40.0,
    gust_duration_s: float = 0.5
) -> np.ndarray:
    """Sweep grid of initial conditions, return 2D recovery map."""
    env = StreetBikeEnv(target_vel=speed)

    rolls = np.linspace(*roll_range)
    roll_rates = np.linspace(*roll_rate_range)

    recovery_map = np.zeros((len(roll_rates), len(rolls)), dtype=int)
    # 0 = not recovered, 1 = recovered, 2 = fell, 3 = STL violation, 4 = saturated

    for i, rr in enumerate(roll_rates):
        for j, r in enumerate(rolls):
            result = simulate_recovery(
                env, controller, shield,
                initial_roll=r,
                initial_roll_rate=rr,
                gust_torque=gust_torque,
                gust_duration_s=gust_duration_s
            )
            if result['fell']:
                recovery_map[i, j] = 2
            elif result['violated_stl']:
                recovery_map[i, j] = 3
            elif result['saturated']:
                recovery_map[i, j] = 4
            elif result['recovered']:
                recovery_map[i, j] = 1
            else:
                recovery_map[i, j] = 0

    return recovery_map, rolls, roll_rates


def plot_recovery_map(recovery_map, rolls, roll_rates, gust_torque, out_path):
    """Plot 2D heatmap of recovery region."""
    fig, ax = plt.subplots(figsize=(10, 8))

    # Custom colormap: green=recovered, red=fell, orange=STL violation, yellow=saturated
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(['#333333', '#3ddc84', '#ff5d5d', '#ff9a1f', '#ffeb3b'])

    im = ax.imshow(recovery_map, extent=[rolls[0], rolls[-1], roll_rates[0], roll_rates[-1]],
                   origin='lower', cmap=cmap, vmin=0, vmax=4, aspect='auto')

    ax.set_xlabel('Initial Roll (rad)')
    ax.set_ylabel('Initial Roll Rate (rad/s)')
    ax.set_title(f'Recovery Region: PD+Shield, gust={gust_torque} N·m, 0.5s\n'
                 f'Green=recovered, Red=fell, Orange=STL violation, Yellow=saturated, Dark=failed')
    ax.grid(True, alpha=0.3)

    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#3ddc84', label='Recovered'),
        Patch(facecolor='#ff5d5d', label='Fell'),
        Patch(facecolor='#ff9a1f', label='STL violation'),
        Patch(facecolor='#ffeb3b', label='Actuator saturated'),
        Patch(facecolor='#333333', label='Failed (other)')
    ]
    ax.legend(handles=legend_elements, loc='upper right')

    plt.colorbar(im, ax=ax, ticks=[0, 1, 2, 3, 4])
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"✓ Plot saved to {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--speed', type=float, default=3.5)
    ap.add_argument('--gust-torque', type=float, default=40.0)
    ap.add_argument('--gust-duration', type=float, default=0.5)
    ap.add_argument('--roll-range', nargs=3, type=float, default=[-0.5, 0.5, 21])
    ap.add_argument('--roll-rate-range', nargs=3, type=float, default=[-2.0, 2.0, 21])
    ap.add_argument('--out', default='audit/recovery_region.json')
    ap.add_argument('--plot', default='docs/recovery_region.png')
    a = ap.parse_args()

    print(f"Creating PD controller + STL shield...")
    controller = PDController()
    shield = STLSafetyShield(margin=0.75, hold=0.3)

    print(f"Sweeping recovery region: speed={a.speed} m/s, gust={a.gust_torque} N·m for {a.gust_duration}s")
    print(f"  Roll range: {a.roll_range}")
    print(f"  Roll rate range: {a.roll_rate_range}")

    recovery_map, rolls, roll_rates = sweep_recovery_region(
        controller, shield,
        roll_range=tuple(a.roll_range),
        roll_rate_range=tuple(a.roll_rate_range),
        speed=a.speed,
        gust_torque=a.gust_torque,
        gust_duration_s=a.gust_duration
    )

    # Summary stats
    total = recovery_map.size
    recovered = np.sum(recovery_map == 1)
    fell = np.sum(recovery_map == 2)
    stl_violation = np.sum(recovery_map == 3)
    saturated = np.sum(recovery_map == 4)
    failed = np.sum(recovery_map == 0)

    print(f"\n{'='*60}")
    print(f"Recovery Region Summary")
    print(f"{'='*60}")
    print(f"Total initial conditions: {total}")
    print(f"  Recovered: {recovered} ({recovered/total:.1%})")
    print(f"  Fell: {fell} ({fell/total:.1%})")
    print(f"  STL violation: {stl_violation} ({stl_violation/total:.1%})")
    print(f"  Actuator saturated: {saturated} ({saturated/total:.1%})")
    print(f"  Failed (other): {failed} ({failed/total:.1%})")
    print(f"{'='*60}")

    # Plot
    plot_recovery_map(recovery_map, rolls, roll_rates, a.gust_torque, a.plot)

    # Save data
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    data = {
        'speed': a.speed,
        'gust_torque': a.gust_torque,
        'gust_duration_s': a.gust_duration,
        'roll_range': list(a.roll_range),
        'roll_rate_range': list(a.roll_rate_range),
        'recovery_map': recovery_map.tolist(),
        'rolls': rolls.tolist(),
        'roll_rates': roll_rates.tolist(),
        'summary': {
            'total': int(total),
            'recovered': int(recovered),
            'fell': int(fell),
            'stl_violation': int(stl_violation),
            'saturated': int(saturated),
            'failed': int(failed)
        }
    }
    with open(a.out, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"✓ Data saved to {a.out}")


if __name__ == '__main__':
    main()
