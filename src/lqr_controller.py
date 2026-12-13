#!/usr/bin/env python3
"""LQR controller for the motorcycle, linearized from MuJoCo.

Model structure (from diagnosis):
- 1 actuator: steer_torque
- State: x = [roll, roll_rate, steer_angle, steer_rate] (4D)
- Control: u = [steer_torque] (1D)

Linearizes the dynamics around equilibrium (roll=0, speed=target_vel)
and solves the continuous-time algebraic Riccati equation (CARE).
"""
import argparse
import json
import os
import sys

import numpy as np
import mujoco

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bike_env import StreetBikeEnv


def linearize_at_equilibrium(env, target_vel: float = 3.5, eps: float = 1e-3) -> tuple:
    """Linearize the MuJoCo model around equilibrium using finite differences.
    
    State: x = [roll, roll_rate, steer_angle, steer_rate]  (4D)
    Control: u = [steer_torque]  (1D)
    
    Returns: (A, B) matrices of the linearized system dx/dt = Ax + Bu
    """
    # Reset to equilibrium
    obs, _ = env.reset(seed=42)
    
    # Equilibrium state
    x0 = np.array([0.0, 0.0, 0.0, 0.0])  # [roll, roll_rate, steer, steer_rate]
    u0 = np.array([0.0])  # No steer torque at equilibrium
    
    # Perturb state and measure dx/dt
    A = np.zeros((4, 4))
    for i in range(4):
        x_plus = x0.copy()
        x_plus[i] += eps
        dx_plus = compute_dynamics(env, x_plus, u0, target_vel)
        
        x_minus = x0.copy()
        x_minus[i] -= eps
        dx_minus = compute_dynamics(env, x_minus, u0, target_vel)
        
        A[:, i] = (dx_plus - dx_minus) / (2 * eps)
    
    # Perturb control and measure dx/dt
    B = np.zeros((4, 1))
    for j in range(1):
        u_plus = u0.copy()
        u_plus[j] += eps
        dx_plus = compute_dynamics(env, x0, u_plus, target_vel)
        
        u_minus = u0.copy()
        u_minus[j] -= eps
        dx_minus = compute_dynamics(env, x0, u_minus, target_vel)
        
        B[:, j] = (dx_plus - dx_minus) / (2 * eps)
    
    return A, B


def compute_dynamics(env, state: np.ndarray, control: np.ndarray, target_vel: float) -> np.ndarray:
    """Compute dx/dt for a given state and control by stepping MuJoCo."""
    roll, roll_rate, steer, steer_rate = state
    
    # Reset env to get clean state
    env.unwrapped.data.qpos[:] = 0
    env.unwrapped.data.qvel[:] = 0
    
    # Set position: root at (0, 0, 0.65), quaternion (1, 0, 0, 0)
    env.unwrapped.data.qpos[2] = 0.65  # z
    env.unwrapped.data.qpos[3] = 1.0   # quat w
    
    # Set roll (rotate around x-axis via quaternion)
    # For small angles: quat ≈ [1, roll/2, 0, 0]
    if abs(roll) > 1e-6:
        half_angle = roll / 2
        env.unwrapped.data.qpos[3] = np.cos(half_angle)
        env.unwrapped.data.qpos[4] = np.sin(half_angle)
    
    # Set velocities
    env.unwrapped.data.qvel[1] = target_vel  # forward velocity
    env.unwrapped.data.qvel[3] = roll_rate   # roll rate (angular velocity x)
    
    # Set steer angle and rate
    env.unwrapped.data.qpos[8] = steer       # steer joint angle
    env.unwrapped.data.qvel[7] = steer_rate  # steer joint rate
    
    # Set wheel spin rates (for target_vel)
    wheel_radius = 0.3  # Approximate
    wheel_rate = target_vel / wheel_radius
    env.unwrapped.data.qvel[6] = wheel_rate   # rear wheel
    env.unwrapped.data.qvel[8] = wheel_rate   # front wheel
    
    # Apply control
    env.unwrapped.data.ctrl[:] = control
    
    # Forward kinematics
    mujoco.mj_forward(env.unwrapped.model, env.unwrapped.data)
    
    # Step one dt
    dt = env.unwrapped.model.opt.timestep
    mujoco.mj_step(env.unwrapped.model, env.unwrapped.data)
    
    # Extract new state
    # Roll from quaternion: roll ≈ 2 * atan2(qx, qw)
    qw = env.unwrapped.data.qpos[3]
    qx = env.unwrapped.data.qpos[4]
    new_roll = 2 * np.arctan2(qx, qw)
    
    new_roll_rate = env.unwrapped.data.qvel[3]
    new_steer = env.unwrapped.data.qpos[8]
    new_steer_rate = env.unwrapped.data.qvel[7]
    
    # Compute derivatives
    d_roll = (new_roll - roll) / dt
    d_roll_rate = (new_roll_rate - roll_rate) / dt
    d_steer = (new_steer - steer) / dt
    d_steer_rate = (new_steer_rate - steer_rate) / dt
    
    return np.array([d_roll, d_roll_rate, d_steer, d_steer_rate])


def solve_lqr(A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Solve continuous-time LQR: min ∫(x'Qx + u'Ru) dt
    
    Returns optimal gain K such that u = -Kx
    """
    try:
        from scipy.linalg import solve_continuous_are
        P = solve_continuous_are(A, B, Q, R)
        K = np.linalg.inv(R) @ B.T @ P
        return K
    except ImportError:
        print("scipy not available, using iterative method...")
        return solve_lqr_iterative(A, B, Q, R)


def solve_lqr_iterative(A, B, Q, R, max_iter=1000, tol=1e-6):
    """Iterative solution to CARE."""
    P = Q.copy()
    for _ in range(max_iter):
        P_new = Q + A.T @ P + P @ A - P @ B @ np.linalg.inv(R) @ B.T @ P
        if np.linalg.norm(P_new - P) < tol:
            break
        P = P_new
    K = np.linalg.inv(R) @ B.T @ P
    return K


class LQRController:
    """LQR state-feedback controller."""
    
    def __init__(self, K: np.ndarray, target_vel: float = 3.5):
        self.K = K
        self.target_vel = target_vel
    
    def act(self, obs: np.ndarray) -> np.ndarray:
        roll, roll_rate, steer, steer_rate = obs[0], obs[1], obs[2], obs[3]
        speed = obs[4] if len(obs) > 4 else self.target_vel
        
        x = np.array([roll, roll_rate, steer, steer_rate])
        steer_torque = (-self.K @ x).item()
        drive = 2.0 * (self.target_vel - speed)  # Simple P controller for speed
        
        return np.array([steer_torque, drive], dtype=np.float32)
    
    def reset(self):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--speed', type=float, default=3.5)
    ap.add_argument('--Q-roll', type=float, default=100.0)
    ap.add_argument('--Q-rate', type=float, default=10.0)
    ap.add_argument('--Q-steer', type=float, default=1.0)
    ap.add_argument('--Q-steer-rate', type=float, default=0.1)
    ap.add_argument('--R-steer', type=float, default=1.0)
    ap.add_argument('--out', default='models/lqr_gain.json')
    a = ap.parse_args()
    
    print(f"Linearizing MuJoCo model at speed={a.speed} m/s...")
    env = StreetBikeEnv(target_vel=a.speed)
    
    A, B = linearize_at_equilibrium(env, a.speed)
    
    print(f"\nLinearized system (4D state, 1D control):")
    print(f"A =\n{A}")
    print(f"\nB =\n{B}")
    
    # Check controllability
    C = np.hstack([B, A @ B, A @ A @ B, A @ A @ A @ B])
    rank = np.linalg.matrix_rank(C)
    print(f"\nControllability matrix rank: {rank}/{A.shape[0]}")
    if rank < A.shape[0]:
        print("⚠️  System is NOT controllable!")
    else:
        print("✓ System is controllable")
    
    # Define LQR weights
    Q = np.diag([a.Q_roll, a.Q_rate, a.Q_steer, a.Q_steer_rate])
    R = np.array([[a.R_steer]])
    
    print(f"\nSolving LQR...")
    print(f"Q = diag({a.Q_roll}, {a.Q_rate}, {a.Q_steer}, {a.Q_steer_rate})")
    print(f"R = [{a.R_steer}]")
    
    K = solve_lqr(A, B, Q, R)
    
    print(f"\nOptimal gain K (1x4):")
    print(f"K = [{K[0,0]:.4f}, {K[0,1]:.4f}, {K[0,2]:.4f}, {K[0,3]:.4f}]")
    print(f"\nControl law: steer_torque = -K @ [roll, roll_rate, steer, steer_rate]")
    
    # Check closed-loop stability
    A_cl = A - B @ K
    eigvals = np.linalg.eigvals(A_cl)
    print(f"\nClosed-loop eigenvalues:")
    for i, ev in enumerate(eigvals):
        print(f"  λ{i+1} = {ev:.4f} ({'stable' if np.real(ev) < 0 else 'UNSTABLE'})")
    
    if np.all(np.real(eigvals) < 0):
        print("✓ Closed-loop system is STABLE")
    else:
        print("⚠️  Closed-loop system is UNSTABLE")
    
    # Save
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    data = {
        'speed': a.speed,
        'A': A.tolist(),
        'B': B.tolist(),
        'Q': Q.tolist(),
        'R': R.tolist(),
        'K': K.tolist(),
        'closed_loop_eigenvalues': [complex(ev).real for ev in eigvals],
        'controllable': bool(rank == A.shape[0])
    }
    
    with open(a.out, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"\n✓ LQR gain saved to {a.out}")


if __name__ == '__main__':
    main()
