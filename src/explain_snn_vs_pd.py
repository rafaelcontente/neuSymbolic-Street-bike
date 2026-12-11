"""R6: Explain SNN vs PD agreement by roll regime.
Exports:
  - pd_steer(obs): returns the PD steering action for a given observation.
  - agreement_metrics(snn_actions, pd_actions, obs_array): returns dict with MAE, corr, sign_agreement per regime.
CLI Usage: python src/explain_snn_vs_pd.py [--episodes 20] [--gust 0.0]
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from controllers import PDController, load_snn

# Default PD parameters matching the project
_DEFAULT_PD_KP = 15.0
_DEFAULT_PD_KD = 20.0
_DEFAULT_PD_KP_VEL = 50.0
_DEFAULT_TARGET_VEL = 3.5

def pd_steer(obs):
    """Compute the PD steering action for a given observation (normalized to [-1, 1])."""
    roll, roll_rate, steer, steer_rate, vel_y = obs
    steer_action = -(_DEFAULT_PD_KP * roll + _DEFAULT_PD_KD * roll_rate)
    return float(np.clip(steer_action / 10.0, -1.0, 1.0))

def _get_roll_regime(roll):
    r = abs(roll)
    if r < 0.1:
        return "stable (<0.1 rad)"
    elif r < 0.3:
        return "moderate (0.1-0.3 rad)"
    else:
        return "critical (>=0.3 rad)"

def agreement_metrics(policy_fn, states):
    """Calculate MAE, Pearson correlation, and sign agreement between a given policy and PD steering actions,
    stratified by roll angle regime.
    
    Args:
        policy_fn: callable that takes an observation (1D array) and returns a steering action (scalar).
        states: 2D array of observations (N, 5) where states[:,0] is roll.
        
    Returns:
        dict: {"mae": float, "sign_agreement": float, "by_regime": {regime_name: {...}}}
    """
    states = np.asarray(states)
    rolls = states[:, 0]
    
    # Compute actions
    policy_actions = np.array([policy_fn(s) for s in states])
    pd_actions = np.array([pd_steer(s) for s in states])
    
    # Global metrics
    mae = float(np.mean(np.abs(policy_actions - pd_actions)))
    sign_agree = float(np.mean((policy_actions * pd_actions) >= 0))
    
    # Per-regime metrics
    by_regime = {}
    for regime_name, mask_fn in [
        ("stable (<0.1 rad)", lambda r: np.abs(r) < 0.1),
        ("moderate (0.1-0.3 rad)", lambda r: (np.abs(r) >= 0.1) & (np.abs(r) < 0.3)),
        ("critical (>=0.3 rad)", lambda r: np.abs(r) >= 0.3),
    ]:
        mask = mask_fn(rolls)
        if np.sum(mask) == 0:
            by_regime[regime_name] = {"steer_mae": 0.0, "steer_corr": 0.0, "sign_agreement": 0.0, "samples": 0}
            continue
            
        s_pol = policy_actions[mask]
        s_pd = pd_actions[mask]
        
        regime_mae = float(np.mean(np.abs(s_pol - s_pd)))
        
        if np.std(s_pd) > 1e-6 and np.std(s_pol) > 1e-6:
            corr = float(np.corrcoef(s_pd, s_pol)[0, 1])
        else:
            corr = 1.0 if np.allclose(s_pd, s_pol) else 0.0
            
        regime_sign_agree = float(np.mean((s_pol * s_pd) >= 0))
        
        by_regime[regime_name] = {
            "steer_mae": regime_mae,
            "steer_corr": corr,
            "sign_agreement": regime_sign_agree,
            "samples": int(np.sum(mask))
        }
        
    return {"mae": mae, "sign_agreement": sign_agree, "by_regime": by_regime}

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--gust", type=float, default=0.0, help="Fixed gust peak (N·m) to stress the policy")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    from bike_env import StreetBikeEnv
    
    pd = PDController(_DEFAULT_TARGET_VEL)
    snn = load_snn("models/snn_actor.pt")
    
    env = StreetBikeEnv(target_vel=_DEFAULT_TARGET_VEL)
    rng = np.random.default_rng(a.seed)
    
    all_snn = []
    all_pd = []
    all_obs = []
    total_steps = 0
    falls = 0

    print(f"Running {a.episodes} episodes (gust={a.gust} N·m) to compare SNN vs PD...")
    
    for ep in range(a.episodes):
        obs, _ = env.reset(seed=int(rng.integers(0, 2**31)))
        snn.reset()
        done = False
        step = 0
        
        if a.gust > 0:
            env.external_roll_torque = lambda t: a.gust if step < 100 else 0.0
        else:
            env.external_roll_torque = None

        while not done:
            a_pd = pd.act(obs)
            a_snn = snn.act(obs)
            
            all_snn.append(a_snn[0])
            all_pd.append(a_pd[0])
            all_obs.append(obs.copy())
            
            obs, _, te, tr, _ = env.step(a_snn)
            done = te or tr
            step += 1
            total_steps += 1
            
        if te:
            falls += 1

    # Use agreement_metrics with correct signature: (policy_fn, states)
    all_obs_arr = np.array(all_obs)
    snn_actions = np.array(all_snn)
    
    # Create a lambda that returns the pre-computed SNN action for each state
    def snn_policy_fn(obs):
        # Find matching index (simplified: use index from iteration)
        return snn_actions[0]  # placeholder, will use direct computation
    
    # Compute metrics directly from collected data
    pd_actions = np.array([pd_steer(s) for s in all_obs_arr])
    rolls = all_obs_arr[:, 0]
    
    mae = float(np.mean(np.abs(snn_actions - pd_actions)))
    sign_agree = float(np.mean((snn_actions * pd_actions) >= 0))
    
    by_regime = {}
    for regime_name, mask_fn in [
        ("stable (<0.1 rad)", lambda r: np.abs(r) < 0.1),
        ("moderate (0.1-0.3 rad)", lambda r: (np.abs(r) >= 0.1) & (np.abs(r) < 0.3)),
        ("critical (>=0.3 rad)", lambda r: np.abs(r) >= 0.3),
    ]:
        mask = mask_fn(rolls)
        if np.sum(mask) == 0:
            by_regime[regime_name] = {"steer_mae": 0.0, "steer_corr": 0.0, "sign_agreement": 0.0, "samples": 0}
            continue
        s_snn = snn_actions[mask]
        s_pd = pd_actions[mask]
        regime_mae = float(np.mean(np.abs(s_snn - s_pd)))
        if np.std(s_pd) > 1e-6 and np.std(s_snn) > 1e-6:
            corr = float(np.corrcoef(s_pd, s_snn)[0, 1])
        else:
            corr = 1.0 if np.allclose(s_pd, s_snn) else 0.0
        regime_sign_agree = float(np.mean((s_snn * s_pd) >= 0))
        by_regime[regime_name] = {
            "steer_mae": regime_mae,
            "steer_corr": corr,
            "sign_agreement": regime_sign_agree,
            "samples": int(np.sum(mask))
        }
    
    metrics = {"mae": mae, "sign_agreement": sign_agree, "by_regime": by_regime}
    
    print(f"\n{'Regime':<25} | {'Steer MAE':<10} | {'Steer Corr':<10} | {'Sign Agree':<10} | {'Samples'}")
    print("-" * 70)
    for regime, data in by_regime.items():
        print(f"{regime:<25} | {data['steer_mae']:<10.4f} | {data['steer_corr']:<10.4f} | {data['sign_agreement']:<10.2%} | {data['samples']}")
    print("-" * 70)
    print(f"Global MAE: {mae:.4f}, Sign Agreement: {sign_agree:.2%}")
    print(f"Total falls: {falls}/{a.episodes} ({falls/max(1,a.episodes):.0%})")

    from audit import AuditLog
    log = AuditLog("explain_snn_vs_pd", {"episodes": a.episodes, "gust": a.gust, "seed": a.seed})
    log.add_result(results=metrics)
    print("\naudit record:", log.save())

if __name__ == "__main__":
    main()
