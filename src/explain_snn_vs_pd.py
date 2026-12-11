"""R6: Explain SNN vs PD agreement by roll regime.
Measures MAE, Pearson correlation, and sign agreement between SNN and PD actions,
stratified by roll angle magnitude to identify where imitation breaks down.
Usage: python src/explain_snn_vs_pd.py [--episodes 20] [--gust 0.0]
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audit import AuditLog
from bike_env import StreetBikeEnv
from controllers import PDController, load_snn

def get_roll_regime(roll):
    """Categorize roll angle into regimes."""
    r = abs(roll)
    if r < 0.1:
        return "stable (<0.1 rad)"
    elif r < 0.3:
        return "moderate (0.1-0.3 rad)"
    else:
        return "critical (>=0.3 rad)"

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--gust", type=float, default=0.0, help="Fixed gust peak (N·m) to stress the policy")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    # Load controllers
    pd = PDController(3.5)
    snn = load_snn("models/snn_actor.pt")
    
    env = StreetBikeEnv(target_vel=3.5)
    rng = np.random.default_rng(a.seed)
    
    # Metrics storage per regime
    metrics = defaultdict(lambda: {"snn_steer": [], "pd_steer": [], "snn_drive": [], "pd_drive": []})
    total_steps = 0
    falls = 0

    print(f"Running {a.episodes} episodes (gust={a.gust} N·m) to compare SNN vs PD...")
    
    # Reset SNN state before starting
    snn.reset()
    
    for ep in range(a.episodes):
        obs, _ = env.reset(seed=int(rng.integers(0, 2**31)))
        snn.reset()  # Reset membrane potentials per episode
        done = False
        step = 0
        
        # Inject gust if requested
        if a.gust > 0:
            env.external_roll_torque = lambda t: a.gust if step < 100 else 0.0

        while not done:
            roll = obs[0]
            regime = get_roll_regime(roll)
            
            # Get actions
            a_pd = pd.act(obs)
            a_snn = snn.act(obs)
            
            # Record
            metrics[regime]["snn_steer"].append(a_snn[0])
            metrics[regime]["pd_steer"].append(a_pd[0])
            metrics[regime]["snn_drive"].append(a_snn[1])
            metrics[regime]["pd_drive"].append(a_pd[1])
            
            # Step with SNN (to see where it diverges and fails)
            obs, _, te, tr, _ = env.step(a_snn)
            done = te or tr
            step += 1
            total_steps += 1
            
        if te:
            falls += 1

    # Calculate metrics per regime
    results = {"episodes": a.episodes, "gust": a.gust, "total_steps": total_steps, "falls": falls, "regimes": {}}
    
    print(f"\n{'Regime':<25} | {'Steer MAE':<10} | {'Steer Corr':<10} | {'Sign Agree':<10} | {'Samples'}")
    print("-" * 70)
    
    for regime, data in metrics.items():
        snn_s = np.array(data["snn_steer"])
        pd_s = np.array(data["pd_steer"])
        
        mae = np.mean(np.abs(snn_s - pd_s))
        
        # Correlation (handle constant arrays)
        if np.std(pd_s) > 1e-6 and np.std(snn_s) > 1e-6:
            corr = np.corrcoef(pd_s, snn_s)[0, 1]
        else:
            corr = 1.0 if np.allclose(pd_s, snn_s) else 0.0
            
        # Sign agreement (both positive, both negative, or both near zero)
        sign_agree = np.mean((snn_s * pd_s) >= 0)
        
        results["regimes"][regime] = {
            "steer_mae": float(mae),
            "steer_corr": float(corr),
            "sign_agreement": float(sign_agree),
            "samples": len(snn_s)
        }
        
        print(f"{regime:<25} | {mae:<10.4f} | {corr:<10.4f} | {sign_agree:<10.2%} | {len(snn_s)}")

    print("-" * 70)
    print(f"Total falls: {falls}/{a.episodes} ({falls/a.episodes:.0%})")

    # Save audit
    log = AuditLog("explain_snn_vs_pd", {"episodes": a.episodes, "gust": a.gust, "seed": a.seed})
    log.add_result(results=results)
    print("\naudit record:", log.save())

if __name__ == "__main__":
    main()
