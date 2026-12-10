"""Explainability: how closely does a policy (SNN/SAC) reproduce the PD recovery controller, and where do they disagree?

The agreement core is pure NumPy (unit-tested). The CLI wrapper loads the SNN checkpoint written by train_and_eval_snn.py
(models/snn_actor.pt); PyTorch/snnTorch are imported lazily. NOTE: the SNN is distilled from SAC, not from the PD;
this tool measures how far it is from the PD *as a reference*, and SAC can be compared the same way.
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bike_env import StreetBikeEnv
from stl_shield import STLSafetyShield
from audit import AuditLog

KP, KD = 15.0, 20.0
REGIMES = [("|roll| < 0.05", 0.0, 0.05), ("0.05-0.30", 0.05, 0.30), ("> 0.30", 0.30, 9.0)]


def pd_steer(obs):
    return float(np.clip(-(KP * obs[0] + KD * obs[1]) / 10.0, -1.0, 1.0))


def collect_states(n_episodes=10, speed=3.5, seed0=0):
    """States visited by the PD system (the regime where the policy actually has to act)."""
    env, states = StreetBikeEnv(target_vel=speed), []
    for e in range(n_episodes):
        o, _ = env.reset(seed=seed0 + e); done = False
        while not done:
            states.append(o.copy())
            a = np.array([pd_steer(o), np.clip(50 * (speed - o[4]) / 200, -1, 1)], np.float32)
            o, _, te, tr, _ = env.step(a); done = te or tr
    return np.array(states)


def agreement_metrics(policy_fn, states, ref_fn=pd_steer, deadband=0.05):
    """Compare steering of `policy_fn` with the reference over `states`."""
    a = np.array([policy_fn(s) for s in states]); r = np.array([ref_fn(s) for s in states])
    out = {"n_states": len(states), "mae": float(np.mean(np.abs(a - r))),
           "correlation": float(np.corrcoef(a, r)[0, 1]) if a.std() > 1e-9 and r.std() > 1e-9 else float("nan"),
           "sign_agreement": float(np.mean(np.sign(a[np.abs(r) > deadband]) == np.sign(r[np.abs(r) > deadband]))) if np.any(np.abs(r) > deadband) else float("nan"),
           "by_regime": []}
    for name, lo, hi in REGIMES:
        m = (np.abs(states[:, 0]) >= lo) & (np.abs(states[:, 0]) < hi)
        out["by_regime"].append({"regime": name, "n": int(m.sum()), "mae": float(np.mean(np.abs(a[m] - r[m]))) if m.any() else None})
    return out


def snn_policy_fn(checkpoint):
    import torch                                     # lazy import
    from snn_policy import SpikingActor
    net = SpikingActor(obs_dim=5, action_dim=2, hidden_dim=64)
    net.load_state_dict(torch.load(checkpoint, map_location="cpu")); net.eval()
    state = {}
    def f(obs):
        if not state:
            state.update(m1=net.lif1.init_leaky(), m2=net.lif2.init_leaky(), mo=net.lif_out.init_leaky())
        with torch.no_grad():
            val, state["m1"], state["m2"], state["mo"], *_ = net(torch.FloatTensor(obs).unsqueeze(0), state["m1"], state["m2"], state["mo"])
        return float(torch.tanh(val)[0, 0])
    return f


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="models/snn_actor.pt")
    ap.add_argument("--episodes", type=int, default=10)
    a = ap.parse_args()
    if not os.path.exists(a.checkpoint):
        sys.exit(f"No checkpoint at {a.checkpoint}. Train the SNN first (train_and_eval_snn.py now saves it).")
    states = collect_states(a.episodes)
    res = agreement_metrics(snn_policy_fn(a.checkpoint), states)
    log = AuditLog("explain_snn_vs_pd", {"checkpoint": a.checkpoint, "episodes": a.episodes}); log.add_result(**res)
    print(f"SNN vs PD on {res['n_states']} states: MAE={res['mae']:.3f} corr={res['correlation']:.3f} sign agreement={res['sign_agreement']:.1%}")
    for r in res["by_regime"]:
        print(f"  {r['regime']:14s} n={r['n']:6d} MAE={r['mae']}")
    print("audit record:", log.save())
