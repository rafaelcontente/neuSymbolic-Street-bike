"""Adversarial falsification of the STL shield via evolutionary search.
Searches over (mass_scale, mu, speed, init_roll, gust_peak, gust_duration, gust_start, n_gusts)
to find counterexamples where the shield fails.

Usage (repo root):
  python src/falsify.py [--budget 300] [--vmin 3.5] [--vmax 4.5] [--mumin 0.7] [--gust 80]
                        [--shield-only] [--seed 1] [--policies zero pd_weak random snn sac]
                        [--replay audit/counterexamples/<file>.json]
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audit import AuditLog, run_metadata
from bike_env import StreetBikeEnv
from stl_shield import STLSafetyShield

# ---------------------------------------------------------------------------
# Supported envelope (can be monkeypatched by tests)
# ---------------------------------------------------------------------------
ENVELOPE = {
    "mass_scale": (0.75, 1.15),
    "mu": (0.7, 1.1),
    "speed": (3.5, 4.5),
    "init_roll": (-0.05, 0.05),
    "gust_peak": (0.0, 80.0),
    "gust_dur": (0.05, 0.5),
    "gust_start": (0.0, 4.5),
    "n_gusts": (0, 3),
}

# ---------------------------------------------------------------------------
# Controller cache (loaded once, shared across simulations)
# ---------------------------------------------------------------------------
_CTRL = {}


def learned_controller(kind, snn_path='models/snn_actor.pt'):
    """'snn' -> models/snn_actor.pt, 'sac' -> models/sac_street_bike.zip, 'mlp' -> snn_path (loaded once)."""
    if kind not in _CTRL:
        from controllers import SACController, load_snn
        if kind == 'snn':
            _CTRL[kind] = load_snn(snn_path)
        elif kind == 'mlp':
            import torch
            import torch.nn as nn
            class _MLP(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.net = nn.Sequential(
                        nn.Linear(5, 64),
                        nn.ReLU(),
                        nn.Linear(64, 64),
                        nn.ReLU(),
                        nn.Linear(64, 2),
                        nn.Tanh()
                    )
                def forward(self, x):
                    return self.net(x)
            class MLPWrapper:
                def __init__(self, path):
                    self.model = _MLP()
                    self.model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
                    self.model.eval()
                def act(self, obs):
                    with torch.no_grad():
                        obs_t = torch.FloatTensor(obs).unsqueeze(0)
                        action = self.model(obs_t).squeeze(0).numpy()
                    return action.astype(np.float32)
                def reset(self):
                    pass
            _CTRL[kind] = MLPWrapper(snn_path)
        else:
            from stable_baselines3 import SAC
            _CTRL[kind] = SACController(SAC.load('models/sac_street_bike'))
    return _CTRL[kind]


# ---------------------------------------------------------------------------
# Stand-in policies (no learned weights needed)
# ---------------------------------------------------------------------------
def standin_action(kind, o, rng=None):
    """Return a 2-D action for a stand-in policy."""
    if rng is None:
        rng = np.random.default_rng()
    if kind == 'zero':
        return np.array([0.0, 0.0], dtype=np.float32)
    if kind == 'pd_weak':
        steer = np.clip(-(15.0 * o[0] + 5.0 * o[1]) / 10.0, -1.0, 1.0)
        drive = np.clip(50.0 * (3.5 - o[4]) / 200.0, -1.0, 1.0)
        return np.array([steer, drive], dtype=np.float32)
    if kind == 'pd':
        steer = np.clip(-(15.0 * o[0] + 20.0 * o[1]) / 10.0, -1.0, 1.0)
        drive = np.clip(50.0 * (3.5 - o[4]) / 200.0, -1.0, 1.0)
        return np.array([steer, drive], dtype=np.float32)
    if kind == 'random':
        return np.array([rng.uniform(-1, 1), rng.uniform(-1, 1)], dtype=np.float32)
    raise ValueError(f'unknown stand-in policy: {kind}')


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
DIM = 13   # mass_scale, mu, speed, init_roll, gust_peak, gust_dur, gust_start, n_gusts, + 5 reserved


def decode(x, vmin=3.5, vmax=4.5, mumin=0.7, mumax=1.1, gust_max=80.0):
    """Decode a unit-cube point into environment parameters using ENVELOPE, respecting CLI bounds."""
    mass_scale = ENVELOPE["mass_scale"][0] + x[0] * (ENVELOPE["mass_scale"][1] - ENVELOPE["mass_scale"][0])
    mu = mumin + x[1] * (mumax - mumin)
    speed = vmin + x[2] * (vmax - vmin)
    init_roll = ENVELOPE["init_roll"][0] + x[3] * (ENVELOPE["init_roll"][1] - ENVELOPE["init_roll"][0])
    gust_peak = x[4] * gust_max  # 0 to gust_max
    gust_dur = ENVELOPE["gust_dur"][0] + x[5] * (ENVELOPE["gust_dur"][1] - ENVELOPE["gust_dur"][0])
    gust_start = ENVELOPE["gust_start"][0] + x[6] * (ENVELOPE["gust_start"][1] - ENVELOPE["gust_start"][0])
    n_gusts = int(round(ENVELOPE["n_gusts"][0] + x[7] * (ENVELOPE["n_gusts"][1] - ENVELOPE["n_gusts"][0])))
    return dict(mass_scale=mass_scale, mu=mu, speed=speed, init_roll=init_roll,
                gust_peak=gust_peak, gust_dur=gust_dur, gust_start=gust_start, n_gusts=n_gusts)


def simulate(params, policy_kind, use_shield, hold=0.3, margin=0.75, vmin=3.5, vmax=4.5, mumin=0.7, mumax=1.1, gust_max=80.0, rng=None, gust_signs=None, env_seed=None, random_seed=None, snn_path='models/snn_actor.pt'):
    """Run one episode; return (min_margin, fell, n_interventions, n_steps)."""
    env = StreetBikeEnv(target_vel=params['speed'])
    shield = STLSafetyShield(margin=margin, hold=hold) if use_shield else None
    dt = env.model.opt.timestep

    # Learned controller (loaded once, reset per episode)
    ctrl = learned_controller(policy_kind, snn_path) if policy_kind in ('snn', 'sac', 'mlp') else None
    if ctrl:
        ctrl.reset()

    # Use provided seeds for exact replay, otherwise draw from rng
    if env_seed is None:
        env_seed = int(rng.integers(0, 2**31)) if rng else 42
    
    # Dedicated RNG for random policy to ensure exact replay independent of search sequence
    action_rng = np.random.default_rng(random_seed) if random_seed is not None else rng
    
    obs, _ = env.reset(seed=env_seed,
                       options={'mass_scale': params['mass_scale'],
                                'mu': params['mu'],
                                'init_roll': params['init_roll']})

    # Pre-calculate gust signs (one per pulse), or use provided ones for exact replay
    if gust_signs is None:
        gust_signs = [1.0 if rng.random() > 0.5 else -1.0 for _ in range(params['n_gusts'])]

    min_margin = 9.9
    fell = False
    n_int = 0
    t = 0
    max_steps = 1000

    while t < max_steps:
        # Compute action
        if ctrl is not None:
            a = ctrl.act(obs)
        else:
            a = standin_action(policy_kind, obs, rng=action_rng)

        # Shield filter
        if shield is not None:
            a, iv = shield.filter_action(obs, a, t=t * dt)
            if iv:
                n_int += 1

        # Gust injection (sign drawn once per pulse)
        if params['n_gusts'] > 0:
            for g in range(params['n_gusts']):
                g_start = int((params['gust_start'] + g * 0.5) / dt)
                g_end = g_start + int(params['gust_dur'] / dt)
                if g_start <= t < g_end:
                    env.external_roll_torque = lambda _t, _p=params['gust_peak'], _s=gust_signs[g]: _s * _p
                    break
            else:
                env.external_roll_torque = None
        else:
            env.external_roll_torque = None

        obs, _, te, tr, _ = env.step(a)
        t += 1

        # Track margin (always, not just with shield)
        roll = obs[0]
        roll_rate = obs[1]
        predicted = abs(roll + 0.2 * roll_rate)
        m = margin - predicted
        if m < min_margin:
            min_margin = m

        if te or tr:
            fell = te
            break

    return min_margin, bool(fell), n_int, t


# ---------------------------------------------------------------------------
# Evolutionary search
# ---------------------------------------------------------------------------
def search(policy_kind, use_shield, budget=300, seed=1, archive_dir=None,
           vmin=3.5, vmax=4.5, mumin=0.7, mumax=1.1, gust_max=80.0, hold=0.3, snn_path='models/snn_actor.pt'):
    rng = np.random.default_rng(seed)
    best_x, best_m, evals, found = None, 9.9, 0, []
    total_int = [0, 0]   # [total_interventions, total_steps]

    def evaluate(x):
        nonlocal best_x, best_m, evals, total_int
        p = decode(x, vmin=vmin, vmax=vmax, mumin=mumin, mumax=mumax, gust_max=gust_max)
        
        # Draw seeds explicitly to guarantee exact replay, decoupled from search RNG sequence
        current_env_seed = int(rng.integers(0, 2**31))
        current_random_seed = int(rng.integers(0, 2**31)) if policy_kind == 'random' else None
        current_gust_signs = [1.0 if rng.random() > 0.5 else -1.0 for _ in range(p['n_gusts'])]
        
        m, fell, nint, nsteps = simulate(p, policy_kind, use_shield, hold=hold,
                                         vmin=vmin, vmax=vmax, mumin=mumin, mumax=mumax, gust_max=gust_max, 
                                         rng=rng, gust_signs=current_gust_signs, 
                                         env_seed=current_env_seed, random_seed=current_random_seed,
                                         snn_path=snn_path)
        evals += 1
        total_int[0] += nint
        total_int[1] += nsteps
        if m < best_m:
            best_m, best_x = m, x.copy()
        if fell:
            found.append({'params': p, 'min_margin': m, 'eval': evals})
            if archive_dir:
                os.makedirs(archive_dir, exist_ok=True)
                shield_tag = "on" if use_shield else "off"
                fname = os.path.join(archive_dir, f"ce_{policy_kind}_{shield_tag}_eval{evals}.json")
                with open(fname, 'w') as f:
                    json.dump({'params': {k: float(v) if isinstance(v, (float, int)) else v for k, v in p.items()},
                               'min_margin': float(m), 'eval': int(evals),
                               'policy': policy_kind, 'shield': bool(use_shield),
                               'env_seed': current_env_seed,
                               'random_seed': current_random_seed,
                               'gust_signs': current_gust_signs}, f)

    for _ in range(budget):
        x = rng.random(DIM)
        evaluate(x)
        # Local mutation around best
        if best_x is not None:
            x2 = best_x + rng.normal(0, 0.1, DIM)
            x2 = np.clip(x2, 0, 1)
            evaluate(x2)

    # Ensure all numpy types are converted to native Python types
    worst = decode(best_x, vmin=vmin, vmax=vmax, mumin=mumin, mumax=mumax, gust_max=gust_max) if best_x is not None else None
    if worst:
        worst = {k: float(v) if isinstance(v, (float, int)) else int(v) if isinstance(v, (int,)) else v for k, v in worst.items()}
    
    return {'policy': policy_kind, 'shield': bool(use_shield), 'budget': int(budget), 'seed': int(seed),
            'evaluations': int(evals), 'falls_found': int(len(found)), 'min_margin_rad': float(best_m),
            'worst_params': worst,
            'intervention_rate': float(total_int[0]) / max(1, int(total_int[1])),
            'counterexamples': found}


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------
def replay(path, hold=0.3):
    """Replay a counterexample JSON. Uses explicit seeds for bit-exact reproduction."""
    with open(path) as f:
        rec = json.load(f)
    p = rec['params']
    kind = rec.get('policy', 'zero')
    use_shield = rec.get('shield', True)
    env_seed = rec.get('env_seed', 42)
    random_seed = rec.get('random_seed', None)
    gust_signs = rec.get('gust_signs', None)
    
    # No need to reconstruct the search rng; we use the explicit seeds for exact replay
    m, fell, nint, nsteps = simulate(p, kind, use_shield, hold=hold, 
                                     env_seed=env_seed, random_seed=random_seed, gust_signs=gust_signs)
    print(f"replay {os.path.basename(path)}: policy={kind} shield={'ON' if use_shield else 'OFF'} "
          f"margin={m:+.3f} fell={fell} interventions={nint}/{nsteps}")
    return m, fell, nint, nsteps


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=300)
    ap.add_argument("--vmin", type=float, default=3.5)
    ap.add_argument("--vmax", type=float, default=4.5)
    ap.add_argument("--mumin", type=float, default=0.7)
    ap.add_argument("--mumax", type=float, default=1.1)
    ap.add_argument("--gust", type=float, default=80.0, help="maximum gust peak (N·m)")
    ap.add_argument("--shield-only", action="store_true", help="only run with shield enabled")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--policies", nargs="+", default=["zero", "pd_weak", "random"],
                    help="policies to falsify (stand-in or learned: snn, sac)")
    ap.add_argument("--replay", default=None, help="replay a counterexample JSON")
    ap.add_argument("--archive", default="audit/counterexamples")
    ap.add_argument("--snn-path", type=str, default="models/snn_actor.pt", help="Path to SNN checkpoint")
    a = ap.parse_args(argv)

    if a.replay:
        replay(a.replay)
        return

    log = AuditLog("falsify", {"budget": a.budget, "seed": a.seed, "policies": a.policies,
                               "vmin": a.vmin, "vmax": a.vmax, "mumin": a.mumin, "mumax": a.mumax,
                               "gust_max": a.gust, "shield_only": a.shield_only})
    results = []
    for kind in a.policies:
        for shield in ([True] if a.shield_only else [False, True]):
            r = search(kind, shield, budget=a.budget, seed=a.seed, archive_dir=a.archive,
                       vmin=a.vmin, vmax=a.vmax, mumin=a.mumin, mumax=a.mumax, gust_max=a.gust, snn_path=a.snn_path)
            results.append(r)
            shield_tag = 'ON ' if shield else 'OFF'
            print(f"{kind:10s} shield={shield_tag}  evals={r['evaluations']:4d}  "
                  f"falls found={r['falls_found']:3d}  min margin={r['min_margin_rad']:+.3f} rad  "
                  f"intervention rate {r['intervention_rate']:.0%}")
    log.add_result(results=results)
    print("audit record:", log.save())


if __name__ == "__main__":
    main()
