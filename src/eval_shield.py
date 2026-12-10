"""Evaluate the safety shield with weak stand-in policies at low speed, with Wilson confidence intervals.
Every run writes an audit record (commit, seeds, versions, metrics) and the shield's intervention traces to audit/.

Usage (repo root):  python src/eval_shield.py [--episodes 40] [--speeds 2.5 3.5] [--out audit]"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bike_env import StreetBikeEnv
from stl_shield import STLSafetyShield
from stl_shield_legacy import STLSafetyShield as LegacyShield   # fails loudly if the legacy file is missing
from audit import AuditLog

SEED0 = 1000


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / 2 / n) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return max(0, c - h), min(1, c + h)


def policy(kind, rng):
    def f(o, v):
        drive = np.clip(50 * (v - o[4]) / 200, -1, 1)
        if kind == "zero":
            s = 0.0
        elif kind == "pd_fraco":
            s = np.clip(-(15 * o[0] + 5 * o[1]) / 10, -1, 1)   # repo PD (under-damped)
        else:
            s = rng.uniform(-1, 1)                              # untrained network stand-in
        return np.array([s, drive], np.float32)
    return f


def run(v, kind, shield, n=40, seed0=SEED0):
    env = StreetBikeEnv(target_vel=v)
    rng = np.random.default_rng(0)
    pol = policy(kind, rng)
    falls = iv = steps = 0
    dt = env.model.opt.timestep
    for e in range(n):
        o, _ = env.reset(seed=seed0 + e)
        done, t = False, 0
        while not done:
            a = pol(o, v)
            if shield:
                try:
                    a, i = shield.filter_action(o, a, t=t * dt)
                except TypeError:                               # legacy shield has no `t` argument
                    a, i = shield.filter_action(o, a)
                iv += i
            o, _, te, tr, _ = env.step(a)
            steps += 1; t += 1
            done = te or tr
        falls += te
    return {"falls": int(falls), "n": n, "intervention_rate": iv / steps, "seeds": [seed0, seed0 + n - 1]}


def episodes(v, kind, shield, n=40):          # backwards-compatible helper
    r = run(v, kind, shield, n)
    return r["falls"], r["intervention_rate"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--speeds", type=float, nargs="+", default=[2.5, 3.5])
    ap.add_argument("--out", default="audit")
    args = ap.parse_args()
    log = AuditLog("eval_shield", {"episodes": args.episodes, "speeds": args.speeds, "policies": ["zero", "pd_fraco", "aleatória"]}, args.out)
    shields = [("no shield", lambda: None), ("legacy shield", lambda: LegacyShield(0.6)), ("new shield", lambda: STLSafetyShield())]
    for v in args.speeds:
        for kind in ("zero", "pd_fraco", "aleatória"):
            print(f"\nv={v} m/s | policy: {kind}")
            for name, mk in shields:
                sh = mk()
                r = run(v, kind, sh, args.episodes)
                lo, hi = wilson(r["falls"], r["n"])
                print(f"  {name:14s} falls {r['falls']:2d}/{r['n']} (95% CI {lo:.0%}-{hi:.0%}) | steps with intervention {r['intervention_rate']:.0%}")
                log.add_result(speed=v, policy=kind, shield=name, ci95=[lo, hi], **r)
                if sh is not None and getattr(sh, "events", None):
                    log.write_trace(f"{name.replace(' ', '_')}_{kind}_{v}", sh.events[:2000], total_interventions=len(sh.events))
    print("\naudit record:", log.save())
