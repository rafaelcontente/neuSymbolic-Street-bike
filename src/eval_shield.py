"""Avalia o escudo com políticas fracas a baixa velocidade, com IC de Wilson.
Uso (raiz do repo):  python src/eval_shield.py"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bike_env import StreetBikeEnv
from stl_shield import STLSafetyShield
try:
    from stl_shield_legacy import STLSafetyShield as Legacy   # guarda o escudo antigo com este nome
except Exception:
    Legacy = None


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
            s = np.clip(-(15 * o[0] + 5 * o[1]) / 10, -1, 1)   # PD do repo (pouco amortecido)
        else:
            s = rng.uniform(-1, 1)                              # rede não treinada
        return np.array([s, drive], np.float32)
    return f


def episodes(v, kind, shield, n=40):
    env = StreetBikeEnv(target_vel=v)
    rng = np.random.default_rng(0)
    pol = policy(kind, rng)
    falls = iv = steps = 0
    for e in range(n):
        o, _ = env.reset(seed=1000 + e)
        done = False
        while not done:
            a = pol(o, v)
            if shield:
                a, i = shield.filter_action(o, a)
                iv += i
            o, _, te, tr, _ = env.step(a)
            steps += 1
            done = te or tr
        falls += te
    return falls, iv / steps


if __name__ == "__main__":
    shields = [("sem escudo", lambda: None),
               ("escudo ANTIGO", (lambda: Legacy(0.6)) if Legacy else None),
               ("escudo NOVO (override PD precoce)", lambda: STLSafetyShield())]
    for v in (2.5, 3.5):
        for kind in ("zero", "pd_fraco", "aleatória"):
            print(f"\nv={v} m/s | política: {kind}")
            for name, mk in shields:
                if mk is None:
                    continue
                k, r = episodes(v, kind, mk())
                lo, hi = wilson(k, 40)
                print(f"  {name:36s} quedas {k:2d}/40 (IC95% {lo:.0%}-{hi:.0%}) | passos com intervenção {r:.0%}")