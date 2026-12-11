"""Automated falsification of the safety property  G(|roll| < 0.8 rad)  for  policy + shield  inside an explicit operating envelope.

Search = random sampling followed by a (1+lambda) evolution strategy that minimises the safety margin
min_t(0.8 - |roll|). Every counterexample (a fall) is archived as JSON with everything needed to replay it:
    python src/falsify.py                      # search
    python src/falsify.py --replay audit/counterexamples/<file>.json

The envelope is a design assumption, not a measurement; see docs/MODEL_CARD.md.
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bike_env import StreetBikeEnv
from stl_shield import STLSafetyShield
from audit import run_metadata, ROOT

ENVELOPE = {"mass_scale": (0.75, 1.15), "mu": (0.5, 1.1), "speed": (2.5, 4.5), "init_roll": (-0.05, 0.05),
            "gust_peak_nm": 120.0, "gust_duration_s": (0.05, 0.5), "gust_start_s": (0.0, 4.5), "n_gusts": 3}
DIM = 4 + 3 * ENVELOPE["n_gusts"]
MAX_ROLL = 0.8


def lerp(u, lo, hi):
    return lo + float(np.clip(u, 0, 1)) * (hi - lo)


def decode(x):
    E = ENVELOPE
    p = {"mass_scale": lerp(x[0], *E["mass_scale"]), "mu": lerp(x[1], *E["mu"]), "speed": lerp(x[2], *E["speed"]),
         "init_roll": lerp(x[3], *E["init_roll"]), "gusts": []}
    for g in range(E["n_gusts"]):
        t, d, a = x[4 + 3 * g: 7 + 3 * g]
        p["gusts"].append({"start_s": lerp(t, *E["gust_start_s"]), "duration_s": lerp(d, *E["gust_duration_s"]),
                           "torque_nm": lerp(a, -E["gust_peak_nm"], E["gust_peak_nm"])})
    return p


def simulate(p, policy_kind, use_shield, rng_seed=0, hold=0.3):
    env = StreetBikeEnv(target_vel=p["speed"])
    peak = ENVELOPE["gust_peak_nm"]
    env.external_roll_torque = lambda t: float(np.clip(sum(g["torque_nm"] for g in p["gusts"] if g["start_s"] <= t < g["start_s"] + g["duration_s"]), -peak, peak))
    o, _ = env.reset(seed=0, options={"mass_scale": p["mass_scale"], "mu": p["mu"], "init_roll": p["init_roll"]})
    shield = STLSafetyShield(hold=hold) if use_shield else None
    rng = np.random.default_rng(rng_seed)
    margin, fell, done, t = MAX_ROLL, False, False, 0
    while not done:
        drive = np.clip(50 * (p["speed"] - o[4]) / 200, -1, 1)
        steer = {"zero": 0.0, "pd_fraco": np.clip(-(15 * o[0] + 5 * o[1]) / 10, -1, 1)}.get(policy_kind, None)
        if steer is None:
            steer = rng.uniform(-1, 1)
        a = np.array([steer, drive], np.float32)
        if shield:
            a, _ = shield.filter_action(o, a, t=t * env.model.opt.timestep)
        o, _, te, tr, _ = env.step(a)
        margin = min(margin, MAX_ROLL - abs(float(o[0])))
        fell, done, t = fell or te, te or tr, t + 1
    return margin, bool(fell), (len(shield.events) if shield else 0)


def search(policy_kind, use_shield, budget, seed, archive_dir, hold=0.3):
    rng = np.random.default_rng(seed)
    best_x, best_m, evals, found, total_int = None, 9.9, 0, [], 0
    def evaluate(x):
        nonlocal best_x, best_m, evals, total_int
        p = decode(x); m, fell, nint = simulate(p, policy_kind, use_shield, hold=hold); evals += 1; total_int += nint
        if m < best_m: best_x, best_m = x.copy(), m
        if fell: found.append({"params": p, "margin": m, "interventions": nint})
        return m
    for _ in range(budget // 2):
        evaluate(rng.random(DIM))
    sigma = 0.25
    while evals < budget:
        cand = np.clip(best_x + rng.normal(0, sigma, DIM), 0, 1)
        before = best_m
        evaluate(cand)
        sigma = max(0.03, sigma * (0.95 if best_m < before else 1.01))
    paths = []
    os.makedirs(archive_dir, exist_ok=True)
    for i, c in enumerate(found[:20]):
        rec = {"policy": policy_kind, "shield": use_shield, "hold_s": hold, "rng_seed": 0, "envelope": ENVELOPE, **c, "metadata": run_metadata()}
        path = os.path.join(archive_dir, f"cex_{policy_kind}_{'shield' if use_shield else 'noshield'}_{i:02d}.json")
        with open(path, "w") as fh:
            json.dump(rec, fh, indent=2)
        paths.append(path)
    return {"policy": policy_kind, "shield": use_shield, "evaluations": evals, "falls_found": len(found),
            "min_margin_rad": best_m, "total_interventions": total_int, "worst_params": decode(best_x), "archived": paths}


def replay(path):
    with open(path) as fh:
        rec = json.load(fh)
    m, fell, n = simulate(rec["params"], rec["policy"], rec["shield"], rec.get("rng_seed", 0), rec.get("hold_s", 0.3))
    print(f"replay {os.path.basename(path)}: fell={fell} margin={m:+.3f} rad interventions={n} (recorded margin {rec['margin']:+.3f})")
    return fell


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=200, help="simulations per (policy, shield) configuration")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="audit")
    ap.add_argument("--vmin", type=float, default=None, help="override the lower speed bound of the envelope (m/s)")
    ap.add_argument("--mumin", type=float, default=None, help="override the lower friction bound of the envelope")
    ap.add_argument("--gust", type=float, default=None, help="override the peak gust torque (N·m)")
    ap.add_argument("--shield-only", action="store_true", help="skip the shield-OFF baseline runs")
    ap.add_argument("--hold", type=float, default=0.3, help="shield hysteresis: seconds to stay in recovery after a trigger")
    ap.add_argument("--replay")
    a = ap.parse_args()
    if a.vmin is not None:
        ENVELOPE["speed"] = (a.vmin, ENVELOPE["speed"][1])
    if a.mumin is not None:
        ENVELOPE["mu"] = (a.mumin, ENVELOPE["mu"][1])
    if a.gust is not None:
        ENVELOPE["gust_peak_nm"] = a.gust
    if a.replay:
        sys.exit(0 if replay(a.replay) else 1)
    out = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
    results = []
    for kind in ("zero", "pd_fraco", "aleatória"):
        for shield in ((True,) if a.shield_only else (False, True)):
            r = search(kind, shield, a.budget, a.seed, os.path.join(out, "counterexamples"), a.hold)
            results.append(r)
            print(f"{kind:10s} shield={'ON ' if shield else 'OFF'} evals={r['evaluations']} falls found={r['falls_found']:3d} min margin={r['min_margin_rad']:+.3f} rad interventions={r['total_interventions']}")
    rec = {"name": "falsify", "metadata": run_metadata(), "envelope": ENVELOPE, "budget": a.budget, "seed": a.seed, "results": results}
    path = os.path.join(out, f"falsify_{time.strftime('%Y%m%d-%H%M%S')}.json")
    with open(path, "w") as fh:
        json.dump(rec, fh, indent=2, default=float)
    print("audit record:", path)
