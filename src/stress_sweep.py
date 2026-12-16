import argparse, itertools, json, os, sys, time
from collections import deque
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

GUST_START, GUST_DUR = 1.0, 0.3
SEED_BASE = 50000
_cache = {}

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / 2 / n) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return max(0.0, c - h), min(1.0, c + h)

def make_controller(name, speed, args):
    key = (name, speed, args.snn_path, args.mlp_path, args.sac_path)
    if key in _cache:
        return _cache[key]
    from controllers import PDController, SACController, load_snn
    if name == "pd":
        c = PDController(speed)
    elif name == "sac":
        from stable_baselines3 import SAC
        c = SACController(SAC.load(args.sac_path, device="cpu"))
    elif name == "snn":
        c = load_snn(args.snn_path)
    elif name == "mlp":
        import torch
        from mlp_controller import MLPController
        c = MLPController(); c.net.load_state_dict(torch.load(args.mlp_path, map_location="cpu")); c.net.eval()
        c.name, c.spikes = "MLP", 0.0
    elif name == "zero":
        class Z:
            name, spikes = "ZERO", 0.0
            def reset(self): pass
            def act(self, obs): return np.zeros(2, dtype=np.float32)
        c = Z()
    else:
        raise SystemExit(f"unknown controller: {name}")
    _cache[key] = c
    return c

def run_cell(cell):
    from bike_env import StreetBikeEnv
    from stl_shield import STLSafetyShield
    a = cell["args"]
    ctrl = make_controller(cell["controller"], cell["speed"], argparse.Namespace(**a))
    env = StreetBikeEnv(target_vel=cell["speed"])
    dt = env.model.opt.timestep
    shield = STLSafetyShield() if cell["shield"] else None
    falls = steps = interv = 0
    max_roll, t_fall = [], []
    for i in range(cell["episodes"]):
        seed = SEED_BASE + i
        rng = np.random.default_rng(seed)
        sign = 1.0 if i % 2 == 0 else -1.0
        peak = cell["gust"]
        env.external_roll_torque = (lambda t, p=peak, s=sign: s * p if GUST_START <= t < GUST_START + GUST_DUR else 0.0)
        obs, _ = env.reset(seed=seed, options={"mu": cell["mu"], "mass_scale": cell["mass"]})
        ctrl.reset()
        q = deque([np.zeros(2, dtype=np.float32)] * cell["delay"])
        done, t, mr, fell = False, 0, 0.0, False
        while not done:
            o = np.array(obs, dtype=np.float32)
            if cell["noise"] > 0:
                o[0] += rng.normal(0, cell["noise"]); o[1] += rng.normal(0, 5 * cell["noise"])
            act = ctrl.act(o)
            if shield:
                act, iv = shield.filter_action(o, act, t=t * dt); interv += int(iv)
            if cell["delay"] > 0:
                q.append(act); act = q.popleft()
            obs, _, te, tr, _ = env.step(act)
            mr = max(mr, abs(float(obs[0]))); steps += 1; t += 1
            done = te or tr; fell = te
        falls += int(fell); max_roll.append(mr)
        if fell: t_fall.append(t * dt)
    n = cell["episodes"]; lo, hi = wilson(falls, n)
    out = {k: v for k, v in cell.items() if k != "args"}
    out.update(falls=falls, fall_rate=falls / n, ci95=[lo, hi],
               intervention_rate=(interv / steps if cell["shield"] else 0.0),
               mean_max_roll=float(np.mean(max_roll)), mean_time_to_fall=(float(np.mean(t_fall)) if t_fall else None))
    return out

def cell_key(c):
    return (c["controller"], c["shield"], c["speed"], c["gust"], c["noise"], c["delay"], c["mu"], c["mass"])

def cmd_run(a):
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line); done.add(cell_key(r))
    shields = {"off": [False], "on": [True], "both": [False, True]}[a.shield]
    base = dict(snn_path=a.snn_path, mlp_path=a.mlp_path, sac_path=a.sac_path)
    cells = []
    for ctl, sh, v, g, nz, dl, mu, ms in itertools.product(a.controllers, shields, a.speeds, a.gusts, a.noise, a.delay, a.mu, a.mass):
        c = dict(controller=ctl, shield=sh, speed=v, gust=g, noise=nz, delay=dl, mu=mu, mass=ms, episodes=a.episodes)
        if cell_key(c) not in done:
            cells.append(dict(c, args=base))
    print(f"{len(cells)} cells to run ({len(done)} already done), {a.episodes} episodes each", flush=True)
    t0 = time.time()
    f = open(a.out, "a")
    def save(r, i):
        f.write(json.dumps(r) + "\n"); f.flush()
        el = time.time() - t0
        print(f"[{i}/{len(cells)}] {r['controller']:4s} shield={'ON ' if r['shield'] else 'OFF'} v={r['speed']} gust={r['gust']} "
              f"noise={r['noise']} delay={r['delay']} -> falls {r['falls']}/{r['episodes']} | eta {el/i*(len(cells)-i)/60:.1f} min", flush=True)
    if a.workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(a.workers) as p:
            for i, r in enumerate(p.imap_unordered(run_cell, cells), 1): save(r, i)
    else:
        for i, c in enumerate(cells, 1): save(run_cell(c), i)
    f.close()

def cmd_report(a):
    if not os.path.exists(a.out):
        print(f"File not found: {a.out}"); return
    rows = [json.loads(l) for l in open(a.out) if l.strip()]
    print(f"{len(rows)} cells in {a.out}\n")
    if len(rows) == 0:
        print("No data to report."); return
    groups = {}
    for r in rows:
        groups.setdefault((r["controller"], r["shield"], r["speed"], r["noise"], r["delay"], r["mu"], r["mass"]), []).append(r)
    print("LIMIT TABLE: highest gust (N.m) with fall rate <= %.0f%%, per condition (None = fails even at the lowest gust tested)\n" % (a.threshold * 100))
    print(f"{'ctrl':5s} {'shield':6s} {'v':>4s} {'noise':>6s} {'delay':>5s} {'mu':>4s} {'mass':>5s} | limit | worst cell")
    for k, rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        rs.sort(key=lambda r: r["gust"])
        lim = None
        for r in rs:
            if r["fall_rate"] <= a.threshold: lim = r["gust"]
            else: break
        w = max(rs, key=lambda r: r["fall_rate"])
        print(f"{k[0]:5s} {'ON' if k[1] else 'OFF':6s} {k[2]:4.1f} {k[3]:6.3f} {k[4]:5d} {k[5]:4.2f} {k[6]:5.2f} | {str(lim):5s} | gust {w['gust']}: {w['falls']}/{w['episodes']} falls")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except ImportError:
        print("\n(install matplotlib to also get heatmaps: pip install matplotlib)"); return
    combos = sorted({(r["controller"], r["shield"]) for r in rows})
    fig, axs = plt.subplots(1, len(combos), figsize=(4.2 * len(combos), 3.8), squeeze=False)
    for ax, (ctl, sh) in zip(axs[0], combos):
        sub = [r for r in rows if r["controller"] == ctl and r["shield"] == sh]
        vs = sorted({r["speed"] for r in sub}); gs = sorted({r["gust"] for r in sub})
        M = np.full((len(vs), len(gs)), np.nan)
        for i, v in enumerate(vs):
            for j, g in enumerate(gs):
                x = [r["fall_rate"] for r in sub if r["speed"] == v and r["gust"] == g]
                if x: M[i, j] = np.mean(x)
        im = ax.imshow(M, vmin=0, vmax=1, cmap="RdYlGn_r", origin="lower", aspect="auto")
        ax.set_xticks(range(len(gs))); ax.set_xticklabels([f"{g:g}" for g in gs]); ax.set_yticks(range(len(vs))); ax.set_yticklabels([f"{v:g}" for v in vs])
        ax.set_xlabel("gust peak (N.m)"); ax.set_ylabel("speed (m/s)"); ax.set_title(f"{ctl.upper()} shield {'ON' if sh else 'OFF'}")
        for i in range(len(vs)):
            for j in range(len(gs)):
                if not np.isnan(M[i, j]): ax.text(j, i, f"{M[i, j]:.0%}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=axs.ravel().tolist(), label="fall rate"); png = os.path.splitext(a.out)[0] + "_heatmap.png"
    fig.savefig(png, dpi=150, bbox_inches="tight"); print("\nheatmap:", png)

def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--controllers", nargs="+", default=["pd"], help="pd sac snn mlp zero")
    r.add_argument("--shield", choices=["off", "on", "both"], default="both")
    r.add_argument("--speeds", nargs="+", type=float, default=[2.5, 3.5, 4.5])
    r.add_argument("--gusts", nargs="+", type=float, default=[0, 20, 40, 60, 80, 100])
    r.add_argument("--noise", nargs="+", type=float, default=[0.0])
    r.add_argument("--delay", nargs="+", type=int, default=[0])
    r.add_argument("--mu", nargs="+", type=float, default=[0.9])
    r.add_argument("--mass", nargs="+", type=float, default=[1.0])
    r.add_argument("--episodes", type=int, default=20)
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--out", default="audit/stress/run.jsonl")
    r.add_argument("--snn-path", default="models/snn_actor.pt"); r.add_argument("--mlp-path", default="models/mlp_baseline.pt")
    r.add_argument("--sac-path", default="models/sac_street_bike.zip")
    p = sp.add_parser("report"); p.add_argument("--out", required=True); p.add_argument("--threshold", type=float, default=0.05)
    a = ap.parse_args()
    cmd_run(a) if a.cmd == "run" else cmd_report(a)

if __name__ == "__main__":
    main()
