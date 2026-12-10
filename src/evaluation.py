"""One evaluation routine for every controller: fixed seeds, optional shield, intervention rate, Wilson CI, audit record."""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bike_env import StreetBikeEnv
from stl_shield import STLSafetyShield


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / 2 / n) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return max(0.0, c - h), min(1.0, c + h)


def evaluate(ctrl, speed, seeds, use_shield=False, shield_kwargs=None):
    env = StreetBikeEnv(target_vel=speed)
    shield = STLSafetyShield(**(shield_kwargs or {})) if use_shield else None
    dt = env.model.opt.timestep
    falls = steps = interventions = 0
    rewards, track, lat, spikes = [], [], [], 0.0
    for sd in seeds:
        obs, _ = env.reset(seed=sd); ctrl.reset()
        done, ep_r, t = False, 0.0, 0
        while not done:
            t0 = time.perf_counter()
            a = ctrl.act(obs)
            lat.append((time.perf_counter() - t0) * 1000); spikes += ctrl.spikes
            if shield:
                a, iv = shield.filter_action(obs, a, t=t * dt); interventions += int(iv)
            obs, r, te, tr, _ = env.step(a)
            ep_r += r; track.append(abs(speed - obs[4])); steps += 1; t += 1
            done = te or tr
        falls += int(te); rewards.append(ep_r)
    n = len(seeds); lo, hi = wilson(falls, n)
    return {"controller": ctrl.name, "shield": use_shield, "speed": speed, "episodes": n, "seeds": [seeds[0], seeds[-1]],
            "falls": falls, "fall_rate": falls / n, "fall_ci95": [lo, hi], "mean_reward": float(np.mean(rewards)),
            "track_err_mps": float(np.mean(track)), "intervention_rate": interventions / steps if use_shield else 0.0,
            "latency_ms": float(np.mean(lat)), "spikes_per_step": spikes / steps, "events": shield.events if shield else []}


def fmt(r):
    s = f"{r['controller']:4s} shield={'ON ' if r['shield'] else 'OFF'} falls {r['falls']:2d}/{r['episodes']} (95% CI {r['fall_ci95'][0]:.0%}-{r['fall_ci95'][1]:.0%})"
    s += f" | reward {r['mean_reward']:9.1f} | speed err {r['track_err_mps']:.2f} m/s | interventions {r['intervention_rate']:.0%}"
    return s + (f" | {r['spikes_per_step']:.1f} spikes/step" if r["spikes_per_step"] else "")


def log_results(log, results):
    for r in results:
        ev = r.pop("events")
        log.add_result(**r)
        if ev:
            log.write_trace(f"{r['controller']}_shield_{r['speed']}", ev[:2000], total_interventions=len(ev))
