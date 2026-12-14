"""Distil a teacher (PD or SAC) into the spiking actor by behaviour cloning (DAgger), save the checkpoint and evaluate it.
Usage (repo root):
  python src/train_and_eval_snn.py [--teacher pd|sac] [--speed 3.5] [--episodes 60] [--seed 0] [--rounds 4] [--fit-steps 300] [--num-seeds 5]
Round 0 trains on teacher rollouts (+noise); later rounds execute the student and label with the teacher. After each round the student is
checked WITHOUT shield on validation seeds and the best round is kept.
The default teacher is the PD: an untrained SAC is a bad teacher."""
import argparse, copy, os, sys
import numpy as np
import torch
import json
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from audit import AuditLog
from bike_env import StreetBikeEnv
from controllers import DEFAULT_SPEED, PDController, SACController, SNNController
from evaluation import evaluate, fmt, log_results
from snn_policy import SpikingActor


def setup_adversarial_gusts(env, max_steps, rng, dt=0.005):
    """2. Setup 0-3 adversarial gust pulses per episode (0.05-0.5s, 0-80 N·m, random sign)."""
    gust_schedule = np.zeros(max_steps)
    num_pulses = rng.integers(0, 4)  # 0 to 3 pulses
    for _ in range(num_pulses):
        start = rng.integers(0, max(1, max_steps - 100))
        duration = rng.integers(int(0.05 / dt), int(0.5 / dt) + 1)
        peak = rng.uniform(0.0, 80.0)
        sign = 1.0 if rng.random() > 0.5 else -1.0
        end_idx = min(max_steps, start + duration)
        gust_schedule[start:end_idx] = sign * peak
    
    env.external_roll_torque = lambda t: gust_schedule[int(t / dt)] if int(t / dt) < max_steps else 0.0


def rollout(env, teacher, student, use_student, noise, rng, seed, max_steps=None):
    """One episode; returns (observations, teacher actions). Executed action = student's (DAgger) or teacher + noise."""
    if max_steps is None:
        max_steps = getattr(env, "max_steps", 1000)
    obs, _ = env.reset(seed=seed)
    teacher.reset(); student.reset()
    O, A, done = [], [], False
    step_count = 0
    
    # Apply adversarial gusts for this episode
    setup_adversarial_gusts(env, max_steps, rng)

    while not done and step_count < max_steps:
        t_act = teacher.act(obs)
        O.append(obs.copy()); A.append(t_act.copy())
        a = student.act(obs) if use_student else np.clip(t_act + rng.normal(0, noise, 2), -1, 1).astype(np.float32)
        
        obs, _, te, tr, _ = env.step(a)
        done = te or tr
        step_count += 1
        
    env.external_roll_torque = None  # cleanup
    return np.array(O, np.float32), np.array(A, np.float32)


def fit(net, data, steps, lr, seg=50, burn=10, batch=32, w=(100.0, 10.0), rng=None):
    """Truncated BPTT on random segments; membranes start at zero like at the start of an episode."""
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    W = torch.FloatTensor(w)
    
    # 1. Pad short episodes instead of discarding them, so early falls contribute to the gradient
    pool = []
    for O, A in data:
        if len(O) < seg:
            pad_len = seg - len(O)
            O_pad = np.concatenate([np.tile(O[0:1], (pad_len, 1)), O], axis=0)
            A_pad = np.concatenate([np.tile(A[0:1], (pad_len, 1)), A], axis=0)
            pool.append((O_pad, A_pad))
        else:
            pool.append((O, A))
            
    net.train(); last = 0.0
    for it in range(steps):
        idx = rng.integers(0, len(pool), batch)
        starts = [rng.integers(0, len(pool[i][0]) - seg + 1) for i in idx]
        X = torch.FloatTensor(np.stack([pool[i][0][s0:s0 + seg] for i, s0 in zip(idx, starts)]))
        Y = torch.FloatTensor(np.stack([pool[i][1][s0:s0 + seg] for i, s0 in zip(idx, starts)]))
        m1, m2, mo = net.lif1.init_leaky(), net.lif2.init_leaky(), net.lif_out.init_leaky()
        loss = 0.0
        for t in range(seg):
            val, m1, m2, mo, *_ = net(X[:, t], m1, m2, mo)
            if t >= burn:
                loss = loss + torch.mean(W * (torch.tanh(val) - Y[:, t]) ** 2)
        loss = loss / (seg - burn)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
        last = float(loss.detach())
    net.eval()
    return last


def train_bc(net, teacher, speed, episodes, seed, rounds=4, fit_steps=300, lr=2e-3, noise=0.3, val_seeds=tuple(range(7000, 7040)), max_steps=None):
    env, rng, student = StreetBikeEnv(target_vel=speed), np.random.default_rng(seed), SNNController(net)
    if max_steps is None:
        max_steps = getattr(env, "max_steps", 1000)
    per_round, data, hist, best = max(2, episodes // rounds), [], [], None
    for r in range(rounds):
        net.eval()
        new = [rollout(env, teacher, student, r > 0, noise, rng, seed * 100000 + r * 1000 + e, max_steps) for e in range(per_round)]
        data += new
        loss = fit(net, data, fit_steps, lr, rng=rng)
        
        # 4. Larger and adversarial validation (40 episodes, seeds 7000+, with gusts)
        val_falls = 0
        val_rewards = []
        for v_seed in val_seeds:
            v_env = StreetBikeEnv(target_vel=speed)
            v_net = SpikingActor(obs_dim=5, action_dim=2, hidden_dim=64)
            v_net.load_state_dict(net.state_dict())
            v_student = SNNController(v_net)
            v_rng = np.random.default_rng(v_seed)
            setup_adversarial_gusts(v_env, max_steps, v_rng)
            v_obs, _ = v_env.reset(seed=v_seed)
            v_student.reset()
            v_done = False
            v_reward = 0.0
            v_step = 0
            while not v_done and v_step < max_steps:
                v_a = v_student.act(v_obs)
                v_obs, v_r, v_te, v_tr, _ = v_env.step(v_a)
                v_reward += v_r
                v_done = v_te or v_tr
                v_step += 1
            if v_te:  # assuming terminated means fall
                val_falls += 1
            val_rewards.append(v_reward)
            v_env.close()
        
        val_mean_reward = float(np.mean(val_rewards)) if val_rewards else 0.0
        # Select by minimum falls first, then maximum reward
        score = (val_falls, -val_mean_reward)
        print(f"  round {r} ({'student' if r else 'teacher'} rollouts): {len(data)} episodes, loss {loss:.4f}, validation falls {val_falls}/{len(val_seeds)}, reward {val_mean_reward:.0f}")
        if best is None or score < best[0]:
            best = (score, copy.deepcopy(net.state_dict()), r)
        hist.append((r, val_falls, loss))
    net.load_state_dict(best[1]); net.eval()
    print(f"  kept round {best[2]} (validation falls {best[0][0]}/{len(val_seeds)})")
    return hist


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", choices=["pd", "sac"], default="pd")
    ap.add_argument("--speed", type=float, default=DEFAULT_SPEED)
    ap.add_argument("--episodes", type=int, default=60, help="total rollout episodes across DAgger rounds")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None, help="continue from an existing checkpoint")
    ap.add_argument("--out", default="models/snn_actor.pt")
    ap.add_argument("--eval-episodes", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--fit-steps", type=int, default=300)
    ap.add_argument("--num-seeds", type=int, default=1, help="Number of seeds to train and evaluate (multi-seed)")
    a = ap.parse_args(argv)

    if a.teacher == "sac":
        from stable_baselines3 import SAC
        teacher = SACController(SAC.load("models/sac_street_bike"))
    else:
        teacher = PDController(a.speed)
        
    # 5. Multi-seed support
    base_seeds = [a.seed + i * 1000 for i in range(a.num_seeds)]
    all_results = []
    
    for run_seed in base_seeds:
        print(f"\n=== Starting training for seed {run_seed} ===")
        
        # 3. PyTorch and NumPy seed BEFORE model creation
        torch.manual_seed(run_seed)
        np.random.seed(run_seed)
        
        net = SpikingActor(obs_dim=5, action_dim=2, hidden_dim=64)
        if a.init:
            net.load_state_dict(torch.load(a.init, map_location="cpu"))
            
        print(f"Distilling teacher={a.teacher} into the SNN at {a.speed} m/s ({a.episodes} episodes)...")
        hist = train_bc(net, teacher, a.speed, a.episodes, run_seed, rounds=a.rounds, fit_steps=a.fit_steps)
        
        out_path = a.out.replace(".pt", f"_seed{run_seed}.pt") if a.num_seeds > 1 else a.out
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        torch.save(net.state_dict(), out_path)

        # Evaluate on test seeds (20000+)
        test_seeds = list(range(20000, 20000 + a.eval_episodes))
        snn = SNNController(net)
        results = [evaluate(snn, a.speed, test_seeds, False), evaluate(snn, a.speed, test_seeds, True)]
        
        falls_no_shield = results[0]["falls"]
        falls_with_shield = results[1]["falls"]
        
        all_results.append({
            "seed": run_seed,
            "falls_no_shield": falls_no_shield,
            "falls_with_shield": falls_with_shield,
            "model_path": out_path
        })
        
        for r in results:
            print(fmt(r))
            
        log = AuditLog("train_snn", {"teacher": a.teacher, "speed": a.speed, "episodes": a.episodes, "seed": run_seed, "init": a.init, "out": out_path,
                                     "rounds": a.rounds, "fit_steps": a.fit_steps, "final_loss": hist[-1][2], "val_falls_per_round": [h[1] for h in hist],
                                     "eval_seeds": [test_seeds[0], test_seeds[-1]]})
        log_results(log, results)
        print("audit record:", log.save())

    # 5. Multi-seed reporting summary
    if a.num_seeds > 1:
        print("\n" + "="*60)
        print(f"MULTI-SEED SUMMARY (N={a.num_seeds})")
        no_shield_falls = [r["falls_no_shield"] for r in all_results]
        with_shield_falls = [r["falls_with_shield"] for r in all_results]
        print(f"No Shield  - Median falls: {np.median(no_shield_falls):.1f}, Worst-case: {np.max(no_shield_falls)}")
        print(f"With Shield - Median falls: {np.median(with_shield_falls):.1f}, Worst-case: {np.max(with_shield_falls)}")
        print("="*60)
        
        os.makedirs("audit", exist_ok=True)
        with open("audit/snn_training_summary.json", "w") as f:
            json.dump({
                "num_seeds": a.num_seeds, 
                "no_shield_median": float(np.median(no_shield_falls)), 
                "no_shield_worst": int(np.max(no_shield_falls)),
                "with_shield_median": float(np.median(with_shield_falls)), 
                "with_shield_worst": int(np.max(with_shield_falls)), 
                "details": all_results
            }, f, indent=2)


if __name__ == "__main__":
    main()
