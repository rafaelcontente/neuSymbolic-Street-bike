"""Distil a teacher (PD or SAC) into the spiking actor by behaviour cloning (DAgger), save the checkpoint and evaluate it.
Usage (repo root):
  python src/train_and_eval_snn.py [--teacher pd|sac] [--speed 3.5] [--episodes 60] [--seed 0] [--rounds 4] [--fit-steps 300]
Round 0 trains on teacher rollouts (+noise); later rounds execute the student and label with the teacher. After each round the student is
checked WITHOUT shield on validation seeds and the best round is kept (in our runs DAgger rounds made the student worse, so round 0 won).
The default teacher is the PD: an untrained SAC is a bad teacher."""
import argparse, copy, os, sys
import numpy as np
import torch
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from audit import AuditLog
from bike_env import StreetBikeEnv
from controllers import DEFAULT_SPEED, PDController, SACController, SNNController
from evaluation import evaluate, fmt, log_results
from snn_policy import SpikingActor


def rollout(env, teacher, student, use_student, noise, rng, seed, adversarial_gust_nm=0.0):
    """One episode; returns (observations, teacher actions). Executed action = student's (DAgger) or teacher + noise."""
    obs, _ = env.reset(seed=seed)
    teacher.reset(); student.reset()
    O, A, done = [], [], False
    # Adversarial gust injection (uses the external_roll_torque hook)
    gust_start = rng.integers(50, 150) if adversarial_gust_nm > 0 else -1
    gust_duration = 20  # ~0.1s at 5ms/step
    gust_sign = 1 if rng.random() > 0.5 else -1
    step_count = 0

    while not done:
        t_act = teacher.act(obs)
        O.append(obs.copy()); A.append(t_act.copy())
        a = student.act(obs) if use_student else np.clip(t_act + rng.normal(0, noise, 2), -1, 1).astype(np.float32)
        
        if adversarial_gust_nm > 0 and gust_start <= step_count < gust_start + gust_duration:
            env.external_roll_torque = lambda t: adversarial_gust_nm * gust_sign
        else:
            env.external_roll_torque = None
            
        obs, _, te, tr, _ = env.step(a)
        done = te or tr
        step_count += 1
    return np.array(O, np.float32), np.array(A, np.float32)


def fit(net, data, steps, lr, seg=50, burn=10, batch=32, w=(100.0, 10.0), rng=None):
    """Truncated BPTT on random segments; membranes start at zero like at the start of an episode.
    The steering error is weighted: teacher actions are small near upright and unweighted MSE lets the net collapse to ~0 steering."""
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    W = torch.FloatTensor(w)
    pool = [(O, A) for O, A in data if len(O) > seg]
    net.train(); last = 0.0
    for it in range(steps):
        idx = rng.integers(0, len(pool), batch)
        starts = [rng.integers(0, len(pool[i][0]) - seg) for i in idx]
        X = torch.FloatTensor(np.stack([pool[i][0][s0:s0 + seg] for i, s0 in zip(idx, starts)]))      # (B, T, 5)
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


def train_bc(net, teacher, speed, episodes, seed, rounds=4, fit_steps=300, lr=2e-3, noise=0.3, val_seeds=tuple(range(7000, 7008)), adversarial_gust_nm=0.0):
    env, rng, student = StreetBikeEnv(target_vel=speed), np.random.default_rng(seed), SNNController(net)
    per_round, data, hist, best = max(2, episodes // rounds), [], [], None
    for r in range(rounds):
        net.eval()
        new = [rollout(env, teacher, student, r > 0, noise, rng, seed * 100000 + r * 1000 + e, adversarial_gust_nm) for e in range(per_round)]
        data += new
        loss = fit(net, data, fit_steps, lr, rng=rng)
        val = evaluate(student, speed, list(val_seeds), False)
        score = (val["falls"], -val["mean_reward"])
        print(f"  round {r} ({'student' if r else 'teacher'} rollouts): {len(data)} episodes, loss {loss:.4f}, validation falls {val['falls']}/{len(val_seeds)}, reward {val['mean_reward']:.0f}")
        if best is None or score < best[0]:
            best = (score, copy.deepcopy(net.state_dict()), r)
        hist.append((r, val["falls"], loss))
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
    ap.add_argument("--adversarial-gust", type=float, default=0.0, help="Inject N·m roll torque gusts during training rollouts (0.0 = disabled)")
    ap.add_argument("--eval-episodes", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--fit-steps", type=int, default=300)
    a = ap.parse_args(argv)

    if a.teacher == "sac":
        from stable_baselines3 import SAC
        teacher = SACController(SAC.load("models/sac_street_bike"))
    else:
        teacher = PDController(a.speed)
    net = SpikingActor(obs_dim=5, action_dim=2, hidden_dim=64)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location="cpu"))
    print(f"Distilling teacher={a.teacher} into the SNN at {a.speed} m/s ({a.episodes} episodes)...")
    hist = train_bc(net, teacher, a.speed, a.episodes, a.seed, rounds=a.rounds, fit_steps=a.fit_steps, adversarial_gust_nm=a.adversarial_gust)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save(net.state_dict(), a.out)                                   # used by explain_snn_vs_pd.py, phase2_comparison.py, falsify.py

    seeds = list(range(5000, 5000 + a.eval_episodes))                     # not used in training or validation
    snn = SNNController(net)
    results = [evaluate(snn, a.speed, seeds, False), evaluate(snn, a.speed, seeds, True)]
    for r in results:
        print(fmt(r))
    log = AuditLog("train_snn", {"teacher": a.teacher, "speed": a.speed, "episodes": a.episodes, "seed": a.seed, "init": a.init, "out": a.out,
                                 "rounds": a.rounds, "fit_steps": a.fit_steps, "final_loss": hist[-1][2], "val_falls_per_round": [h[1] for h in hist],
                                 "eval_seeds": [seeds[0], seeds[-1]]})
    log_results(log, results)
    print("audit record:", log.save())


if __name__ == "__main__":
    main()
