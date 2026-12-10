"""Train SAC on StreetBikeEnv at a speed where control is required (default 3.5 m/s).
Usage (repo root):
  python src/train_rl.py [--speed 3.5] [--steps 100000] [--seed 0] [--envs 4] [--resume] [--out models/sac_street_bike]
--resume continues from the saved model and replay buffer (useful for long runs split in chunks)."""
import argparse, os, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from stable_baselines3 import SAC
from stable_baselines3.common.env_util import make_vec_env
from audit import AuditLog
from bike_env import StreetBikeEnv
from controllers import DEFAULT_SPEED, SACController
from evaluation import evaluate, fmt


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=DEFAULT_SPEED)
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default="models/sac_street_bike")
    ap.add_argument("--tensorboard", default=None, help="optional tensorboard log dir")
    a = ap.parse_args(argv)

    env = make_vec_env(lambda: StreetBikeEnv(target_vel=a.speed), n_envs=a.envs, seed=a.seed)
    if a.resume and os.path.exists(a.out + ".zip"):
        model = SAC.load(a.out, env=env)
        if os.path.exists(a.out + "_replay.pkl"):
            model.load_replay_buffer(a.out + "_replay.pkl")
        print(f"resumed from {a.out}.zip at {model.num_timesteps} steps")
    else:
        model = SAC("MlpPolicy", env, seed=a.seed, verbose=0, tensorboard_log=a.tensorboard)
    print(f"Training SAC at {a.speed} m/s for {a.steps} steps (seed {a.seed}, {a.envs} envs)...")
    model.learn(total_timesteps=a.steps, reset_num_timesteps=not a.resume)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    model.save(a.out); model.save_replay_buffer(a.out + "_replay.pkl")
    res = evaluate(SACController(model), a.speed, list(range(5000, 5020)))      # quick check on 20 seeds not used in training
    print("quick check:", fmt(res))
    log = AuditLog("train_sac", {"speed": a.speed, "steps": a.steps, "total_timesteps": int(model.num_timesteps), "seed": a.seed,
                                 "envs": a.envs, "resume": a.resume, "out": a.out})
    res.pop("events"); log.add_result(**res)
    print("audit record:", log.save())


if __name__ == "__main__":
    main()
