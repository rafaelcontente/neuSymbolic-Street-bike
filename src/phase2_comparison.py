"""PD vs SAC vs SNN, with and without the safety shield, on fixed held-out seeds. Writes an audit record and shield traces.
Usage (repo root):  python src/phase2_comparison.py [--speed 3.5] [--episodes 40] [--seed0 5000]
Needs models/snn_actor.pt (train_and_eval_snn.py) and/or models/sac_street_bike.zip (train_rl.py); missing ones are reported and skipped."""
import argparse, os, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from audit import AuditLog
from controllers import DEFAULT_SPEED, PDController, SACController, load_snn
from evaluation import evaluate, fmt, log_results


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=DEFAULT_SPEED)
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--seed0", type=int, default=5000)
    a = ap.parse_args(argv)
    seeds = list(range(a.seed0, a.seed0 + a.episodes))
    ctrls = [PDController(a.speed)]
    if os.path.exists("models/sac_street_bike.zip"):
        from stable_baselines3 import SAC
        ctrls.append(SACController(SAC.load("models/sac_street_bike")))
    else:
        print("SAC checkpoint not found (models/sac_street_bike.zip): skipped")
    if os.path.exists("models/snn_actor.pt"):
        ctrls.append(load_snn("models/snn_actor.pt"))
    else:
        print("SNN checkpoint not found (models/snn_actor.pt): skipped")
    log = AuditLog("phase2_comparison", {"speed": a.speed, "episodes": a.episodes, "seeds": [seeds[0], seeds[-1]]})
    results = []
    for c in ctrls:
        for shield in (False, True):
            r = evaluate(c, a.speed, seeds, use_shield=shield)
            print(fmt(r)); results.append(r)
    log_results(log, results)
    print("audit record:", log.save())
    print("\nAlways read the intervention rate together with the fall rate: with the shield ON, a high rate means the shield, not the policy, is doing the work.")


if __name__ == "__main__":
    main()
