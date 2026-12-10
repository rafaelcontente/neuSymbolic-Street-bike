"""Evaluate trained controllers (SAC, SNN) with and without the shield."""
import argparse, os, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from stable_baselines3 import SAC
from audit import AuditLog
from controllers import SACController, load_snn, DEFAULT_SPEED
from evaluation import evaluate, fmt, log_results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=DEFAULT_SPEED)
    ap.add_argument("--sac", default="models/sac_street_bike.zip")
    ap.add_argument("--snn", default="models/snn_actor.pt")
    ap.add_argument("--seeds", type=int, default=20)
    a = ap.parse_args()

    seeds = list(range(10000, 10000 + a.seeds))
    log = AuditLog("eval_trained", {"speed": a.speed, "seeds": seeds})
    results = []

    # 1. SAC
    if os.path.exists(a.sac):
        sac_model = SAC.load(a.sac)
        ctrl = SACController(sac_model)
        
        r = evaluate(ctrl, a.speed, seeds, use_shield=False)
        print(fmt(r)); results.append(r); log.add_result(**r)

        r = evaluate(ctrl, a.speed, seeds, use_shield=True)
        print(fmt(r)); results.append(r); log.add_result(**r)
    else:
        print(f"SAC model not found at {a.sac}")

    # 2. SNN
    if os.path.exists(a.snn):
        snn_ctrl = load_snn(a.snn)
        
        r = evaluate(snn_ctrl, a.speed, seeds, use_shield=False)
        print(fmt(r)); results.append(r); log.add_result(**r)

        r = evaluate(snn_ctrl, a.speed, seeds, use_shield=True)
        print(fmt(r)); results.append(r); log.add_result(**r)
    else:
        print(f"SNN model not found at {a.snn}. Train it first.")

    log_results(log, results)
    print("audit record:", log.save())


if __name__ == "__main__":
    main()
