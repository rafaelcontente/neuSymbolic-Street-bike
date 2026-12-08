import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from bike_env import StreetBikeEnv
from stable_baselines3 import SAC
from stable_baselines3.common.env_util import make_vec_env

print("🏍️ Retraining SAC with forward motion incentive...")
env = make_vec_env(lambda: StreetBikeEnv(), n_envs=4)
model = SAC("MlpPolicy", env, verbose=1, tensorboard_log="./logs/sac_bike_tensorboard/")
model.learn(total_timesteps=50000)
os.makedirs("models", exist_ok=True)
model.save("models/sac_street_bike")
print("✅ New moving SAC model saved!")
