import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from bike_env import StreetBikeEnv
from stable_baselines3 import SAC
from stable_baselines3.common.env_util import make_vec_env

print("🏍️ A iniciar o ambiente e o treino do SAC...")
env = make_vec_env(lambda: StreetBikeEnv(), n_envs=4)

model = SAC("MlpPolicy", env, verbose=1, tensorboard_log="./logs/sac_bike_tensorboard/")

print("🧠 A treinar (100.000 passos)...")
model.learn(total_timesteps=100000)

os.makedirs("models", exist_ok=True)
model.save("models/sac_street_bike")
print("✅ Modelo guardado com sucesso em models/sac_street_bike.zip")
