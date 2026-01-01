####################################################
# PPO AJANI - SMART ENERGY OPTIMIZATION (LOGGING)
####################################################

import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from rl_env import EnergyEnv


# === CALLBACK (öğrenme sırasında ödülleri kaydetmek için)
class RewardLogger(BaseCallback):
    def __init__(self, check_freq=1000, verbose=1):
        super(RewardLogger, self).__init__(verbose)
        self.check_freq = check_freq
        self.rewards = []
        self.all_rewards = []

    def _on_step(self) -> bool:
        if "reward" in self.locals:
            self.all_rewards.append(self.locals["reward"])
        if self.n_calls % self.check_freq == 0 and len(self.all_rewards) > 0:
            avg_reward = np.mean(self.all_rewards[-self.check_freq:])
            self.rewards.append(avg_reward)
            if self.verbose > 0:
                print(f"Step {self.n_calls}: Ortalama ödül = {avg_reward:.4f}")
        return True


# === Ortamı oluştur
env = Monitor(EnergyEnv("energy_sample_clean.csv"))

# === PPO ajanını tanımla
model = PPO("MlpPolicy", env, verbose=1, seed=42, tensorboard_log="./ppo_energy_logs/")

# === Callback oluştur
callback = RewardLogger(check_freq=1000)

# === Eğitimi başlat
print("🚀 Ajan eğitimi (log kayıtlı) başlıyor...")
model.learn(total_timesteps=500_000, callback=callback)

# === Modeli kaydet
model.save("ppo_energy_agent_logged")
print("💾 Eğitim tamamlandı, model kaydedildi: ppo_energy_agent_logged.zip")

# === Öğrenme eğrisini çizdir
plt.plot(np.arange(len(callback.rewards)) * callback.check_freq / 1000, callback.rewards)
plt.title("Ajan Öğrenme Eğrisi (Ortalama Ödül vs Zaman)")
plt.xlabel("Adımlar (x1000)")
plt.ylabel("Ortalama Ödül")
plt.grid(True)
plt.show()
