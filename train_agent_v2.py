###############################################################
# PPO AJANI (GELİŞTİRİLMİŞ SÜRÜM)
# SMART ENERGY OPTIMIZATION - CONTINUOUS ACTION + NORMALIZATION
###############################################################

import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.logger import configure
from rl_env import EnergyEnv  # Ortamın son sürümü (konfor cezası dahil)

# ===============================================================
# CALLBACK SINIFI - Öğrenme sürecini izleme
# ===============================================================
class RewardLogger(BaseCallback):
    def __init__(self, check_freq=5000, verbose=1):
        super(RewardLogger, self).__init__(verbose)
        self.check_freq = check_freq
        self.rewards = []
        self.all_rewards = []

    def _on_step(self) -> bool:
        # Reward kaydı
        if "reward" in self.locals:
            self.all_rewards.append(self.locals["reward"])
        # Belirli adımlarda ortalama reward yazdır
        if self.n_calls % self.check_freq == 0 and len(self.all_rewards) > 0:
            avg_reward = np.mean(self.all_rewards[-self.check_freq:])
            self.rewards.append(avg_reward)
            if self.verbose > 0:
                print(f"Step {self.n_calls}: Ortalama ödül = {avg_reward:.4f}")
        return True

# ===============================================================
# 1️⃣ Ortamı Continuous Action Space olarak yeniden tanımla
# ===============================================================

# EnergyEnv’i continuous hale getirmek için wrapper:
from gymnasium import spaces

class ContinuousEnergyEnv(EnergyEnv):
    def __init__(self, data_path="energy_sample_clean.csv", comfort_threshold=0.75, alpha=0.2):
        super().__init__(data_path=data_path, comfort_threshold=comfort_threshold, alpha=alpha)
        # Continuous action space: -0.2 → +0.2 (%20 azalt / artır)
        self.action_space = spaces.Box(low=-0.2, high=0.2, shape=(1,), dtype=np.float32)

    def step(self, action):
        # Continuous action’ı uygula
        scale = float(np.clip(action[0], -0.2, 0.2))
        self.index += 1
        if self.index >= self.max_index:
            self.done = True

        base_power = self.data.iloc[self.index]["Global_active_power"]
        power = base_power * (1 + scale)

        # Reward hesapla (enerji azalt + konfor cezası)
        energy_reward = -power
        comfort_penalty = 0.0
        if power < base_power * self.comfort_threshold:
            comfort_penalty = -self.alpha * (base_power * self.comfort_threshold - power)
        reward = energy_reward + comfort_penalty

        self.data.at[self.index, "Global_active_power"] = power
        self.state = self._get_state()
        info = {
            "power": power,
            "reward_energy": energy_reward,
            "reward_comfort": comfort_penalty,
        }
        return self.state, reward, self.done, False, info

# ===============================================================
# 2️⃣ Ortamı başlat, normalize et, kaydedilebilir hale getir
# ===============================================================

# Ortam (continuous + monitor + normalize)
def make_env():
    env = ContinuousEnergyEnv("energy_sample_clean.csv")
    env = Monitor(env)
    return env

env = DummyVecEnv([make_env])
env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.)

# ===============================================================
# 3️⃣ PPO Modeli Tanımlama
# ===============================================================
model = PPO(
    policy="MlpPolicy",
    env=env,
    verbose=1,
    seed=42,
    learning_rate=1e-4,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    tensorboard_log="./ppo_energy_logs/"
)

# TensorBoard logları için yapılandırma
new_logger = configure("./ppo_energy_logs/", ["stdout", "csv", "tensorboard"])
model.set_logger(new_logger)

# ===============================================================
# 4️⃣ Callback ve Eğitim
# ===============================================================
callback = RewardLogger(check_freq=5000)

print("🚀 Eğitim başlıyor... (2 milyon adım)")
model.learn(total_timesteps=500_000, callback=callback)
print("✅ Eğitim tamamlandı.")

# Modeli ve normalizasyon istatistiklerini kaydet
model.save("ppo_energy_agent_v2")
env.save("ppo_energy_env_norm.pkl")
print("💾 Model ve ortam kaydedildi.")

# ===============================================================
# 5️⃣ ÖĞRENME EĞRİSİ GÖRSELİ
# ===============================================================
plt.figure(figsize=(8, 4))
x_axis = np.arange(len(callback.rewards)) * callback.check_freq / 1000
plt.plot(x_axis, callback.rewards, linewidth=2)
plt.title("Ajan Öğrenme Eğrisi (Continuous PPO - Ortalama Ödül)")
plt.xlabel("Adımlar (x1000)")
plt.ylabel("Ortalama Ödül")
plt.grid(True)
plt.tight_layout()
plt.show()

print("📈 Grafik oluşturuldu ve eğitim tamamlandı.")
