#######################################################################
# TEST AJANI (Continuous PPO) - SMART ENERGY OPTIMIZATION
# PPO modelinin rastgele ve pasif politika ile karşılaştırılması
#######################################################################

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
from rl_env import EnergyEnv
from train_agent_v2 import ContinuousEnergyEnv  # continuous sürüm
import matplotlib.pyplot as plt

# ==============================================================
# 1️⃣ Ortamı yeniden oluştur (aynı yapı, normalization dâhil)
# ==============================================================

def make_env():
    return ContinuousEnergyEnv("energy_sample_clean.csv", comfort_threshold=0.75, alpha=0.2)

# DummyVecEnv + VecNormalize (önceden kaydedilen istatistiklerle)
env = DummyVecEnv([make_env])
env = VecNormalize.load("ppo_energy_env_norm.pkl", env)
env.training = False
env.norm_reward = False

# ==============================================================
# 2️⃣ Eğitilmiş PPO modelini yükle
# ==============================================================

model = PPO.load("ppo_energy_agent_v2", env=env)
print("✅ Model başarıyla yüklendi: ppo_energy_agent_v2.zip")

# ==============================================================
# 3️⃣ Test fonksiyonu
# ==============================================================

def evaluate_policy(env, model, n_steps=5000, policy_type="ppo"):
    obs = env.reset()
    total_reward = 0.0
    total_power = 0.0
    comfort_violations = 0
    steps = 0

    for _ in range(n_steps):
        if policy_type == "ppo":
            action, _ = model.predict(obs, deterministic=True)
        elif policy_type == "random":
            action = [np.random.uniform(-0.2, 0.2)]  # Rastgele continuous action
        elif policy_type == "passive":
            action = [0.0]  # Bekle
        else:
            raise ValueError("policy_type 'ppo', 'random' veya 'passive' olmalı.")

        obs, reward, done, truncated, info = env.step(action)
        total_reward += reward[0]
        total_power += info[0]["power"]
        steps += 1

        if info[0]["reward_comfort"] < 0:
            comfort_violations += 1

        if done[0]:
            obs = env.reset()

    avg_power = total_power / steps
    avg_reward = total_reward / steps
    comfort_rate = 100 * (1 - comfort_violations / steps)

    return avg_power, avg_reward, comfort_rate


# ==============================================================
# 4️⃣ Karşılaştırmalı test
# ==============================================================

n_steps = 10000

print("\n🚀 PPO modeli test ediliyor...")
ppo_power, ppo_reward, ppo_comfort = evaluate_policy(env, model, n_steps, "ppo")

print("🎲 Rastgele politika test ediliyor...")
random_power, random_reward, random_comfort = evaluate_policy(env, model, n_steps, "random")

print("⏸️ Pasif politika (bekle) test ediliyor...")
passive_power, passive_reward, passive_comfort = evaluate_policy(env, model, n_steps, "passive")

# ==============================================================
# 5️⃣ Sonuçları hesapla ve yazdır
# ==============================================================

saving_vs_random = 100 * (1 - ppo_power / random_power)
saving_vs_passive = 100 * (1 - ppo_power / passive_power)

print("\n✅ TEST SONUÇLARI (Continuous PPO)")
print(f"PPO Toplam Enerji:      {ppo_power:.2f} kWh")
print(f"Rastgele Politika:       {random_power:.2f} kWh")
print(f"Pasif (Bekle):           {passive_power:.2f} kWh")
print(f"\n🔋 Tasarruf (Rastgeleye göre): {saving_vs_random:.2f}%")
print(f"💡 Tasarruf (Pasife göre):     {saving_vs_passive:.2f}%")
print(f"🏠 Konfor Koruma Oranı:        {ppo_comfort:.1f}%")

# ==============================================================
# 6️⃣ Görselleştirme (isteğe bağlı)
# ==============================================================

labels = ["PPO", "Rastgele", "Pasif"]
powers = [ppo_power, random_power, passive_power]
colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

plt.figure(figsize=(7,4))
plt.bar(labels, powers, color=colors)
plt.title("Politikalara Göre Ortalama Enerji Tüketimi")
plt.ylabel("Enerji (kWh)")
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.tight_layout()
plt.show()

print("\n📊 Görselleştirme tamamlandı.")
