####################################################
# RL ORTAMI - SMART ENERGY OPTIMIZATION (GÜNCEL)
# PPO veya benzeri ajanlar için hazır hale getirilmiş sürüm
# Özellikler:
#  - 5 aksiyon (±10%, ±20%, bekle)
#  - Konfor cezası (aşırı azaltmalara karşı)
#  - Gerçekçi ödül fonksiyonu: enerji tasarrufu + konfor dengesi
####################################################

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd


class EnergyEnv(gym.Env):
    """
    RL tabanlı akıllı enerji optimizasyonu ortamı.

    Ajan 5 eylemden birini seçebilir:
        0 -> Enerji %20 azalt
        1 -> Enerji %10 azalt
        2 -> Bekle (değişiklik yok)
        3 -> Enerji %10 artır
        4 -> Enerji %20 artır

    Ortam, UCI Household Power Consumption verisi üzerinden güç tüketimini
    (kW) simüle eder. Amaç: enerji tüketimini düşürürken konforu korumak.
    """

    def __init__(self, data_path="energy_sample_clean.csv", comfort_threshold=0.75, alpha=0.5):
        """
        Args:
            data_path (str): Temizlenmiş enerji verisi CSV yolu.
            comfort_threshold (float): Normal gücün alt sınırı (ör. 0.75 = %75 güç altı rahatsızlık kabul edilir).
            alpha (float): Konfor cezası katsayısı (0.1–2 arası önerilir).
        """
        super(EnergyEnv, self).__init__()

        # --- Veriyi yükle ---
        self.data = pd.read_csv(data_path)
        self.index = 0
        self.max_index = len(self.data) - 1

        # --- Ortam parametreleri ---
        self.comfort_threshold = comfort_threshold
        self.alpha = alpha

        # --- Observation space: Voltage + 3 sub_metering ---
        self.observation_space = spaces.Box(
            low=0, high=np.inf, shape=(4,), dtype=np.float32
        )

        # --- Action space: 5 farklı enerji ayarı ---
        self.action_space = spaces.Discrete(5)

        # --- Başlangıç durumu ---
        self.state = self._get_state()
        self.done = False

    # ----------------------------------------------------
    # Yardımcı fonksiyonlar
    # ----------------------------------------------------
    def _get_state(self):
        """Veri tablosundaki mevcut satırdan gözlemi döndürür."""
        row = self.data.iloc[self.index]
        return np.array(
            [
                row["Voltage"],
                row["Sub_metering_1"],
                row["Sub_metering_2"],
                row["Sub_metering_3"],
            ],
            dtype=np.float32,
        )

    # ----------------------------------------------------
    # Step fonksiyonu
    # ----------------------------------------------------
    def step(self, action):
        """
        Ajanın bir adımını uygular.
        Args:
            action (int): {0:%20↓, 1:%10↓, 2:bekle, 3:%10↑, 4:%20↑}
        Returns:
            state, reward, done, truncated, info
        """
        self.index += 1
        if self.index >= self.max_index:
            self.done = True

        # --- Mevcut güç değeri (kW) ---
        base_power = self.data.iloc[self.index]["Global_active_power"]

        # --- Aksiyon etkisini uygula ---
        if action == 0:
            power = base_power * 0.8
        elif action == 1:
            power = base_power * 0.9
        elif action == 2:
            power = base_power * 1.0
        elif action == 3:
            power = base_power * 1.1
        elif action == 4:
            power = base_power * 1.2
        else:
            power = base_power  # güvenlik amaçlı fallback

        # --- Enerji tasarrufu ödülü ---
        # Negatif enerji tüketimi -> az tüketim daha iyi (yüksek ödül)
        energy_saving_reward = -power

        # --- Konfor cezası ---
        # Eğer güç, normalin belirli bir oranının altına düşerse ceza uygula
        comfort_penalty = 0.0
        if power < base_power * self.comfort_threshold:
            comfort_penalty = -self.alpha * (base_power * self.comfort_threshold - power)

        # --- Toplam ödül ---
        reward = energy_saving_reward + comfort_penalty

        # --- Yeni gücü kaydet (gelecek adımlar için) ---
        self.data.at[self.index, "Global_active_power"] = power

        # --- Yeni durum ve bilgi ---
        self.state = self._get_state()
        info = {
            "power": power,
            "reward_energy": energy_saving_reward,
            "reward_comfort": comfort_penalty,
        }

        return self.state, reward, self.done, False, info

    # ----------------------------------------------------
    # Ortamı sıfırla
    # ----------------------------------------------------
    def reset(self, seed=None, options=None):
        """Başlangıç durumuna döndür."""
        super().reset(seed=seed)
        self.index = 0
        self.done = False
        self.state = self._get_state()
        info = {}
        return self.state, info
