####################################################
# SMART ENERGY OPTIMIZATION PROJECT (RL + REAL DATA)
####################################################

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# 1️⃣ VERİYİ OKU
print("📥 Veri okunuyor...")
data = pd.read_csv("household_power_consumption.txt", sep=';', na_values='?', low_memory=False)

# 2️⃣ TİP DÖNÜŞÜMLERİ
data['DateTime'] = pd.to_datetime(data['Date'] + ' ' + data['Time'], format='%d/%m/%Y %H:%M:%S')

numeric_cols = ['Global_active_power','Global_reactive_power','Voltage',
                'Global_intensity','Sub_metering_1','Sub_metering_2','Sub_metering_3']

data[numeric_cols] = data[numeric_cols].apply(pd.to_numeric, errors='coerce')

data.dropna(inplace=True)

print("✅ Veri temizlendi. Toplam kayıt sayısı:", len(data))

# 3️⃣ BELİRLİ BİR DÖNEMİ SEÇ (örneğin Ocak 2007)
mask = (data['DateTime'] >= '2007-01-01') & (data['DateTime'] < '2007-02-01')
data_sample = data.loc[mask]

print("📊 Seçilen dönem:", data_sample['DateTime'].min(), "→", data_sample['DateTime'].max())
print("Toplam kayıt:", len(data_sample))

# 4️⃣ GÖRSEL ANALİZ
plt.figure(figsize=(10,5))
plt.plot(data_sample['DateTime'], data_sample['Global_active_power'], color='steelblue')
plt.title("Ocak 2007 Enerji Tüketimi (kW)")
plt.xlabel("Zaman")
plt.ylabel("Global Active Power (kW)")
plt.tight_layout()
plt.show()

# 5️⃣ TEMİZ VERİYİ RL İÇİN KAYDET
data_sample.to_csv("energy_sample_clean.csv", index=False)
print("💾 RL için veri dosyası kaydedildi: energy_sample_clean.csv")
