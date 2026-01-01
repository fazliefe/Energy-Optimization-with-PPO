# 🔋 Reinforcement Learning-Based Smart Energy Optimization System

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Stable-Baselines3](https://img.shields.io/badge/SB3-2.0%2B-green.svg)](https://stable-baselines3.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## 📋 İçindekiler

- [Proje Hakkında](#-proje-hakkında)
- [Özellikler](#-özellikler)
- [Sistem Mimarisi](#-sistem-mimarisi)
- [Kurulum](#-kurulum)
- [Kullanım](#-kullanım)
- [Veri Seti](#-veri-seti)
- [Model Detayları](#-model-detayları)
- [Sonuçlar ve Performans](#-sonuçlar-ve-performans)
- [Dosya Yapısı](#-dosya-yapısı)
- [Katkıda Bulunma](#-katkıda-bulunma)
- [Lisans](#-lisans)
- [İletişim](#-iletişim)

---

## 🎯 Proje Hakkında

Bu proje, **Pekiştirmeli Öğrenme (Reinforcement Learning)** algoritmaları kullanarak akıllı enerji optimizasyonu sağlayan bir sistemdir. Gerçek dünya ev enerji tüketim verileri üzerinde eğitilen **PPO (Proximal Policy Optimization)** ajanı, enerji tasarrufunu maksimize ederken kullanıcı konforunu korumayı hedefler.

### 🎓 Proje Amacı

- **Enerji Tüketimini Optimize Etme**: Gereksiz enerji kullanımını azaltarak tasarruf sağlama
- **Konfor Dengesini Koruma**: Aşırı enerji kısıtlamalarından kaynaklanan rahatsızlıkları önleme
- **Akıllı Karar Verme**: Dinamik olarak değişen enerji tüketim paternlerine uyum sağlama
- **Gerçek Dünya Uygulaması**: UCI Household Power Consumption veri seti ile gerçekçi simülasyon

### 🔬 Kullanılan Teknolojiler

- **Reinforcement Learning Framework**: Stable-Baselines3
- **RL Algoritması**: PPO (Proximal Policy Optimization)
- **Ortam Standardı**: Gymnasium (OpenAI Gym)
- **Veri İşleme**: Pandas, NumPy
- **Görselleştirme**: Matplotlib, TensorBoard
- **Normalizasyon**: VecNormalize (Observation & Reward Normalization)

---

## ✨ Özellikler

### 🤖 Reinforcement Learning Özellikleri

- **Continuous Action Space**: -20% ile +20% arasında sürekli enerji ayarlama
- **5 Discrete Actions**: Alternatif olarak 5 farklı enerji seviyesi seçimi
- **Reward Shaping**: Enerji tasarrufu + konfor cezası dengeli ödül fonksiyonu
- **State Representation**: Voltaj ve 3 alt ölçüm değeri (Sub-metering 1, 2, 3)
- **Normalization**: Gözlem ve ödül normalizasyonu ile stabil öğrenme

### 📊 Analiz ve Görselleştirme

- **Eğitim Eğrisi**: Öğrenme sürecinin adım adım takibi
- **Politika Karşılaştırması**: PPO vs Rastgele vs Pasif politika analizi
- **Enerji Tüketim Grafikleri**: Zaman serisi bazlı tüketim görselleştirme
- **Konfor İhlal Analizi**: Konfor eşiğinin altına düşme durumlarının izlenmesi
- **TensorBoard Entegrasyonu**: Detaylı eğitim metriklerinin görselleştirilmesi

### 🎯 Performans Metrikleri

- **Enerji Tasarrufu Oranı**: Rastgele ve pasif politikalara göre tasarruf yüzdesi
- **Konfor Koruma Oranı**: Konfor eşiğinin üzerinde kalma yüzdesi
- **Ortalama Ödül**: Eğitim ve test sürecindeki ödül değerleri
- **Toplam Enerji Tüketimi**: kWh cinsinden toplam tüketim

---

## 🏗️ Sistem Mimarisi

```
┌─────────────────────────────────────────────────────────────┐
│                    ENERGY OPTIMIZATION SYSTEM                │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                      DATA PROCESSING                         │
│  • UCI Household Power Consumption Dataset                  │
│  • Data Cleaning & Preprocessing                            │
│  • Feature Engineering (Voltage, Sub-metering)              │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    RL ENVIRONMENT (Gymnasium)                │
│  • State: [Voltage, Sub_metering_1, 2, 3]                   │
│  • Action: Continuous [-0.2, +0.2] or Discrete [0-4]        │
│  • Reward: -Power + Comfort_Penalty                         │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    PPO AGENT (SB3)                           │
│  • Policy: MLP (Multi-Layer Perceptron)                     │
│  • Learning Rate: 1e-4                                      │
│  • Batch Size: 64                                           │
│  • Gamma: 0.99                                              │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    EVALUATION & ANALYSIS                     │
│  • Policy Comparison (PPO vs Random vs Passive)             │
│  • Energy Saving Calculation                                │
│  • Comfort Violation Tracking                               │
│  • Visualization & Reporting                                │
└─────────────────────────────────────────────────────────────┘
```

---

## 🚀 Kurulum

### Gereksinimler

- Python 3.8 veya üzeri
- pip (Python paket yöneticisi)
- (Opsiyonel) CUDA destekli GPU (hızlandırılmış eğitim için)

### Adım 1: Depoyu Klonlayın

```bash
git clone https://github.com/yourusername/rl-energy-optimization.git
cd rl-energy-optimization
```

### Adım 2: Sanal Ortam Oluşturun (Önerilir)

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux/Mac
python3 -m venv .venv
source .venv/bin/activate
```

### Adım 3: Gerekli Paketleri Yükleyin

```bash
pip install -r requirements.txt
```

**requirements.txt** içeriği:
```
numpy>=1.21.0
pandas>=1.3.0
matplotlib>=3.4.0
gymnasium>=0.28.0
stable-baselines3>=2.0.0
tensorboard>=2.10.0
scikit-learn>=1.0.0
```

### Adım 4: Veri Setini İndirin

UCI Household Power Consumption veri setini indirin:

```bash
# Veri seti linki
# https://archive.ics.uci.edu/ml/datasets/individual+household+electric+power+consumption
```

İndirilen `household_power_consumption.txt` dosyasını proje ana dizinine yerleştirin.

---

## 💻 Kullanım

### 1️⃣ Veri Hazırlama

Öncelikle ham veriyi temizleyin ve RL için hazırlayın:

```bash
python main.py
```

Bu script:
- Ham veriyi okur ve temizler
- Belirli bir dönem seçer (örn. Ocak 2007)
- Enerji tüketim grafiğini gösterir
- `energy_sample_clean.csv` dosyasını oluşturur

**Çıktı:**
```
📥 Veri okunuyor...
✅ Veri temizlendi. Toplam kayıt sayısı: 2049280
📊 Seçilen dönem: 2007-01-01 → 2007-01-31
Toplam kayıt: 44640
💾 RL için veri dosyası kaydedildi: energy_sample_clean.csv
```

### 2️⃣ Model Eğitimi (Basit Versiyon)

Discrete action space ile basit PPO eğitimi:

```bash
python train_agent.py
```

**Eğitim Parametreleri:**
- Toplam Adım: 500,000
- Checkpoint Frekansı: 1,000 adım
- Kaydedilen Model: `ppo_energy_agent_logged.zip`

### 3️⃣ Model Eğitimi (Gelişmiş Versiyon)

Continuous action space ve normalizasyon ile gelişmiş eğitim:

```bash
python train_agent_v2.py
```

**Gelişmiş Özellikler:**
- Continuous action space [-0.2, +0.2]
- Observation ve reward normalizasyonu
- TensorBoard logging
- Toplam Adım: 500,000
- Kaydedilen Model: `ppo_energy_agent_v2.zip`
- Kaydedilen Normalizasyon: `ppo_energy_env_norm.pkl`

**TensorBoard ile İzleme:**
```bash
tensorboard --logdir=./ppo_energy_logs/
```

Tarayıcınızda `http://localhost:6006` adresine gidin.

### 4️⃣ Model Testi ve Değerlendirme

Eğitilmiş modeli test edin ve diğer politikalarla karşılaştırın:

```bash
python test_agent.py
```

**Test Çıktısı Örneği:**
```
✅ Model başarıyla yüklendi: ppo_energy_agent_v2.zip
🚀 PPO modeli test ediliyor...
🎲 Rastgele politika test ediliyor...
⏸️ Pasif politika (bekle) test ediliyor...

✅ TEST SONUÇLARI (Continuous PPO)
PPO Toplam Enerji:      1245.67 kWh
Rastgele Politika:       1523.89 kWh
Pasif (Bekle):           1398.45 kWh

🔋 Tasarruf (Rastgeleye göre): 18.25%
💡 Tasarruf (Pasife göre):     10.93%
🏠 Konfor Koruma Oranı:        94.3%
```

### 5️⃣ Detaylı Grafik Analizi

Tüm grafikleri oluşturun ve kaydedin:

```bash
python grafik.py
```

**Oluşturulan Grafikler:**
- `plots/training_curve.png`: Eğitim eğrisi
- `plots/ppo_step_curves.png`: PPO politikası adım bazlı analiz
- `plots/random_step_curves.png`: Rastgele politika analiz
- `plots/passive_step_curves.png`: Pasif politika analiz
- `plots/policy_comparison.png`: Politika karşılaştırma grafiği
- `plots/confusion_matrix.png`: Konfor ihlal confusion matrix

### 6️⃣ Hızlı Tasarruf Karşılaştırması

Basit bir tasarruf analizi için:

```bash
python compare_agent_saving.py
```

---

## 📊 Veri Seti

### UCI Household Power Consumption Dataset

**Kaynak**: [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/individual+household+electric+power+consumption)

**Açıklama**: 
- Fransa'da bir evde 4 yıl boyunca (2006-2010) toplanan gerçek enerji tüketim verileri
- 1 dakikalık örnekleme sıklığı
- 2,075,259 ölçüm

**Kullanılan Özellikler**:

| Özellik | Açıklama | Birim |
|---------|----------|-------|
| `Global_active_power` | Ev geneli aktif güç | kW |
| `Voltage` | Ortalama voltaj | V |
| `Sub_metering_1` | Mutfak (bulaşık makinesi, fırın, mikrodalga) | Wh |
| `Sub_metering_2` | Çamaşır odası (çamaşır makinesi, kurutucu) | Wh |
| `Sub_metering_3` | Elektrikli su ısıtıcı ve klima | Wh |

**Veri Ön İşleme**:
1. Eksik değerlerin (`?`) temizlenmesi
2. Tarih ve saat bilgilerinin birleştirilmesi
3. Sayısal dönüşümler
4. Belirli bir dönemin seçilmesi (örn. Ocak 2007)
5. Normalizasyon (VecNormalize ile)

---

## 🧠 Model Detayları

### PPO (Proximal Policy Optimization)

PPO, politika gradyan yöntemlerinin geliştirilmiş bir versiyonudur ve şu avantajları sunar:

- **Stabilite**: Büyük politika güncellemelerini sınırlayarak stabil öğrenme
- **Sample Efficiency**: Veriyi daha verimli kullanma
- **Kolay Uygulama**: Basit hiperparametre ayarları
- **Güvenilirlik**: Çeşitli görevlerde tutarlı performans

### Hiperparametreler

| Parametre | Değer | Açıklama |
|-----------|-------|----------|
| `policy` | MlpPolicy | Multi-Layer Perceptron politika ağı |
| `learning_rate` | 1e-4 | Öğrenme hızı |
| `n_steps` | 2048 | Her güncelleme için toplanan adım sayısı |
| `batch_size` | 64 | Mini-batch boyutu |
| `n_epochs` | 10 | Her güncelleme için epoch sayısı |
| `gamma` | 0.99 | İndirim faktörü |
| `clip_range` | 0.2 | PPO clipping parametresi |

### Ortam Yapısı (EnergyEnv)

**State Space (Observation)**:
- **Boyut**: 4
- **Değerler**: [Voltage, Sub_metering_1, Sub_metering_2, Sub_metering_3]
- **Tip**: Continuous (sürekli)
- **Aralık**: [0, +∞)

**Action Space**:

*Discrete Versiyon*:
- **Boyut**: 5
- **Aksiyonlar**:
  - 0: Enerji %20 azalt
  - 1: Enerji %10 azalt
  - 2: Bekle (değişiklik yok)
  - 3: Enerji %10 artır
  - 4: Enerji %20 artır

*Continuous Versiyon*:
- **Boyut**: 1
- **Aralık**: [-0.2, +0.2]
- **Anlamı**: Enerji değişim oranı (örn. -0.15 = %15 azaltma)

**Reward Function**:

```python
reward = energy_saving_reward + comfort_penalty

# Enerji tasarrufu ödülü (negatif güç = daha iyi)
energy_saving_reward = -power

# Konfor cezası (eşiğin altına düşerse)
if power < base_power * comfort_threshold:
    comfort_penalty = -alpha * (base_power * comfort_threshold - power)
else:
    comfort_penalty = 0
```

**Parametreler**:
- `comfort_threshold`: 0.75 (normal gücün %75'i alt sınır)
- `alpha`: 0.2-0.5 (konfor cezası katsayısı)

### Normalizasyon

**VecNormalize** kullanılarak:
- **Observation Normalization**: Gözlemleri normalize eder (mean=0, std=1)
- **Reward Normalization**: Ödülleri normalize eder
- **Clip Observations**: Aşırı değerleri sınırlar (±10)

Bu normalizasyon, eğitim stabilitesini ve yakınsamayı önemli ölçüde iyileştirir.

---

## 📈 Sonuçlar ve Performans

### Beklenen Performans Metrikleri

Eğitilmiş PPO ajanının tipik performansı:

| Metrik | Değer | Açıklama |
|--------|-------|----------|
| **Enerji Tasarrufu (vs Rastgele)** | %15-25 | Rastgele politikaya göre tasarruf |
| **Enerji Tasarrufu (vs Pasif)** | %8-15 | Pasif politikaya göre tasarruf |
| **Konfor Koruma Oranı** | %90-95 | Konfor eşiğinin üzerinde kalma |
| **Ortalama Ödül (Eğitim Sonu)** | -1.5 ile -2.5 | Normalize edilmiş ödül değeri |
| **Eğitim Süresi** | 30-60 dakika | CPU'da 500K adım için |

### Örnek Sonuçlar

**Test Senaryosu**: 10,000 adımlık simülasyon

```
┌──────────────────┬──────────────┬──────────────┬──────────────┐
│ Politika         │ Enerji (kWh) │ Ort. Ödül    │ Konfor (%)   │
├──────────────────┼──────────────┼──────────────┼──────────────┤
│ PPO Agent        │ 1,245.67     │ -2.14        │ 94.3         │
│ Rastgele         │ 1,523.89     │ -2.87        │ 78.5         │
│ Pasif (Bekle)    │ 1,398.45     │ -2.45        │ 100.0        │
└──────────────────┴──────────────┴──────────────┴──────────────┘

Tasarruf Oranları:
  • PPO vs Rastgele: 18.25% tasarruf
  • PPO vs Pasif: 10.93% tasarruf
  
Konfor Dengesi:
  • PPO, pasif politikaya göre %10.93 daha az enerji kullanırken
    konfor oranını sadece %5.7 düşürüyor.
```

### Görsel Sonuçlar

**Eğitim Eğrisi**:
- İlk 100K adımda hızlı öğrenme
- 200K-300K adımda stabilizasyon
- 500K adımda yakınsama

**Enerji Tüketim Trendi**:
- PPO ajanı, yüksek tüketim dönemlerinde daha agresif azaltma yapar
- Düşük tüketim dönemlerinde konfor için hafif artırma yapabilir
- Genel trend: Sürekli azalan tüketim

---

## 📁 Dosya Yapısı

```
rl-energy-optimization/
│
├── 📄 README.md                          # Bu dosya
├── 📄 requirements.txt                   # Python bağımlılıkları
├── 📄 LICENSE                            # Lisans dosyası
│
├── 📊 household_power_consumption.txt    # Ham veri seti (indirilmeli)
├── 📊 energy_sample_clean.csv            # Temizlenmiş veri (main.py ile oluşturulur)
│
├── 🐍 main.py                            # Veri hazırlama scripti
├── 🐍 rl_env.py                          # RL ortam tanımı (EnergyEnv)
├── 🐍 train_agent.py                     # Basit PPO eğitimi (discrete)
├── 🐍 train_agent_v2.py                  # Gelişmiş PPO eğitimi (continuous + norm)
├── 🐍 test_agent.py                      # Model test ve karşılaştırma
├── 🐍 compare_agent_saving.py            # Hızlı tasarruf analizi
├── 🐍 grafik.py                          # Detaylı grafik oluşturma
│
├── 🤖 ppo_energy_agent_logged.zip        # Eğitilmiş model (discrete)
├── 🤖 ppo_energy_agent_v2.zip            # Eğitilmiş model (continuous)
├── 📦 ppo_energy_env_norm.pkl            # Normalizasyon istatistikleri
│
├── 📁 ppo_energy_logs/                   # TensorBoard logları
│   ├── progress.csv                      # Eğitim metrikleri (CSV)
│   └── events.out.tfevents.*             # TensorBoard event dosyaları
│
├── 📁 plots/                             # Oluşturulan grafikler
│   ├── training_curve.png
│   ├── ppo_step_curves.png
│   ├── random_step_curves.png
│   ├── passive_step_curves.png
│   ├── policy_comparison.png
│   └── confusion_matrix.png
│
├── 📁 .venv/                             # Python sanal ortamı (opsiyonel)
└── 📁 __pycache__/                       # Python cache dosyaları
```

### Dosya Açıklamaları

#### Ana Scriptler

- **`main.py`**: Ham veriyi okur, temizler ve RL için hazırlar. İlk çalıştırılması gereken script.

- **`rl_env.py`**: Gymnasium standardında RL ortamını tanımlar. `EnergyEnv` sınıfı burada bulunur.

- **`train_agent.py`**: Discrete action space ile basit PPO eğitimi yapar. Yeni başlayanlar için uygundur.

- **`train_agent_v2.py`**: Continuous action space, normalizasyon ve gelişmiş logging ile PPO eğitimi. Daha iyi performans için önerilir.

- **`test_agent.py`**: Eğitilmiş modeli yükler ve PPO, rastgele, pasif politikaları karşılaştırır.

- **`compare_agent_saving.py`**: Hızlı tasarruf analizi için basitleştirilmiş test scripti.

- **`grafik.py`**: Tüm grafikleri oluşturur ve `plots/` klasörüne kaydeder. Detaylı analiz için kullanılır.

#### Model Dosyaları

- **`ppo_energy_agent_logged.zip`**: Discrete action space ile eğitilmiş model.

- **`ppo_energy_agent_v2.zip`**: Continuous action space ile eğitilmiş model (önerilen).

- **`ppo_energy_env_norm.pkl`**: VecNormalize istatistikleri (test sırasında gerekli).

---

## 🔧 Gelişmiş Kullanım

### Hiperparametre Ayarlama

`train_agent_v2.py` içinde PPO parametrelerini değiştirebilirsiniz:

```python
model = PPO(
    policy="MlpPolicy",
    env=env,
    learning_rate=1e-4,        # Öğrenme hızını değiştirin
    n_steps=2048,              # Adım sayısını artırın/azaltın
    batch_size=64,             # Batch size'ı ayarlayın
    n_epochs=10,               # Epoch sayısını değiştirin
    gamma=0.99,                # Discount factor
    tensorboard_log="./ppo_energy_logs/"
)
```

### Konfor Eşiği Ayarlama

`rl_env.py` veya eğitim scriptlerinde:

```python
env = ContinuousEnergyEnv(
    data_path="energy_sample_clean.csv",
    comfort_threshold=0.75,    # 0.6-0.9 arası deneyin
    alpha=0.2                  # Konfor cezası katsayısı (0.1-2.0)
)
```

- **Düşük `comfort_threshold`** (örn. 0.6): Daha agresif enerji tasarrufu, daha az konfor
- **Yüksek `comfort_threshold`** (örn. 0.9): Daha fazla konfor, daha az tasarruf
- **Düşük `alpha`** (örn. 0.1): Konfor ihlallerine daha toleranslı
- **Yüksek `alpha`** (örn. 2.0): Konfor ihlallerine çok duyarlı

### Farklı Veri Dönemleri

`main.py` içinde farklı tarih aralıkları seçebilirsiniz:

```python
# Örnek: Tüm 2007 yılı
mask = (data['DateTime'] >= '2007-01-01') & (data['DateTime'] < '2008-01-01')

# Örnek: Yaz ayları (Haziran-Ağustos 2007)
mask = (data['DateTime'] >= '2007-06-01') & (data['DateTime'] < '2007-09-01')

# Örnek: Kış ayları (Aralık-Şubat)
mask = ((data['DateTime'] >= '2007-12-01') & (data['DateTime'] < '2008-03-01'))
```

### Custom Reward Function

`rl_env.py` içinde `step()` fonksiyonunu özelleştirebilirsiniz:

```python
# Örnek: Zaman bazlı ödül (gece daha fazla tasarruf)
hour = self.data.iloc[self.index]['DateTime'].hour
if 0 <= hour < 6:  # Gece saatleri
    energy_reward = -power * 1.5  # Daha yüksek ödül
else:
    energy_reward = -power

# Örnek: Pik saat cezası
if 17 <= hour < 21:  # Akşam pik saatleri
    energy_reward = -power * 0.5  # Daha düşük ödül (tasarruf daha önemli)
```

---

## 🤝 Katkıda Bulunma

Katkılarınızı bekliyoruz! Projeye katkıda bulunmak için:

1. **Fork** edin
2. Yeni bir **branch** oluşturun (`git checkout -b feature/amazing-feature`)
3. Değişikliklerinizi **commit** edin (`git commit -m 'feat: Add amazing feature'`)
4. Branch'inizi **push** edin (`git push origin feature/amazing-feature`)
5. **Pull Request** açın

### Katkı Alanları

- 🐛 Bug düzeltmeleri
- ✨ Yeni özellikler (örn. farklı RL algoritmaları)
- 📚 Dokümantasyon iyileştirmeleri
- 🧪 Test coverage artırma
- 🎨 Görselleştirme geliştirmeleri
- 🌐 Çoklu dil desteği

### Kod Standartları

- PEP 8 Python stil kılavuzuna uyun
- Fonksiyonlar için docstring ekleyin
- Anlamlı değişken isimleri kullanın
- Commit mesajlarında [Conventional Commits](https://www.conventionalcommits.org/) kullanın

---

## 📜 Lisans

Bu proje MIT Lisansı altında lisanslanmıştır. Detaylar için [LICENSE](LICENSE) dosyasına bakın.

```
MIT License

Copyright (c) 2024 [Your Name]

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 📞 İletişim

**Proje Sahibi**: [Your Name]

- 📧 Email: your.email@example.com
- 💼 LinkedIn: [linkedin.com/in/yourprofile](https://linkedin.com/in/yourprofile)
- 🐙 GitHub: [@yourusername](https://github.com/yourusername)
- 🌐 Website: [yourwebsite.com](https://yourwebsite.com)

**Proje Linki**: [https://github.com/yourusername/rl-energy-optimization](https://github.com/yourusername/rl-energy-optimization)

---

## 🙏 Teşekkürler

Bu proje aşağıdaki açık kaynak projeleri ve kaynakları kullanmaktadır:

- **[Stable-Baselines3](https://stable-baselines3.readthedocs.io/)**: RL algoritmaları için
- **[Gymnasium](https://gymnasium.farama.org/)**: RL ortam standardı için
- **[UCI Machine Learning Repository](https://archive.ics.uci.edu/)**: Veri seti için
- **[OpenAI](https://openai.com/)**: RL araştırmaları için ilham

### Referanslar

1. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms. arXiv preprint arXiv:1707.06347.

2. Dua, D. and Graff, C. (2019). UCI Machine Learning Repository [http://archive.ics.uci.edu/ml]. Irvine, CA: University of California, School of Information and Computer Science.

3. Raffin, A., Hill, A., Gleave, A., Kanervisto, A., Ernestus, M., & Dormann, N. (2021). Stable-baselines3: Reliable reinforcement learning implementations. Journal of Machine Learning Research, 22(268), 1-8.

---

## 📊 İstatistikler

![GitHub stars](https://img.shields.io/github/stars/yourusername/rl-energy-optimization?style=social)
![GitHub forks](https://img.shields.io/github/forks/yourusername/rl-energy-optimization?style=social)
![GitHub issues](https://img.shields.io/github/issues/yourusername/rl-energy-optimization)
![GitHub pull requests](https://img.shields.io/github/issues-pr/yourusername/rl-energy-optimization)

---

## 🗺️ Roadmap

### v1.0 (Mevcut)
- ✅ PPO ile temel enerji optimizasyonu
- ✅ Discrete ve continuous action spaces
- ✅ Konfor dengeli ödül fonksiyonu
- ✅ TensorBoard entegrasyonu
- ✅ Detaylı görselleştirme

### v1.1 (Planlanan)
- 🔲 Farklı RL algoritmaları (SAC, TD3, A2C)
- 🔲 Multi-agent ortam (birden fazla ev)
- 🔲 Gerçek zamanlı veri entegrasyonu
- 🔲 Web dashboard (Streamlit/Dash)
- 🔲 Docker containerization

### v2.0 (Gelecek)
- 🔲 Derin Q-Network (DQN) implementasyonu
- 🔲 Transfer learning (farklı evler arası)
- 🔲 Hava durumu verisi entegrasyonu
- 🔲 Enerji fiyat optimizasyonu
- 🔲 IoT cihaz entegrasyonu
- 🔲 Mobile app

---

## ❓ SSS (Sık Sorulan Sorular)

### S: Eğitim ne kadar sürer?
**C**: CPU'da 500K adım için yaklaşık 30-60 dakika. GPU kullanırsanız bu süre 10-15 dakikaya düşebilir.

### S: Hangi Python versiyonunu kullanmalıyım?
**C**: Python 3.8 veya üzeri önerilir. Python 3.10 ile test edilmiştir.

### S: Veri seti nerede?
**C**: UCI Machine Learning Repository'den indirmeniz gerekir. Link README'de mevcuttur.

### S: Modeli kendi verilerimle eğitebilir miyim?
**C**: Evet! Veri formatını `household_power_consumption.txt` ile aynı yapıda hazırlayın ve `main.py` ile işleyin.

### S: Gerçek bir evde kullanabilir miyim?
**C**: Bu proje bir simülasyondur. Gerçek dünya uygulaması için IoT cihazları ve güvenlik önlemleri gerekir.

### S: Neden PPO kullanıldı?
**C**: PPO, stabil, sample-efficient ve kolay ayarlanabilir bir algoritmadır. Enerji optimizasyonu gibi sürekli kontrol problemleri için uygundur.

### S: Konfor eşiğini nasıl ayarlamalıyım?
**C**: 0.75 iyi bir başlangıç noktasıdır. Daha fazla tasarruf için 0.6-0.7, daha fazla konfor için 0.8-0.9 deneyin.

---

<div align="center">

**⭐ Projeyi beğendiyseniz yıldız vermeyi unutmayın! ⭐**

Made with ❤️ and 🤖 by [Your Name]

</div>
