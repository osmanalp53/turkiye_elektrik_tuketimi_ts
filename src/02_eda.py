import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from statsmodels.tsa.seasonal import seasonal_decompose

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data" / "processed" / "daily_consumption.parquet"
FIG = BASE / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Veri oku
df = pd.read_parquet(DATA)
df = df.sort_index()

# 1️⃣ Zaman serisi grafiği
plt.figure(figsize=(12,4))
df["y"].plot()
plt.title("Türkiye Günlük Elektrik Tüketimi (MWh)")
plt.xlabel("Tarih")
plt.ylabel("Tüketim")
plt.tight_layout()
plt.savefig(FIG / "01_daily_series.png", dpi=150)
plt.close()

# 2️⃣ Aylık ortalama
monthly = df["y"].resample("M").mean()
plt.figure(figsize=(12,4))
monthly.plot()
plt.title("Aylık Ortalama Elektrik Tüketimi")
plt.xlabel("Tarih")
plt.ylabel("Ortalama Tüketim")
plt.tight_layout()
plt.savefig(FIG / "02_monthly_mean.png", dpi=150)
plt.close()

# 3️⃣ Haftalık ortalama
weekly = df["y"].resample("W").mean()
plt.figure(figsize=(12,4))
weekly.plot()
plt.title("Haftalık Ortalama Elektrik Tüketimi")
plt.xlabel("Tarih")
plt.ylabel("Ortalama Tüketim")
plt.tight_layout()
plt.savefig(FIG / "03_weekly_mean.png", dpi=150)
plt.close()

# 4️⃣ Trend / Mevsimsellik ayrıştırma
decomp = seasonal_decompose(df["y"], model="additive", period=365)
fig = decomp.plot()
fig.set_size_inches(12,8)
plt.tight_layout()
plt.savefig(FIG / "04_decomposition.png", dpi=150)
plt.close()

print("✅ EDA tamamlandı, grafikler üretildi.")
