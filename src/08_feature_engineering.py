import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DATA_IN = BASE / "data" / "processed" / "daily_consumption.parquet"
DATA_OUT = BASE / "data" / "processed" / "daily_consumption_fe.parquet"

# Veri oku
df = pd.read_parquet(DATA_IN)

# Zaman özellikleri
df["day_of_week"] = df.index.dayofweek # 0=Mon, 6=Sun
df["weekday"] = (df["day_of_week"] < 5).astype(int)
df["month"] = df.index.month

# Mevsim tanımı
def get_season(month):
    if month in [12, 1, 2]:
        return "Winter"
    elif month in [3, 4, 5]:
        return "Spring"
    elif month in [6, 7, 8]:
        return "Summer"
    else:
        return "Autumn"

df["season"] = df["month"].apply(get_season)

# GÜNCELLEME: 5️⃣ Döngüsel Özellik Kodlaması (Sin/Cos)
# Ay için (Periyot 12)
df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

# Haftalık döngü için (Periyot 7)
df["day_of_week_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
df["day_of_week_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

# Kaydet
df.to_parquet(DATA_OUT)

print("✅ Feature engineering tamamlandı")
# Eklenen kolonlar listesi güncellendi
print("Eklenen kolonlar:", ["day_of_week", "weekday", "month", "season", "month_sin", "month_cos", "day_of_week_sin", "day_of_week_cos"])