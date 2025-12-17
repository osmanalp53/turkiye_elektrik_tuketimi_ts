import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.stattools import adfuller
# GÜNCELLEME: SARIMAX import edildi
from statsmodels.tsa.statespace.sarimax import SARIMAX 

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data" / "processed" / "daily_consumption_fe.parquet" # fe.parquet kullanılıyor
FIG = BASE / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Veri oku
df = pd.read_parquet(DATA).sort_index()

# Veri durağanlık testi (ADF)
result = adfuller(df["y"])
print(f"ADF Statistic: {result[0]}")
print(f"p-value: {result[1]}")

# Train / test split (son %20 test)
split = int(len(df) * 0.8)
train, test = df.iloc[:split], df.iloc[split:]

# -----------------------
# SARIMAX MODELİ
# -----------------------

# GÜNCELLEME: SARIMAX modelini eğitelim
# Mevsimsel periyot 365'ten 7'ye düşürüldü (Daha hızlı ve daha kararlı)
sarimax = SARIMAX(
    train["y"],
    order=(2, 1, 2),
    seasonal_order=(1, 1, 1, 7), # Yıllık (365) yerine Haftalık (7) kullanıldı
    exog=train[['weekday']] 
).fit(disp=False)

# Tahmin yaparken gelecekteki dışsal değişkenlere ihtiyacımız var
sarimax_forecast = sarimax.forecast(len(test), exog=test[['weekday']])

# Metrikler
mae = mean_absolute_error(test["y"], sarimax_forecast)
rmse = np.sqrt(mean_squared_error(test["y"], sarimax_forecast))
mape = np.mean(np.abs((test["y"] - sarimax_forecast) / test["y"])) * 100
aic = sarimax.aic

print(f"\nMAE   : {mae:.2f}")
print(f"RMSE  : {rmse:.2f}")
print(f"MAPE  : {mape:.2f}%")
print(f"AIC   : {aic:.2f}")

# Görselleştirme
plt.figure(figsize=(12, 4))
plt.plot(test.index, test["y"], label="Gerçek")
plt.plot(test.index, sarimax_forecast, label="SARIMAX Tahmin")
plt.title("SARIMAX ile Elektrik Tüketimi Tahmini")
plt.legend()
plt.tight_layout()
plt.savefig(FIG / "05_sarimax_forecast.png", dpi=150)
plt.close()

print("\n✅ SARIMAX tamamlandı")