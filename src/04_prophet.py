import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from prophet import Prophet

BASE = Path(__file__).resolve().parents[1]
# GÜNCELLEME: Özellik mühendisliği yapılmış veriyi okumak için yol değişti
DATA = BASE / "data" / "processed" / "daily_consumption_fe.parquet" 
FIG = BASE / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Veri oku
df = pd.read_parquet(DATA).reset_index()
# GÜNCELLEME: df.columns = ["ds", "y"] yerine rename kullanıldı, 
# çünkü df'te artık 'weekday' gibi başka kolonlar da var.
df.rename(columns={"datetime": "ds", "y": "y"}, inplace=True) 

# Prophet modeli
model = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=True,
    daily_seasonality=False
)

# GÜNCELLEME: 'weekday' dışsal düzenleyicisini ekle
# weekday (0: hafta sonu, 1: hafta içi)
model.add_regressor('weekday') 

# Model fit (Eğitim)
# df, artık ds, y, weekday, month, season gibi kolonları içeriyor
model.fit(df) 

# 90 günlük tahmin
future = model.make_future_dataframe(periods=90)

# GÜNCELLEME: future dataframe'e 'weekday' kolonu üretilerek eklenmeli, 
# çünkü tahmin yaparken modelin bu regressor'ın gelecekteki değerine ihtiyacı var.
future["weekday"] = (future["ds"].dt.dayofweek < 5).astype(int)

# Tahmin
forecast = model.predict(future)

# 1️⃣ Tahmin grafiği
fig1 = model.plot(forecast)
# Başlık güncellendi
plt.title("Prophet (Weekday Regressor ile) ile Elektrik Tüketimi Tahmini") 
fig1.savefig(FIG / "06_prophet_forecast.png", dpi=150)
plt.close()

# 2️⃣ Bileşenler (trend, mevsimsellik)
fig2 = model.plot_components(forecast)
fig2.savefig(FIG / "07_prophet_components.png", dpi=150)
plt.close()

print("✅ Prophet (Regressor eklendi) tamamlandı")