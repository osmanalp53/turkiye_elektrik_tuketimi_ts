import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from statsmodels.tsa.seasonal import STL

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data" / "processed" / "daily_consumption.parquet"
FIG = BASE / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Veri
df = pd.read_parquet(DATA)
series = df["y"]

# STL decomposition
stl = STL(series, period=365, robust=True)
result = stl.fit()

residual = result.resid

# Z-score based anomaly detection on residuals
z_scores = (residual - residual.mean()) / residual.std()
threshold = 3

anomalies = np.abs(z_scores) > threshold

# Anomaly dataframe
anomaly_df = df.copy()
anomaly_df["residual"] = residual
anomaly_df["z_score"] = z_scores
anomaly_df["anomaly"] = anomalies

# Save anomalies
anomaly_df.to_csv(BASE / "reports" / "anomalies.csv")

# Plot
plt.figure(figsize=(14,4))
plt.plot(series, label="Günlük Tüketim", alpha=0.7)
plt.scatter(
    series.index[anomalies],
    series[anomalies],
    color="red",
    label="Anomali",
    s=20
)
plt.legend()
plt.title("STL Tabanlı Anomali Tespiti (Residual + Z-score)")
plt.tight_layout()
plt.savefig(FIG / "09_anomaly_detection.png", dpi=150)
plt.close()

print(f"Toplam anomali sayısı: {anomalies.sum()}")
print("✅ Anomali tespiti tamamlandı")
