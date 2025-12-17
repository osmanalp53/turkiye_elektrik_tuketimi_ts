import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from keras.models import Sequential
from keras.layers import LSTM, Dense

BASE = Path(__file__).resolve().parents[1]
# GÜNCELLEME: Özellik mühendisliği yapılmış veriyi oku
DATA = BASE / "data" / "processed" / "daily_consumption_fe.parquet" 
FIG = BASE / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Veri oku
df = pd.read_parquet(DATA).sort_index()

# GÜNCELLEME: Özellikleri seç ve One-Hot Encoding yap
# Tüketim (y), Haftanın Günü (weekday) ve Ay (month) dahil edildi.
data = df[['y', 'weekday', 'month']].copy()
data = pd.get_dummies(data, columns=['month'], drop_first=True) 
values = data.values

# Ölçekleme
scaler = MinMaxScaler()
scaled = scaler.fit_transform(values)

# GÜNCELLEME: Sliding window - Çok değişkenli (multivariate)
def create_sequences(data, window=30):
    X, y = [], []
    for i in range(len(data) - window):
        # X: (window gün x N_features) geçmiş verisi
        X.append(data[i:i+window, :]) 
        # y: Sadece tüketim değerinin (ilk kolon, index 0) bir sonraki günü
        y.append(data[i+window, 0]) 
    # y'yi (N, 1) şekline getir
    return np.array(X), np.array(y).reshape(-1, 1) 

WINDOW = 30
X, y = create_sequences(scaled, WINDOW)

# N_FEATURES'ı belirle
N_FEATURES = X.shape[2] 

# Train / test split
split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# LSTM model
model = Sequential([
    # GÜNCELLEME: input_shape artık (WINDOW, N_FEATURES)
    LSTM(64, input_shape=(WINDOW, N_FEATURES)), 
    Dense(1)
])

model.compile(optimizer="adam", loss="mse")
model.fit(X_train, y_train, epochs=10, batch_size=32, verbose=1)

# Tahmin
pred_scaled = model.predict(X_test)

# GÜNCELLEME: Inverse transform (ters ölçekleme) - Sadece 'y' için
# Ölçekleyici, fit_transform işleminde kullandığımız tüm özellik sayısını bekler.
dummy_array = np.zeros((len(pred_scaled), scaler.n_features_in_)) 
dummy_array[:, 0] = pred_scaled.flatten() # Tahmin edilen y'yi ilk kolona koy
pred = scaler.inverse_transform(dummy_array)[:, 0] # Inverse transform yap ve sadece y'yi al

# y_true için de aynı işlemi yapmalıyız
dummy_true = np.zeros((len(y_test), scaler.n_features_in_)) 
dummy_true[:, 0] = y_test.flatten()
y_true = scaler.inverse_transform(dummy_true)[:, 0]

# -------------------------------
# 🔹 EK METRİKLER (AYNI KALDI)
# -------------------------------

def mean_directional_accuracy(y_true, y_pred):
    true_diff = np.sign(np.diff(y_true.flatten()))
    pred_diff = np.sign(np.diff(y_pred.flatten()))
    return np.mean(true_diff == pred_diff)

# Mevcut metrikler
mae = mean_absolute_error(y_true, pred)
mse = mean_squared_error(y_true, pred)
rmse = np.sqrt(mse)

# Yeni metrikler
mape = np.mean(np.abs((y_true - pred) / y_true)) * 100
smape = 100 * np.mean(
    2 * np.abs(pred - y_true) / (np.abs(y_true) + np.abs(pred))
)
r2 = r2_score(y_true, pred)
mda = mean_directional_accuracy(y_true, pred)

print(f"MAE   : {mae:.2f}")
print(f"RMSE  : {rmse:.2f}")
print(f"MAPE  : {mape:.2f}%")
print(f"SMAPE : {smape:.2f}%")
print(f"R²    : {r2:.4f}")
print(f"MDA   : {mda:.4f}")

# -------------------------------
# Görselleştirme (AYNI KALDI)
# -------------------------------
plt.figure(figsize=(12,4))
plt.plot(y_true, label="Gerçek")
plt.plot(pred, label="LSTM Tahmin")
plt.legend()
plt.title("Multivariate LSTM (Takvim Özellikli) ile Elektrik Tüketimi Tahmini") # <-- Başlık Güncellendi
plt.tight_layout()
plt.savefig(FIG / "08_lstm_forecast.png", dpi=150)
plt.close()

print("✅ Multivariate LSTM tamamlandı")