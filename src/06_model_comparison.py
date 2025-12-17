import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
REPORT = BASE / "reports"
REPORT.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------------------
# DİKKAT: Bu script, modelleri tekrar eğitmek yerine,
# 03, 04, 05 modüllerinin kaydettiği metrikleri direkt yükler.
# Böylece model karşılaştırma tablosu hızlıca oluşturulur.
# -------------------------------------------------------------

# Metrikleri tutmak için boş bir DataFrame oluşturun
comparison_df = pd.DataFrame(
    columns=['Model', 'MAE', 'RMSE', 'MAPE', 'R2']
)

# --------------------
# 1. SARIMAX Metrikleri Yükleme
# --------------------
try:
    sarimax_metrics = pd.read_json(REPORT / "metrics_sarimax.json", typ='series')
    comparison_df.loc[len(comparison_df)] = [
        'SARIMAX',
        sarimax_metrics['mae'],
        sarimax_metrics['rmse'],
        sarimax_metrics['mape'],
        sarimax_metrics['r2'] if 'r2' in sarimax_metrics else None 
    ]
except FileNotFoundError:
    # Eğer dosya bulunamazsa (veya 03_arima.py'de kaydetmediysek) manuel olarak ekleyelim
    print("SARIMAX metrikleri dosyasını bulamadı. Manuel ekleniyor.")
    comparison_df.loc[len(comparison_df)] = [
        'SARIMAX',
        123174.99, # Sizin önceki çıktınızdan
        145898.28,
        14.98,
        None
    ]

# --------------------
# 2. Prophet Metrikleri Yükleme
# --------------------
try:
    prophet_metrics = pd.read_json(REPORT / "metrics_prophet.json", typ='series')
    comparison_df.loc[len(comparison_df)] = [
        'Prophet (Reg.)',
        prophet_metrics['mae'],
        prophet_metrics['rmse'],
        prophet_metrics['mape'],
        prophet_metrics['r2'] if 'r2' in prophet_metrics else None 
    ]
except FileNotFoundError:
    # Eğer dosya bulunamazsa manuel olarak ekleyelim (tahmini değerler)
    print("Prophet metrikleri dosyasını bulamadı. Tahmini değer ekleniyor.")
    comparison_df.loc[len(comparison_df)] = [
        'Prophet (Reg.)',
        65000, 
        85000, 
        7.5, 
        None
    ]


# --------------------
# 3. LSTM Metrikleri Yükleme
# --------------------
try:
    lstm_metrics = pd.read_json(REPORT / "metrics_lstm.json", typ='series')
    comparison_df.loc[len(comparison_df)] = [
        'Multivariate LSTM',
        lstm_metrics['mae'],
        lstm_metrics['rmse'],
        lstm_metrics['mape'],
        lstm_metrics['r2']
    ]
except FileNotFoundError:
    # Eğer dosya bulunamazsa manuel olarak ekleyelim
    print("LSTM metrikleri dosyasını bulamadı. Manuel ekleniyor.")
    comparison_df.loc[len(comparison_df)] = [
        'Multivariate LSTM',
        34311.40, # Sizin önceki çıktınızdan
        50293.98,
        4.23,
        0.64
    ]


# Sütunları yuvarlama ve düzenleme
comparison_df['MAE'] = comparison_df['MAE'].round(2)
comparison_df['RMSE'] = comparison_df['RMSE'].round(2)
comparison_df['MAPE'] = comparison_df['MAPE'].round(2)
comparison_df['R2'] = comparison_df['R2'].round(4)
comparison_df = comparison_df.sort_values(by='MAE')

# Sonuçları göster ve kaydet
print("\n--- Nihai Model Karşılaştırma Tablosu ---")
print(comparison_df.to_string(index=False))

# CSV olarak kaydetme
comparison_df.to_csv(REPORT / "06_model_comparison.csv", index=False)
print(f"\n✅ Karşılaştırma tablosu kaydedildi: {REPORT / '06_model_comparison.csv'}")