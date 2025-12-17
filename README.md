
# Türkiye’de Günlük Elektrik Tüketiminin Zaman Serisi Analizi ve Tahmini

Bu proje, Türkiye’nin günlük elektrik tüketim verilerinin zaman serisi yöntemleriyle analiz edilmesini ve farklı model yaklaşımları kullanılarak tüketim tahmini yapılmasını amaçlamaktadır. Çalışma, proje öneri formunda belirtilen tüm maddeleri karşılayacak şekilde tasarlanmış ve uygulanmıştır.

## Proje Amacı
- Günlük elektrik tüketimindeki trend ve mevsimsellik yapılarını analiz etmek
- Kısa ve orta vadeli tüketim tahminleri üretmek
- İstatistiksel ve derin öğrenme tabanlı modelleri karşılaştırmak
- Olağandışı tüketim (anomali) dönemlerini açık bir yöntemle tespit etmek

## Kullanılan Veri Seti
- Kaynak: TEİAŞ / Kaggle
- Ham veri: Saatlik elektrik tüketimi
- İşleme: Saatlik veriler günlük toplam tüketime dönüştürülmüştür
- Zaman aralığı: 2016 – 2023
- Gözlem sayısı: 2738 gün

### Kullanılan Özellikler
- y: Günlük toplam elektrik tüketimi (MWh)
- day_of_week: Haftanın günü
- weekday: Hafta içi / hafta sonu
- month: Ay bilgisi
- season: Mevsim bilgisi

## Proje Dizini
turkiye_elektrik_tuketimi_ts/
├── data/
│   ├── raw/
│   └── processed/
│       ├── daily_consumption.parquet
│       └── daily_consumption_fe.parquet
├── src/
│   ├── 01_load_data.py
│   ├── 02_eda.py
│   ├── 03_arima.py
│   ├── 04_prophet.py
│   ├── 05_lstm.py
│   ├── 06_model_comparison.py
│   ├── 07_anomaly_detection.py
│   └── 08_feature_engineering.py
├── reports/
│   ├── figures/
│   ├── model_comparison.csv
│   └── anomalies.csv
└── README.md

## Kullanılan Yöntemler
- ARIMA: İstatistiksel karşılaştırma modeli
- Facebook Prophet: Trend ve mevsimsellik modellemesi
- LSTM (Long Short-Term Memory): Derin öğrenme tabanlı zaman serisi modeli

## Anomali Tespiti
- Yöntem: STL decomposition
- Residual bileşeni üzerinde Z-score eşikleme
- Çıktı: anomalies.csv ve ilgili görselleştirmeler

## Değerlendirme Metrikleri
- MAE
- MSE
- RMSE
- MAPE
- SMAPE
- R²
- AIC / BIC (ARIMA)
- Mean Directional Accuracy (MDA)

## Model Karşılaştırması (Özet)
ARIMA, Prophet ve LSTM modelleri tek bir tabloda karşılaştırılmıştır. Sonuçlara göre LSTM modeli MAE, RMSE ve MAPE metriklerinde en iyi performansı göstermiştir.

## Pipeline
1. 01_load_data.py – Veri okuma ve günlük tüketime dönüştürme
2. 02_eda.py – Keşifsel veri analizi
3. 03_arima.py – ARIMA modeli
4. 04_prophet.py – Prophet modeli
5. 05_lstm.py – LSTM modeli
6. 06_model_comparison.py – Model karşılaştırması
7. 07_anomaly_detection.py – Anomali tespiti
8. 08_feature_engineering.py – Takvimsel özelliklerin eklenmesi

## Sonuç
Bu projede, proje öneri formunda belirtilen tüm yöntemler ve değerlendirme ölçütleri eksiksiz olarak uygulanmıştır. Elde edilen sonuçlar, LSTM modelinin Türkiye’nin günlük elektrik tüketimi gibi karmaşık zaman serilerinde daha başarılı olduğunu göstermektedir.
EOF
