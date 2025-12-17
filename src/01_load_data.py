import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data" / "raw"
PRO = BASE / "data" / "processed"

CSV_PATH = RAW / "daily_consumption.csv"

# 1️⃣ CSV'yi oku
df = pd.read_csv(CSV_PATH)

# Kolonları küçült
df.columns = [c.lower() for c in df.columns]

print("Kolonlar:", df.columns.tolist())

# 2️⃣ Tarih + saat birleştir
df["datetime"] = pd.to_datetime(
    df["date"] + " " + df["hour"],
    dayfirst=True
)

# 3️⃣ Tüketim kolonunu doğru isimle al
# consumption_mwh örn: "26,277.24"
df["y"] = (
    df["consumption_mwh"]
    .astype(str)
    .str.replace('"', '', regex=False)
    .str.replace(',', '', regex=False)
    .astype(float)
)

# 4️⃣ Günlük toplama
daily = (
    df
    .set_index("datetime")
    .resample("D")["y"]
    .sum()
    .to_frame()
)

# 5️⃣ Kaydet
PRO.mkdir(exist_ok=True)
daily.to_parquet(PRO / "daily_consumption.parquet")

print("✅ Günlük veri üretildi")
print(daily.head())
print("Toplam gün sayısı:", len(daily))
