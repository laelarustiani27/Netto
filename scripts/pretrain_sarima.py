"""
Script sekali-jalan: fit SARIMA dari data Excel, simpan sarima_model.pkl
Jalankan dari root project:
  python scripts/pretrain_sarima.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from app.services.data_loader import load_sales_data
from app.services.sarima import SARIMA

print("=== Pre-training SARIMA ===")
df = load_sales_data()
print(f"Data loaded: {len(df)} rows | {df['ds'].min().date()} → {df['ds'].max().date()}")

# pretrain menggunakan kolom 'ds' dan 'y' saja
df_sarima = df[['ds', 'y']].copy()

SARIMA.pretrain(df_sarima)
print("=== Pre-training SARIMA SELESAI ===")
