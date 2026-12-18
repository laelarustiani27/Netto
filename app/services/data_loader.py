"""
data_loader.py

Modul untuk membaca & mem-parsing file Excel penjualan minuman
(Report_Sales_minuman_2025-2026_timeseries.xlsx) menjadi format
DataFrame yang siap digunakan oleh Prophet maupun SARIMA.

Skema Excel (Sheet: 'Report Sales Gabungan'):
  Tanggal                    : str  'DD-MM-YYYY'
  Gross_Sales                : int
  Diskon_Loyalty_Card_Promo  : int
  Diskon_Online              : int
  Refund                     : int
  Nett_Sales                 : int   ← TARGET utama
  Jumlah_Transaksi           : int
  Net_Revenue                : int
"""

import os
from typing import Any

import numpy as np
import pandas as pd

# Lokasi default file Excel (root project)
DEFAULT_EXCEL_PATH = os.path.join(
    os.path.dirname(__file__),      # app/services/
    '..', '..', 'Report_Sales_minuman_2025-2026_timeseries.xlsx'
)
DEFAULT_EXCEL_PATH = os.path.normpath(DEFAULT_EXCEL_PATH)

SHEET_NAME = 'Report Sales Gabungan'

# Kolom-kolom yang dipakai oleh Prophet sebagai extra regressors
REGRESSOR_COLS = [
    'Diskon_Loyalty_Card_Promo',
    'Diskon_Online',
    'Refund',
    'Jumlah_Transaksi',
]

NUMERIC_COLS = [
    'Gross_Sales',
    'Diskon_Loyalty_Card_Promo',
    'Diskon_Online',
    'Refund',
    'Nett_Sales',
    'Jumlah_Transaksi',
    'Net_Revenue',
]


def read_sales_source(excel_path: str = None) -> pd.DataFrame:
    """Read the source worksheet once so auditing and model loading can share it."""
    path = excel_path or DEFAULT_EXCEL_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(f"File Excel tidak ditemukan: '{path}'")
    return pd.read_excel(path, sheet_name=SHEET_NAME)


def inspect_sales_dataset(
    excel_path: str = None,
    raw_data: pd.DataFrame = None,
) -> dict[str, Any]:
    """Return a read-only quality report for the source worksheet."""
    path = excel_path or DEFAULT_EXCEL_PATH
    raw = raw_data if raw_data is not None else read_sales_source(path)
    required_cols = ['Tanggal', 'Nett_Sales'] + REGRESSOR_COLS
    missing_columns = [column for column in required_cols if column not in raw.columns]
    if missing_columns:
        raise ValueError(f"Kolom berikut tidak ditemukan di sheet: {missing_columns}")

    dates = pd.to_datetime(raw['Tanggal'], format='%d-%m-%Y', errors='coerce')
    valid_dates = dates.dropna()
    expected_dates = pd.date_range(valid_dates.min(), valid_dates.max(), freq='D') if len(valid_dates) else pd.DatetimeIndex([])
    missing_dates = expected_dates.difference(pd.DatetimeIndex(valid_dates.unique()))

    missing_values: dict[str, int] = {}
    invalid_numeric: dict[str, int] = {}
    non_finite: dict[str, int] = {}
    negative_values: dict[str, int] = {}
    iqr_outliers: dict[str, int] = {}

    for column in NUMERIC_COLS:
        if column not in raw.columns:
            continue
        source = raw[column]
        numeric = pd.to_numeric(source, errors='coerce')
        missing_values[column] = int(source.isna().sum())
        invalid_numeric[column] = int((source.notna() & numeric.isna()).sum())
        finite = numeric.dropna()
        non_finite[column] = int((~np.isfinite(finite.to_numpy(dtype=float))).sum())
        negative_values[column] = int((finite < 0).sum())
        finite_values = finite[np.isfinite(finite.to_numpy(dtype=float))]
        if len(finite_values):
            q1 = float(finite_values.quantile(0.25))
            q3 = float(finite_values.quantile(0.75))
            spread = q3 - q1
            iqr_outliers[column] = int(((finite_values < q1 - 1.5 * spread) | (finite_values > q3 + 1.5 * spread)).sum())
        else:
            iqr_outliers[column] = 0

    formula = None
    formula_columns = {'Gross_Sales', 'Diskon_Loyalty_Card_Promo', 'Diskon_Online', 'Refund', 'Nett_Sales'}
    if formula_columns.issubset(raw.columns):
        numeric_formula = raw[list(formula_columns)].apply(pd.to_numeric, errors='coerce')
        calculated = (
            numeric_formula['Gross_Sales']
            - numeric_formula['Diskon_Loyalty_Card_Promo']
            - numeric_formula['Diskon_Online']
            - numeric_formula['Refund']
        )
        residual = numeric_formula['Nett_Sales'] - calculated
        comparable = residual.dropna()
        formula = {
            'expression': 'Gross_Sales - Diskon_Loyalty_Card_Promo - Diskon_Online - Refund',
            'comparable_rows': int(len(comparable)),
            'matching_rows': int((comparable == 0).sum()),
            'mismatching_rows': int((comparable != 0).sum()),
            'maximum_absolute_difference': float(comparable.abs().max()) if len(comparable) else None,
        }

    net_revenue_consistency = None
    if {'Nett_Sales', 'Net_Revenue'}.issubset(raw.columns):
        revenue_values = raw[['Nett_Sales', 'Net_Revenue']].apply(pd.to_numeric, errors='coerce')
        comparable = revenue_values.dropna()
        equal_rows = comparable['Nett_Sales'] == comparable['Net_Revenue']
        net_revenue_consistency = {
            'comparable_rows': int(len(comparable)),
            'matching_rows': int(equal_rows.sum()),
            'mismatching_rows': int((~equal_rows).sum()),
        }

    required_numeric_invalid = any(
        missing_values.get(column, 0)
        or invalid_numeric.get(column, 0)
        or non_finite.get(column, 0)
        for column in ['Nett_Sales'] + REGRESSOR_COLS
    )
    negative_model_values = sum(
        negative_values.get(column, 0)
        for column in ['Nett_Sales'] + REGRESSOR_COLS
    )
    duplicate_dates = int(dates.duplicated().sum())
    date_errors = int(dates.isna().sum())
    report = {
        'file_name': os.path.basename(path),
        'sheet_name': SHEET_NAME,
        'row_count': int(len(raw)),
        'date_start': valid_dates.min().strftime('%Y-%m-%d') if len(valid_dates) else None,
        'date_end': valid_dates.max().strftime('%Y-%m-%d') if len(valid_dates) else None,
        'dates_sorted_in_source': bool(dates.is_monotonic_increasing) if len(dates) else False,
        'date_parse_errors': date_errors,
        'duplicate_dates': duplicate_dates,
        'missing_calendar_dates': int(len(missing_dates)),
        'missing_date_samples': [date.strftime('%Y-%m-%d') for date in missing_dates[:10]],
        'missing_values': missing_values,
        'invalid_numeric_values': invalid_numeric,
        'non_finite_values': non_finite,
        'negative_values': negative_values,
        'missing_numeric_total': sum(missing_values.values()),
        'invalid_numeric_total': sum(invalid_numeric.values()),
        'non_finite_total': sum(non_finite.values()),
        'negative_model_values': negative_model_values,
        'iqr_outliers': iqr_outliers,
        'target_column': 'Nett_Sales',
        'regressor_columns': list(REGRESSOR_COLS),
        'net_sales_formula_check': formula,
        'net_revenue_consistency': net_revenue_consistency,
        'model_ready': bool(
            len(raw)
            and not date_errors
            and not duplicate_dates
            and not len(missing_dates)
            and not required_numeric_invalid
            and not negative_model_values
        ),
    }
    report['evaluation_minimum_observations'] = 121
    report['evaluation_ready'] = bool(
        report['model_ready'] and len(raw) >= report['evaluation_minimum_observations']
    )
    return report


def load_sales_data(
    excel_path: str = None,
    raw_data: pd.DataFrame = None,
) -> pd.DataFrame:
    """
    Membaca file Excel penjualan dan mengembalikan DataFrame dengan format baku:
      ds     : datetime64  (dari kolom Tanggal, format DD-MM-YYYY)
      y      : float       (dari kolom Nett_Sales — target forecasting)
      + kolom regressor: Diskon_Loyalty_Card_Promo, Diskon_Online,
                         Refund, Jumlah_Transaksi

    Parameters
    ----------
    excel_path : str, optional
        Path ke file Excel. Default: DEFAULT_EXCEL_PATH.

    Returns
    -------
    pd.DataFrame  — diurutkan ascending berdasarkan 'ds', tanpa duplikat.

    Raises
    ------
    FileNotFoundError  : jika file Excel tidak ditemukan
    ValueError         : jika kolom wajib tidak ada di sheet
    """
    path = excel_path or DEFAULT_EXCEL_PATH

    raw = raw_data.copy() if raw_data is not None else read_sales_source(path)

    # Validasi kolom wajib
    required_cols = ['Tanggal', 'Nett_Sales'] + REGRESSOR_COLS
    missing = [c for c in required_cols if c not in raw.columns]
    if missing:
        raise ValueError(f"Kolom berikut tidak ditemukan di sheet: {missing}")

    # Parse dates and reject ambiguous or incomplete daily sequences instead of silently modifying them.
    raw['ds'] = pd.to_datetime(raw['Tanggal'], format='%d-%m-%Y', errors='coerce')
    if raw['ds'].isna().any():
        raise ValueError(f"Terdapat {int(raw['ds'].isna().sum())} tanggal yang tidak valid.")
    if raw['ds'].duplicated().any():
        raise ValueError(f"Terdapat {int(raw['ds'].duplicated().sum())} tanggal duplikat.")

    # Buat DataFrame bersih
    df = raw[['ds', 'Nett_Sales'] + REGRESSOR_COLS].copy()
    df = df.rename(columns={'Nett_Sales': 'y'})

    # Pastikan tipe numerik
    df['y'] = pd.to_numeric(df['y'], errors='coerce')
    for col in REGRESSOR_COLS:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    model_cols = ['y'] + REGRESSOR_COLS
    invalid_values = {
        col: int((df[col].isna() | ~np.isfinite(df[col].to_numpy(dtype=float))).sum())
        for col in model_cols
    }
    invalid_values = {col: count for col, count in invalid_values.items() if count}
    if invalid_values:
        raise ValueError(f"Nilai target/regresor kosong, nonnumerik, atau non-finite: {invalid_values}")

    # Urutkan dan reset index
    df = df.sort_values('ds').reset_index(drop=True)
    expected_dates = pd.date_range(df['ds'].min(), df['ds'].max(), freq='D')
    missing_dates = expected_dates.difference(pd.DatetimeIndex(df['ds']))
    if len(missing_dates):
        examples = [date.strftime('%Y-%m-%d') for date in missing_dates[:10]]
        raise ValueError(
            f"Terdapat {len(missing_dates)} tanggal harian yang hilang; "
            f"tidak ada imputasi otomatis. Contoh: {examples}"
        )

    return df


def get_regressor_means(df: pd.DataFrame) -> dict:
    """
    Hitung mean dari setiap kolom regressor pada data history.
    Digunakan untuk mengisi nilai regressor pada future dataframe (Prophet).

    Parameters
    ----------
    df : DataFrame hasil load_sales_data()

    Returns
    -------
    dict  { nama_kolom: mean_value }
    """
    return {col: float(df[col].mean()) for col in REGRESSOR_COLS}


def get_regressor_ranges(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Return observed minimum and maximum for scenario input validation."""
    return {
        col: {'min': float(df[col].min()), 'max': float(df[col].max())}
        for col in REGRESSOR_COLS
    }
