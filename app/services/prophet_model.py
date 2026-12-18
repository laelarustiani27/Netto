"""
prophet_model.py

Wrapper untuk Prophet model yang sudah di-pre-train dan disimpan sebagai pkl.

Model di-train dengan extra regressors:
  - Diskon_Loyalty_Card_Promo
  - Diskon_Online
  - Refund
  - Jumlah_Transaksi

Saat forecasting masa depan, nilai regressor diisi otomatis
menggunakan mean dari data history (strategi 'fill with mean').
"""

import os
import pickle
import pandas as pd


MODEL_PATH = os.path.join(
    os.path.dirname(__file__),   # app/services/
    '..', 'ml_models', 'prophet_model.pkl'
)
MODEL_PATH = os.path.normpath(MODEL_PATH)

# Nama kolom extra regressors yang dipakai model
REGRESSOR_COLS = [
    'Diskon_Loyalty_Card_Promo',
    'Diskon_Online',
    'Refund',
    'Jumlah_Transaksi',
]


class ProphetModel:
    """
    Wrapper Prophet model.

    Methods
    -------
    load()          : load model dari pkl
    predict()       : forecast n periods ke depan
    """

    # ------------------------------------------------------------------ #
    # LOAD
    # ------------------------------------------------------------------ #
    @staticmethod
    def load():
        """
        Load Prophet model dari file pkl.

        Returns
        -------
        Prophet model instance.

        Raises
        ------
        FileNotFoundError : jika pkl tidak ditemukan
        """
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Prophet model tidak ditemukan di '{MODEL_PATH}'. "
                "Pastikan file prophet_model.pkl sudah ada di app/ml_models/."
            )
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        print(f"[Prophet] Model berhasil di-load dari: {MODEL_PATH}")
        return model

    # ------------------------------------------------------------------ #
    # PREDICT
    # ------------------------------------------------------------------ #
    @staticmethod
    def predict(model, df: pd.DataFrame, periods: int = 30,
                regressor_means: dict = None) -> pd.DataFrame:
        """
        Lakukan forecasting menggunakan model Prophet yang sudah di-load.

        Nilai extra regressors untuk tanggal masa depan diisi dengan
        mean dari data history (regressor_means). Jika regressor_means
        tidak diberikan, dihitung otomatis dari df.

        Parameters
        ----------
        model            : Prophet model hasil load()
        df               : DataFrame history (kolom 'ds', 'y', + regressors)
        periods          : jumlah hari ke depan yang di-forecast
        regressor_means  : dict {nama_kolom: nilai_mean}, optional

        Returns
        -------
        pd.DataFrame dengan kolom: ds, yhat, yhat_lower, yhat_upper
        """
        # Hitung mean regressor dari history jika tidak diberikan
        if regressor_means is None:
            regressor_means = {
                col: float(df[col].mean())
                for col in REGRESSOR_COLS
                if col in df.columns
            }

        # Buat future dataframe (termasuk tanggal history)
        future = model.make_future_dataframe(periods=periods, freq='D')

        # Isi nilai regressor untuk SELURUH baris (history + future)
        # - Untuk tanggal history: gunakan nilai aktual dari df
        # - Untuk tanggal future : gunakan nilai mean

        # Buat lookup dict {ds: value} untuk setiap regressor dari history
        df_indexed = df.set_index('ds')

        for col in REGRESSOR_COLS:
            # Default semua baris dengan mean
            future[col] = regressor_means.get(col, 0.0)

            # Override baris yang ada di history dengan nilai aktual
            if col in df.columns:
                actual_map = df_indexed[col].to_dict()
                future[col] = future['ds'].map(actual_map).fillna(regressor_means.get(col, 0.0))

        # Jalankan prediksi
        forecast = model.predict(future)

        # Ambil hanya tanggal future (bukan history)
        future_only = forecast[forecast['ds'] > df['ds'].max()][
            ['ds', 'yhat', 'yhat_lower', 'yhat_upper']
        ].reset_index(drop=True)

        return future_only

    # ------------------------------------------------------------------ #
    # PREDICT SINGLE SCENARIO (What-if Simulator)
    # ------------------------------------------------------------------ #
    @staticmethod
    def predict_single_scenario(model, df: pd.DataFrame, target_date, scenario_params: dict) -> dict:
        """
        Lakukan inferensi single date dengan parameter regressor kustom.

        Parameters
        ----------
        model           : Prophet model hasil load()
        df              : DataFrame history
        target_date     : str ('YYYY-MM-DD') atau Timestamp target
        scenario_params : dict dengan keys:
                          - Diskon_Loyalty_Card_Promo (float)
                          - Diskon_Online (float)
                          - Refund (float)
                          - Jumlah_Transaksi (float)

        Returns
        -------
        dict {
          'ds': str,
          'yhat': float,
          'yhat_lower': float,
          'yhat_upper': float
        }
        """
        target_ts = pd.to_datetime(target_date)
        last_hist_date = df['ds'].max()

        if target_ts <= last_hist_date:
            days_ahead = 1
            target_ts = last_hist_date + pd.Timedelta(days=1)
        else:
            days_ahead = (target_ts - last_hist_date).days

        future = model.make_future_dataframe(periods=days_ahead, freq='D')
        df_indexed = df.set_index('ds')

        # Hitung mean default
        reg_means = {
            col: float(df[col].mean())
            for col in REGRESSOR_COLS
            if col in df.columns
        }

        for col in REGRESSOR_COLS:
            # Default isi mean
            future[col] = reg_means.get(col, 0.0)
            # Isi data historis jika ada
            if col in df.columns:
                actual_map = df_indexed[col].to_dict()
                future[col] = future['ds'].map(actual_map).fillna(reg_means.get(col, 0.0))

            # Pada baris target_date persis, gunakan input skenario user
            custom_val = float(scenario_params.get(col, reg_means.get(col, 0.0)))
            future.loc[future['ds'] == target_ts, col] = custom_val

        forecast = model.predict(future)
        target_row = forecast[forecast['ds'] == target_ts].iloc[0]

        return {
            'ds': target_ts.strftime('%Y-%m-%d'),
            'yhat': float(target_row['yhat']),
            'yhat_lower': float(target_row['yhat_lower']),
            'yhat_upper': float(target_row['yhat_upper']),
        }