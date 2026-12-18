import os
import pickle
import logging
from time import perf_counter
import pandas as pd
from pmdarima import ARIMA, auto_arima

logger = logging.getLogger(__name__)
SARIMA_SEARCH_CONFIG = {
    'seasonal': True,
    'm': 7,
    'suppress_warnings': True,
    'stepwise': True,
    'error_action': 'ignore',
}

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),   # app/services/
    '..', 'ml_models', 'sarima_model.pkl'
)
MODEL_PATH = os.path.normpath(MODEL_PATH)


class SARIMA:
    """
    Wrapper untuk model SARIMA (Auto ARIMA via pmdarima).

    Alur:
      - pretrain()  : fit model dari DataFrame nyata, simpan ke pkl
      - load()      : load pkl yang sudah ada
      - predict()   : lakukan forecasting n_periods ke depan
    """

    # ------------------------------------------------------------------ #
    # PRE-TRAIN — dipanggil sekali (via script / management command)
    # ------------------------------------------------------------------ #
    @staticmethod
    def fit(
        df: pd.DataFrame,
        order: tuple[int, int, int] | None = None,
        seasonal_order: tuple[int, int, int, int] | None = None,
        with_intercept: bool | None = None,
        trend: str | None = None,
    ):
        """Fit using only supplied history, optionally reusing train-selected orders."""
        df_ts = df.set_index('ds')['y']
        if (order is None) != (seasonal_order is None):
            raise ValueError("order dan seasonal_order harus diberikan bersama.")

        if order is None:
            logger.info("SARIMA auto_arima: memilih orde dari %s observasi latih.", len(df_ts))
            search_started = perf_counter()
            model = auto_arima(
                df_ts,
                **SARIMA_SEARCH_CONFIG,
            )
            logger.info(
                "SARIMA auto_arima selesai dalam %.2f detik; orde terpilih: order=%s seasonal_order=%s",
                perf_counter() - search_started,
                model.order,
                model.seasonal_order,
            )
        else:
            logger.info(
                "SARIMA refit: orde tetap %s seasonal_order=%s pada %s observasi latih.",
                order,
                seasonal_order,
                len(df_ts),
            )
            model = ARIMA(
                order=order,
                seasonal_order=seasonal_order,
                suppress_warnings=True,
                with_intercept=with_intercept,
                trend=trend,
            ).fit(df_ts)
        return model

    @staticmethod
    def pretrain(df: pd.DataFrame, periods: int = 90) -> None:
        """
        Fit auto_arima pada df (kolom 'ds' dan 'y'), lalu simpan model ke pkl.

        Parameters
        ----------
        df      : DataFrame dengan kolom 'ds' (datetime) dan 'y' (float)
        periods : dummy-predict untuk validasi setelah fit (tidak disimpan)
        """
        model = SARIMA.fit(df[['ds', 'y']].copy())

        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        with open(MODEL_PATH, 'wb') as f:
            pickle.dump(model, f)
        print(f"[SARIMA] Model disimpan ke: {MODEL_PATH}")

    # ------------------------------------------------------------------ #
    # LOAD
    # ------------------------------------------------------------------ #
    @staticmethod
    def load():
        """Load model SARIMA dari pkl. Raise FileNotFoundError jika belum di-pre-train."""
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"SARIMA model tidak ditemukan di '{MODEL_PATH}'. "
                "Jalankan SARIMA.pretrain() terlebih dahulu."
            )
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        print(f"[SARIMA] Model berhasil di-load dari: {MODEL_PATH}")
        return model

    # ------------------------------------------------------------------ #
    # PREDICT
    # ------------------------------------------------------------------ #
    @staticmethod
    def predict(model, df: pd.DataFrame, periods: int = 30) -> pd.DataFrame:
        """
        Lakukan forecasting menggunakan model yang sudah di-load.

        Parameters
        ----------
        model   : model ARIMA hasil load()
        df      : DataFrame history (kolom 'ds', 'y') — dipakai untuk anchor tanggal
        periods : jumlah hari ke depan

        Returns
        -------
        DataFrame: ds, yhat, yhat_lower, yhat_upper
        """
        last_date = pd.to_datetime(df['ds']).max()
        future_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1),
            periods=periods,
            freq='D'
        )

        forecast, conf_int = model.predict(n_periods=periods, return_conf_int=True)

        result = pd.DataFrame({
            'ds': future_dates,
            'yhat': forecast,
            'yhat_lower': conf_int[:, 0],
            'yhat_upper': conf_int[:, 1],
        })
        return result

    # ------------------------------------------------------------------ #
    # PREDICT SINGLE DATE (Baseline Comparison)
    # ------------------------------------------------------------------ #
    @staticmethod
    def predict_single_date(model, df: pd.DataFrame, target_date) -> dict:
        """
        Ambil prediksi SARIMA untuk tanggal target tertentu.

        Parameters
        ----------
        model       : model ARIMA hasil load()
        df          : DataFrame history (kolom 'ds', 'y')
        target_date : str ('YYYY-MM-DD') atau Timestamp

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

        forecast, conf_int = model.predict(n_periods=days_ahead, return_conf_int=True)

        return {
            'ds': target_ts.strftime('%Y-%m-%d'),
            'yhat': float(forecast.iloc[-1]),
            'yhat_lower': float(conf_int[-1, 0]),
            'yhat_upper': float(conf_int[-1, 1]),
        }