"""Leakage-aware rolling-origin evaluation for the Prophet and SARIMA models."""

from collections.abc import Callable
from collections.abc import Sequence
import hashlib
from importlib.metadata import version
import json
import logging
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from prophet import Prophet
from django.core.cache import cache

from app.services.data_loader import REGRESSOR_COLS
from app.services.sarima import SARIMA, SARIMA_SEARCH_CONFIG

logger = logging.getLogger(__name__)
EVALUATION_CONFIG_VERSION = "rolling-origin-v3-cached-train-order"
CACHE_TIMEOUT_SECONDS = 24 * 60 * 60
PROPHET_CONFIG = {
    'yearly_seasonality': True,
    'weekly_seasonality': True,
    'daily_seasonality': False,
    'seasonality_mode': 'additive',
}
EVALUATION_SOURCE_FILES = (
    Path(__file__),
    Path(__file__).with_name('sarima.py'),
    Path(__file__).with_name('data_loader.py'),
)
EVALUATION_DEPENDENCIES = ('numpy', 'pandas', 'prophet', 'pmdarima', 'statsmodels')


def _implementation_fingerprint() -> str:
    digest = hashlib.sha256()
    digest.update(EVALUATION_CONFIG_VERSION.encode())
    for source_file in EVALUATION_SOURCE_FILES:
        digest.update(source_file.name.encode())
        digest.update(source_file.read_bytes())
    digest.update(json.dumps({
        'regressors': REGRESSOR_COLS,
        'prophet': PROPHET_CONFIG,
        'sarima_search': SARIMA_SEARCH_CONFIG,
        'dependency_versions': {
            package: version(package)
            for package in EVALUATION_DEPENDENCIES
        },
    }, sort_keys=True).encode())
    return digest.hexdigest()


def evaluation_cache_key(data: pd.DataFrame, folds: int = 4, horizon: int = 30) -> str:
    """Hash data, protocol, model code, configuration, features, and dependencies."""
    digest = hashlib.sha256()
    digest.update(_implementation_fingerprint().encode())
    digest.update(json.dumps({'folds': folds, 'horizon': horizon}, sort_keys=True).encode())
    digest.update(json.dumps({
        'columns': list(data.columns),
        'dtypes': [str(dtype) for dtype in data.dtypes],
    }, sort_keys=True).encode())
    digest.update(pd.util.hash_pandas_object(data, index=True).values.tobytes())
    return f"netto:evaluation:{digest.hexdigest()}"


def _sarima_order_cache_key(train: pd.DataFrame) -> str:
    digest = hashlib.sha256(_implementation_fingerprint().encode())
    digest.update(pd.util.hash_pandas_object(train[['ds', 'y']], index=False).values.tobytes())
    return f"netto:sarima-order:{digest.hexdigest()}"


def _notify(progress_callback: Callable[[dict[str, Any]], None] | None, message: str) -> None:
    if progress_callback:
        progress_callback({'type': 'progress', 'message': message})


def _log_duration(stage: str, started: float, fold: int) -> None:
    logger.info(
        "Evaluasi fold %s — %s selesai dalam %.2f detik.",
        fold,
        stage,
        perf_counter() - started,
    )


def calculate_metrics(
    actual: Sequence[float],
    predicted: Sequence[float],
    mape_zero_tolerance: float = 1.0,
) -> dict[str, float | int | None]:
    """Calculate MAE, RMSE, and MAPE; omit near-zero actuals from MAPE only."""
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)
    if actual_values.ndim != 1 or predicted_values.ndim != 1:
        raise ValueError("Nilai aktual dan prediksi harus berupa deret satu dimensi.")
    if len(actual_values) != len(predicted_values) or not len(actual_values):
        raise ValueError("Nilai aktual dan prediksi harus memiliki panjang sama dan tidak kosong.")
    if not np.isfinite(actual_values).all() or not np.isfinite(predicted_values).all():
        raise ValueError("Nilai aktual dan prediksi harus finite.")
    if not np.isfinite(mape_zero_tolerance) or mape_zero_tolerance < 0:
        raise ValueError("Batas nilai aktual untuk MAPE tidak boleh negatif.")

    errors = predicted_values - actual_values
    mape_mask = np.abs(actual_values) > mape_zero_tolerance
    mape = None
    if mape_mask.any():
        mape = float(np.mean(np.abs(errors[mape_mask] / actual_values[mape_mask])) * 100)

    return {
        'mae': float(np.mean(np.abs(errors))),
        'rmse': float(np.sqrt(np.mean(np.square(errors)))),
        'mape': mape,
        'mape_observations': int(mape_mask.sum()),
        'mape_excluded_near_zero': int((~mape_mask).sum()),
    }


def rolling_origin_splits(
    data: pd.DataFrame,
    folds: int = 4,
    horizon: int = 30,
) -> list[dict[str, Any]]:
    """Create expanding-window folds with contiguous, non-overlapping test blocks."""
    if folds < 1 or horizon < 1:
        raise ValueError("Jumlah fold dan horizon harus lebih besar dari nol.")
    initial_train_size = len(data) - folds * horizon
    if initial_train_size < 1:
        raise ValueError(
            f"Data tidak cukup untuk {folds} fold × {horizon} hari dan data latih awal."
        )

    splits = []
    for fold_index in range(folds):
        train_end = initial_train_size + fold_index * horizon
        test_end = train_end + horizon
        train = data.iloc[:train_end].copy()
        test = data.iloc[train_end:test_end].copy()
        if len(test) != horizon:
            raise ValueError(f"Fold {fold_index + 1} tidak memiliki {horizon} observasi uji.")
        if train['ds'].max() >= test['ds'].min():
            raise ValueError(f"Fold {fold_index + 1} mengalami tumpang tindih latih/uji.")
        splits.append({
            'fold': fold_index + 1,
            'train': train,
            'test': test,
        })
    return splits


def _predict_prophet_fold(
    train: pd.DataFrame,
    test: pd.DataFrame,
    fold: int = 1,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> list[float]:
    """Fit Prophet on train rows and predict only test dates with observed regressors."""
    model = Prophet(
        **PROPHET_CONFIG,
    )
    for column in REGRESSOR_COLS:
        model.add_regressor(column)

    train_columns = ['ds', 'y'] + REGRESSOR_COLS
    _notify(progress_callback, f"Fold {fold}/4: fitting Prophet pada {len(train)} observasi latih.")
    started = perf_counter()
    model.fit(train[train_columns].copy())
    _log_duration("Prophet fitting", started, fold)

    future = test[['ds'] + REGRESSOR_COLS].copy()
    if future[REGRESSOR_COLS].isna().any().any():
        raise ValueError("Nilai regresor uji Prophet tidak lengkap.")

    _notify(progress_callback, f"Fold {fold}/4: memprediksi {len(test)} tanggal Prophet.")
    started = perf_counter()
    forecast = model.predict(future).set_index('ds')
    _log_duration("Prophet prediction", started, fold)
    test_dates = pd.DatetimeIndex(test['ds'])
    missing_predictions = test_dates.difference(forecast.index)
    if len(missing_predictions):
        raise ValueError(f"Prophet tidak menghasilkan prediksi untuk {len(missing_predictions)} tanggal uji.")
    return forecast.loc[test_dates, 'yhat'].astype(float).tolist()


def _predict_sarima_fold(
    train: pd.DataFrame,
    test: pd.DataFrame,
    fold: int = 1,
    order: tuple[int, int, int] | None = None,
    seasonal_order: tuple[int, int, int, int] | None = None,
    with_intercept: bool | None = None,
    trend: str | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[list[float], dict[str, Any]]:
    """Fit univariate SARIMA on train only; select order only on the first fold."""
    _notify(
        progress_callback,
        f"Fold {fold}/4: {'memilih orde dan fitting' if order is None else 'fitting'} SARIMA pada {len(train)} observasi latih.",
    )
    started = perf_counter()
    train_target = train[['ds', 'y']].copy()
    selected_order_key = _sarima_order_cache_key(train_target) if order is None else None
    cached_order = cache.get(selected_order_key) if selected_order_key else None
    if cached_order:
        order = tuple(cached_order['order'])
        seasonal_order = tuple(cached_order['seasonal_order'])
        with_intercept = cached_order['with_intercept']
        trend = cached_order['trend']
        logger.info("SARIMA orde valid dari cache digunakan untuk fold %s.", fold)

    model = SARIMA.fit(
        train_target,
        order=order,
        seasonal_order=seasonal_order,
        with_intercept=with_intercept,
        trend=trend,
    )
    selected_spec = {
        'order': tuple(model.order),
        'seasonal_order': tuple(model.seasonal_order),
        'with_intercept': bool(model.with_intercept),
        'trend': model.trend,
    }
    if selected_order_key and cached_order is None:
        cache.set(selected_order_key, selected_spec, timeout=CACHE_TIMEOUT_SECONDS)
    _log_duration("SARIMA fitting", started, fold)

    _notify(progress_callback, f"Fold {fold}/4: memprediksi {len(test)} tanggal SARIMA.")
    started = perf_counter()
    forecast = SARIMA.predict(model, train[['ds', 'y']], periods=len(test))
    _log_duration("SARIMA prediction", started, fold)
    expected_dates = pd.DatetimeIndex(test['ds'])
    aligned = forecast.set_index('ds').reindex(expected_dates)
    if aligned['yhat'].isna().any():
        raise ValueError("SARIMA tidak menghasilkan prediksi untuk seluruh tanggal uji.")
    return aligned['yhat'].astype(float).tolist(), selected_spec


def evaluate_rolling_origin(
    data: pd.DataFrame,
    folds: int = 4,
    horizon: int = 30,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Retrain both models in each fold and evaluate on identical held-out dates."""
    evaluation_started = perf_counter()
    required_columns = {'ds', 'y', *REGRESSOR_COLS}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Kolom evaluasi tidak tersedia: {sorted(missing_columns)}")
    numeric_values = data[['y'] + REGRESSOR_COLS].to_numpy(dtype=float)
    if not np.isfinite(numeric_values).all():
        raise ValueError("Target dan regresor evaluasi harus bernilai finite.")

    ordered = data.sort_values('ds').reset_index(drop=True)
    ordered['ds'] = pd.to_datetime(ordered['ds'], errors='coerce')
    if ordered['ds'].isna().any():
        raise ValueError("Tanggal evaluasi tidak boleh kosong atau tidak valid.")
    if ordered['ds'].duplicated().any():
        raise ValueError("Evaluasi memerlukan satu observasi per tanggal.")
    expected_dates = pd.date_range(ordered['ds'].min(), ordered['ds'].max(), freq='D')
    if not pd.DatetimeIndex(ordered['ds']).equals(expected_dates):
        raise ValueError("Evaluasi memerlukan data harian lengkap tanpa tanggal yang hilang.")
    split_started = perf_counter()
    splits = rolling_origin_splits(ordered, folds=folds, horizon=horizon)
    logger.info(
        "Evaluasi — pembagian %s fold × %s hari selesai dalam %.2f detik.",
        folds,
        horizon,
        perf_counter() - split_started,
    )
    fold_report = [
        {
            'fold': split['fold'],
            'train_observations': int(len(split['train'])),
            'test_observations': int(len(split['test'])),
            'train_start': split['train']['ds'].min().strftime('%Y-%m-%d'),
            'train_end': split['train']['ds'].max().strftime('%Y-%m-%d'),
            'test_start': split['test']['ds'].min().strftime('%Y-%m-%d'),
            'test_end': split['test']['ds'].max().strftime('%Y-%m-%d'),
            'observations': int(len(split['test'])),
        }
        for split in splits
    ]

    model_specs = {
        'prophet': {
            'label': 'Prophet',
            'method': 'Prophet additive, weekly/yearly seasonality, 4 regressor; fit ulang per fold dan prediksi hanya pada tanggal uji.',
        },
        'sarima': {
            'label': 'SARIMA',
            'method': 'SARIMA musiman univariat (y saja); orde dipilih hanya dari latih fold pertama lalu koefisien di-fit ulang pada latih tiap fold.',
        },
    }
    model_results: dict[str, dict[str, Any]] = {}
    point_results: dict[str, dict[str, float]] = {}
    actual_by_date: dict[str, float] = {}
    fold_results = [
        {
            **{
                key: value for key, value in fold.items()
            },
            'models': {},
        }
        for fold in fold_report
    ]

    for split in splits:
        for row in split['test'].itertuples(index=False):
            date = row.ds.strftime('%Y-%m-%d')
            actual_by_date[date] = float(row.y)

    for model_key, spec in model_specs.items():
        model_started = perf_counter()
        actual_values: list[float] = []
        predicted_values: list[float] = []
        model_errors = []
        selected_sarima: dict[str, Any] | None = None
        for fold_index, split in enumerate(splits):
            fold_number = fold_index + 1
            fold_started = perf_counter()
            _notify(
                progress_callback,
                f"Menjalankan {spec['label']} — fold {fold_number}/{folds}.",
            )
            try:
                if model_key == 'prophet':
                    predictions = _predict_prophet_fold(
                        split['train'],
                        split['test'],
                        fold=fold_number,
                        progress_callback=progress_callback,
                    )
                else:
                    predictions, selected_sarima = _predict_sarima_fold(
                        split['train'],
                        split['test'],
                        fold=fold_number,
                        order=selected_sarima['order'] if selected_sarima else None,
                        seasonal_order=selected_sarima['seasonal_order'] if selected_sarima else None,
                        with_intercept=selected_sarima['with_intercept'] if selected_sarima else None,
                        trend=selected_sarima['trend'] if selected_sarima else None,
                        progress_callback=progress_callback,
                    )
                if len(predictions) != len(split['test']):
                    raise ValueError(
                        f"{spec['label']} menghasilkan {len(predictions)} prediksi "
                        f"untuk {len(split['test'])} observasi uji."
                    )
                if not np.isfinite(np.asarray(predictions, dtype=float)).all():
                    raise ValueError(f"{spec['label']} menghasilkan prediksi non-finite.")
            except Exception as error:
                logger.exception(
                    '%s evaluation failed at fold %s',
                    spec['label'],
                    fold_number,
                )
                model_errors.append(f"Fold {fold_number} gagal. Rincian teknis dicatat di log server.")
                fold_results[fold_index]['models'][model_key] = {
                    'metrics': None,
                    'error': model_errors[-1],
                }
                _log_duration(f"{spec['label']} fold total", fold_started, fold_number)
                if model_key == 'sarima' and selected_sarima is None:
                    break
                continue

            test = split['test']
            fold_actual: list[float] = []
            fold_predicted: list[float] = []
            for date_value, actual_value, prediction in zip(test['ds'], test['y'], predictions):
                date = date_value.strftime('%Y-%m-%d')
                predicted = float(prediction)
                actual_values.append(float(actual_value))
                predicted_values.append(predicted)
                fold_actual.append(float(actual_value))
                fold_predicted.append(predicted)
                point_results.setdefault(date, {})[model_key] = predicted

            metric_started = perf_counter()
            fold_metrics = calculate_metrics(fold_actual, fold_predicted)
            _log_duration(f"{spec['label']} metric calculation", metric_started, fold_number)
            fold_results[fold_index]['models'][model_key] = {
                'metrics': fold_metrics,
                'error': None,
            }
            _log_duration(f"{spec['label']} fold total", fold_started, fold_number)

        all_folds_succeeded = (
            len(actual_values) == sum(fold['observations'] for fold in fold_report)
            and not model_errors
        )
        metrics = None
        if all_folds_succeeded:
            metric_started = perf_counter()
            metrics = calculate_metrics(actual_values, predicted_values)
            _notify(progress_callback, f"Menghitung metrik agregat pooled {spec['label']}.")
            logger.info(
                "%s pooled metrics calculated across %s observations in %.2f seconds.",
                spec['label'],
                len(actual_values),
                perf_counter() - metric_started,
            )
        model_results[model_key] = {
            'label': spec['label'],
            'method': spec['method'],
            'metrics': metrics,
            'error': '; '.join(model_errors) if model_errors else None,
            'evaluated_observations': len(actual_values),
            'folds_completed': sum(
                fold['models'][model_key]['metrics'] is not None
                for fold in fold_results
                if model_key in fold['models']
            ),
            'order': list(selected_sarima['order']) if model_key == 'sarima' and selected_sarima else None,
            'seasonal_order': (
                list(selected_sarima['seasonal_order'])
                if model_key == 'sarima' and selected_sarima else None
            ),
        }
        logger.info(
            "Evaluasi — %s selesai: %s/%s fold dalam %.2f detik.",
            spec['label'],
            model_results[model_key]['folds_completed'],
            folds,
            perf_counter() - model_started,
        )

    prediction_points = [
        {
            'ds': date,
            'actual': actual_by_date[date],
            'prophet': point_results.get(date, {}).get('prophet'),
            'sarima': point_results.get(date, {}).get('sarima'),
        }
        for date in sorted(actual_by_date)
    ]
    complete_models = [
        result for result in model_results.values()
        if result['metrics'] is not None
    ]
    has_errors = any(result['error'] for result in model_results.values())
    status = (
        'failed' if not complete_models
        else 'partial' if has_errors
        else 'success'
    )
    best_model = None
    best_model_label = None
    if status == 'success':
        best_model = min(
            model_results.items(),
            key=lambda item: item[1]['metrics']['mae'],
        )[0]
        best_model_label = model_results[best_model]['label']
    elapsed_seconds = perf_counter() - evaluation_started
    logger.info("Evaluasi rolling-origin selesai dalam %.2f detik.", elapsed_seconds)
    return {
        'status': status,
        'folds': fold_results,
        'fold_count': len(fold_report),
        'horizon_per_fold': horizon,
        'evaluation_start': fold_report[0]['test_start'],
        'evaluation_end': fold_report[-1]['test_end'],
        'total_test_observations': sum(fold['observations'] for fold in fold_report),
        'initial_train_observations': len(splits[0]['train']),
        'initial_train_start': fold_report[0]['train_start'],
        'initial_train_end': fold_report[0]['train_end'],
        'final_train_observations': len(splits[-1]['train']),
        'final_train_end': fold_report[-1]['train_end'],
        'mape_zero_tolerance': 1.0,
        'models': model_results,
        'points': prediction_points,
        'best_model': best_model,
        'best_model_label': best_model_label,
        'best_metric': 'MAE' if best_model else None,
        'duration_seconds': elapsed_seconds,
        'method_note': (
            'Expanding-window rolling-origin: tiap fold melatih model hanya pada baris sebelum '
            'blok uji 30 hari; empat blok uji tidak tumpang tindih. Agregat metrik dihitung '
            'dari gabungan seluruh prediksi 120 tanggal uji (pooled), bukan rerata metrik fold. '
            'Prophet menggunakan regresor aktual periode uji (evaluasi kondisional). SARIMA '
            'hanya memakai Nett_Sales; orde dipilih pada latih fold pertama lalu dikunci, '
            'sedangkan koefisien dilatih ulang pada data latih setiap fold.'
        ),
    }
