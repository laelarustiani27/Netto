"""
views/forecast.py

Dua endpoint:
  GET  /forecast/      → halaman dashboard forecasting
  POST /forecast/run/  → jalankan forecast, return JSON
"""

import json
import logging
from queue import Empty, Queue
from threading import Lock, Thread
from time import perf_counter

import pandas as pd
from django.core.cache import cache
from django.http import JsonResponse, StreamingHttpResponse
from django.shortcuts import render
from django.contrib.auth.decorators import login_required
from django.core.paginator import Paginator
from django.views.decorators.http import require_http_methods

from app.services.data_loader import (
    inspect_sales_dataset,
    load_sales_data,
    get_regressor_means,
    read_sales_source,
)
from app.services.evaluation import (
    CACHE_TIMEOUT_SECONDS,
    evaluate_rolling_origin,
    evaluation_cache_key,
)
from app.services.prophet_model import ProphetModel
from app.services.sarima import SARIMA

logger = logging.getLogger(__name__)
_EVALUATION_LOCK = Lock()


def _sse_message(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _read_evaluation_data(progress_callback=None):
    read_started = perf_counter()
    if progress_callback:
        progress_callback({'type': 'progress', 'message': 'Membaca workbook dataset satu kali...'})
    raw_data = read_sales_source()
    logger.info("Evaluasi — workbook terbaca dalam %.2f detik.", perf_counter() - read_started)

    validation_started = perf_counter()
    report = inspect_sales_dataset(raw_data=raw_data)
    logger.info("Evaluasi — validasi dataset selesai dalam %.2f detik.", perf_counter() - validation_started)
    if not report['model_ready']:
        raise ValueError(
            'Evaluasi dihentikan: ada tanggal atau nilai target/regresor yang tidak valid. '
            'Periksa ringkasan validasi; data tidak diimputasi.'
        )
    if not report['evaluation_ready']:
        raise ValueError(
            'Evaluasi memerlukan minimal 121 observasi untuk data latih awal '
            'dan 4 fold uji masing-masing 30 hari.'
        )

    transform_started = perf_counter()
    data = load_sales_data(raw_data=raw_data)
    logger.info("Evaluasi — data siap untuk model dalam %.2f detik.", perf_counter() - transform_started)
    return raw_data, report, data


def _get_cached_evaluation(raw_data):
    cache_started = perf_counter()
    key = evaluation_cache_key(raw_data)
    result = cache.get(key)
    logger.info(
        "Evaluasi — pemeriksaan cache selesai dalam %.2f detik (%s).",
        perf_counter() - cache_started,
        "hit" if result and result.get('status') == 'success' else "miss",
    )
    if result and result.get('status') == 'success':
        return key, result
    return key, None


# ─────────────────────────────────────────────────────────────────────────────
# Helper: serialisasi DataFrame ke list-of-dict dengan tanggal sebagai string
# ─────────────────────────────────────────────────────────────────────────────
def _df_to_json(df: pd.DataFrame) -> list:
    records = []
    for _, row in df.iterrows():
        rec = {}
        for col in df.columns:
            val = row[col]
            if hasattr(val, 'strftime'):          # datetime / Timestamp
                rec[col] = val.strftime('%Y-%m-%d')
            elif hasattr(val, 'item'):            # numpy scalar → python native
                rec[col] = val.item()
            else:
                rec[col] = val
        records.append(rec)
    return records


# ─────────────────────────────────────────────────────────────────────────────
# Halaman landing (masih dipakai oleh URL '/')
# ─────────────────────────────────────────────────────────────────────────────
def index(request):
    return render(request, 'app/landing.html')


# ─────────────────────────────────────────────────────────────────────────────
# GET /forecast/  → halaman dashboard forecast
# ─────────────────────────────────────────────────────────────────────────────
@login_required(login_url='login')
def forecast_page(request):
    """Render halaman dashboard forecasting."""
    try:
        data = load_sales_data()
        net_sales = float(data['y'].sum())
        loyalty_discount = float(data['Diskon_Loyalty_Card_Promo'].sum())
        context = {
            'summary': {
                'row_count': len(data),
                'net_sales': net_sales,
                'daily_average': float(data['y'].mean()),
                'loyalty_discount': loyalty_discount,
                'discount_ratio': loyalty_discount / net_sales * 100 if net_sales else 0,
                'date_start': data['ds'].min().strftime('%Y-%m-%d'),
                'date_end': data['ds'].max().strftime('%Y-%m-%d'),
            },
        }
    except (FileNotFoundError, ValueError) as exception:
        context = {'data_error': str(exception)}
    except Exception:
        logger.exception('Gagal memuat ringkasan dashboard penjualan.')
        context = {
            'data_error': 'Gagal memuat ringkasan data. Rincian teknis dicatat di log server.',
        }
    return render(request, 'app/dashboard.html', context)


@login_required(login_url='login')
def data_page(request):
    """Show the source sales history as a paginated, read-only table."""
    try:
        data = load_sales_data()
    except (FileNotFoundError, ValueError) as exception:
        return render(request, 'app/data.html', {'error': str(exception)})
    except Exception:
        logger.exception('Gagal memuat halaman data penjualan.')
        return render(request, 'app/data.html', {
            'error': 'Gagal memuat data penjualan. Rincian teknis dicatat di log server.',
        })

    records = [{
        'date': row.ds.strftime('%Y-%m-%d'),
        'net_sales': float(row.y),
        'loyalty_discount': float(row.Diskon_Loyalty_Card_Promo),
        'online_discount': float(row.Diskon_Online),
        'refund': float(row.Refund),
        'transactions': int(row.Jumlah_Transaksi),
    } for row in data.iloc[::-1].itertuples(index=False)]
    page_obj = Paginator(records, 25).get_page(request.GET.get('page'))
    return render(request, 'app/data.html', {
        'page_obj': page_obj,
        'row_count': len(data),
        'date_start': data['ds'].min().strftime('%Y-%m-%d'),
        'date_end': data['ds'].max().strftime('%Y-%m-%d'),
    })


@login_required(login_url='login')
def analysis_page(request):
    """Calculate descriptive time-series and regressor diagnostics for the source data."""
    try:
        import numpy as np
        from sklearn.linear_model import LinearRegression
        from sklearn.tree import DecisionTreeRegressor
        from statsmodels.tsa.stattools import acf, adfuller, pacf

        data = load_sales_data()
        if len(data) < 30:
            raise ValueError('Analisis memerlukan minimal 30 hari data.')

        target = data['y'].to_numpy(dtype=float)
        adf_statistic, adf_pvalue, _, _, critical_values, _ = adfuller(target)
        lags = min(21, len(target) // 2 - 1)
        correlation = acf(target, nlags=lags, fft=True)[1:]
        partial_correlation = pacf(target, nlags=lags, method='ywmle')[1:]

        feature_columns = [
            'Jumlah_Transaksi',
            'Diskon_Loyalty_Card_Promo',
            'Diskon_Online',
            'Refund',
        ]
        features = data[feature_columns].to_numpy(dtype=float)
        regression = LinearRegression().fit(features, target)
        decision_tree = DecisionTreeRegressor(max_depth=3, random_state=42).fit(features, target)
        weekly = data.assign(weekday=data['ds'].dt.dayofweek).groupby('weekday')['y'].mean()
        weekday_labels = ['Sen', 'Sel', 'Rab', 'Kam', 'Jum', 'Sab', 'Min']
        chart_data = {
            'lags': list(range(1, lags + 1)),
            'acf': np.round(correlation, 6).tolist(),
            'pacf': np.round(partial_correlation, 6).tolist(),
            'confidence_interval': float(1.96 / np.sqrt(len(target))),
            'weekdays': weekday_labels,
            'weekly_sales': [
                float(weekly.get(day, 0)) for day in range(7)
            ],
        }
        context = {
            'adf_statistic': float(adf_statistic),
            'adf_pvalue': float(adf_pvalue),
            'critical_1': float(critical_values['1%']),
            'critical_5': float(critical_values['5%']),
            'critical_10': float(critical_values['10%']),
            'is_stationary': adf_pvalue < 0.05,
            'observation_count': len(data),
            'regression_r2': float(regression.score(features, target)),
            'regression_coefficients': [
                {'label': label, 'value': float(value)}
                for label, value in zip(
                    ['Jumlah transaksi', 'Diskon loyalitas', 'Diskon online', 'Refund'],
                    regression.coef_,
                )
            ],
            'feature_importance': [
                {'label': label, 'value': float(value)}
                for label, value in zip(
                    ['Jumlah transaksi', 'Diskon loyalitas', 'Diskon online', 'Refund'],
                    decision_tree.feature_importances_,
                )
            ],
            'chart_data': chart_data,
        }
    except (FileNotFoundError, ValueError) as exception:
        context = {'error': str(exception)}
    except Exception:
        logger.exception('Gagal menghitung analisis penjualan.')
        context = {
            'error': 'Gagal menghitung analisis penjualan. Rincian teknis dicatat di log server.',
        }
    return render(request, 'app/analysis.html', context)


@login_required(login_url='login')
@require_http_methods(["GET", "POST"])
def evaluation_page(request):
    """Show dataset checks and stream progress from leakage-aware backtesting."""
    dataset_report = None
    evaluation = None
    error = None
    evaluation_mode = request.POST.get('evaluation_mode', request.GET.get('mode', 'full'))
    force_evaluation = request.POST.get('force') == '1'

    if request.method == 'POST' and 'text/event-stream' in request.headers.get('Accept', ''):
        if not _EVALUATION_LOCK.acquire(blocking=False):
            response = StreamingHttpResponse(
                [_sse_message({'type': 'error', 'message': 'Evaluasi lain sedang berjalan. Tunggu hingga selesai.'})],
                content_type='text/event-stream',
                status=409,
            )
            response['Cache-Control'] = 'no-cache'
            return response

        events = Queue()
        stream_started = perf_counter()

        def run_evaluation():
            started = perf_counter()
            try:
                raw_data, report, data = _read_evaluation_data(events.put)
                cache_key, cached_result = _get_cached_evaluation(raw_data)
                if evaluation_mode == 'demo':
                    if cached_result is None:
                        events.put({
                            'type': 'error',
                            'message': 'Belum ada hasil evaluasi tersimpan yang cocok. Jalankan evaluasi penuh terlebih dahulu.',
                        })
                        return
                    logger.info("Evaluasi — hasil demonstrasi sukses valid digunakan dari cache.")
                    events.put({
                        'type': 'progress',
                        'message': 'Memuat hasil evaluasi tersimpan untuk dataset dan konfigurasi ini.',
                    })
                    events.put({
                        'type': 'complete',
                        'status': cached_result['status'],
                        'cached': True,
                        'duration_seconds': cached_result.get('duration_seconds'),
                    })
                    return
                if evaluation_mode != 'full':
                    raise ValueError('Mode evaluasi tidak dikenal.')
                if cached_result is not None and not force_evaluation:
                    logger.info("Evaluasi — hasil sukses valid digunakan dari cache.")
                    events.put({
                        'type': 'progress',
                        'message': 'Hasil sukses yang cocok ditemukan; model tidak dilatih ulang.',
                    })
                    events.put({
                        'type': 'complete',
                        'status': cached_result['status'],
                        'cached': True,
                        'duration_seconds': cached_result.get('duration_seconds'),
                    })
                    return

                events.put({'type': 'progress', 'message': 'Menjalankan evaluasi expanding-window 4 fold...'})
                result = evaluate_rolling_origin(data, progress_callback=events.put)
                result['duration_seconds'] = perf_counter() - started
                cache_timeout = (
                    CACHE_TIMEOUT_SECONDS if result['status'] == 'success' else 120
                )
                cache.set(cache_key, result, timeout=cache_timeout)
                events.put({
                    'type': 'complete',
                    'status': result['status'],
                    'cached': False,
                    'duration_seconds': result['duration_seconds'],
                })
            except (FileNotFoundError, ValueError) as exception:
                events.put({'type': 'error', 'message': str(exception)})
            except Exception:
                logger.exception("Evaluasi rolling-origin gagal karena kesalahan internal.")
                events.put({
                    'type': 'error',
                    'message': 'Evaluasi gagal karena kesalahan internal. Rincian teknis dicatat di log server.',
                })
            finally:
                _EVALUATION_LOCK.release()

        Thread(target=run_evaluation, name='netto-model-evaluation', daemon=True).start()

        def stream_events():
            while True:
                try:
                    event = events.get(timeout=1)
                except Empty:
                    yield _sse_message({
                        'type': 'heartbeat',
                        'elapsed_seconds': round(perf_counter() - stream_started, 1),
                    })
                    continue
                yield _sse_message(event)
                if event['type'] in {'complete', 'error'}:
                    break

        response = StreamingHttpResponse(stream_events(), content_type='text/event-stream')
        response['Cache-Control'] = 'no-cache'
        response['X-Accel-Buffering'] = 'no'
        return response

    if request.method == 'POST':
        if not _EVALUATION_LOCK.acquire(blocking=False):
            error = 'Evaluasi lain sedang berjalan. Tunggu hingga selesai sebelum mengulang.'
        else:
            started = perf_counter()
            try:
                raw_data, dataset_report, data = _read_evaluation_data()
                cache_key, evaluation = _get_cached_evaluation(raw_data)
                if evaluation_mode == 'demo':
                    if evaluation is None:
                        error = 'Belum ada hasil evaluasi tersimpan yang cocok. Jalankan evaluasi penuh terlebih dahulu.'
                    else:
                        evaluation = {**evaluation, 'is_cached': True, 'is_demo': True}
                elif evaluation_mode != 'full':
                    raise ValueError('Mode evaluasi tidak dikenal.')
                elif evaluation is not None and not force_evaluation:
                    evaluation = {**evaluation, 'is_cached': True}
                else:
                    evaluation = evaluate_rolling_origin(data)
                    evaluation['duration_seconds'] = perf_counter() - started
                    evaluation['is_cached'] = False
                    evaluation['is_demo'] = False
                    cache_timeout = (
                        CACHE_TIMEOUT_SECONDS if evaluation['status'] == 'success' else 120
                    )
                    cache.set(cache_key, evaluation, timeout=cache_timeout)
            except (FileNotFoundError, ValueError) as exception:
                error = str(exception)
            except Exception:
                logger.exception("Evaluasi rolling-origin gagal karena kesalahan internal.")
                error = 'Evaluasi gagal karena kesalahan internal. Rincian teknis dicatat di log server.'
            finally:
                _EVALUATION_LOCK.release()

    if request.method == 'GET':
        try:
            raw_data = read_sales_source()
            dataset_report = inspect_sales_dataset(raw_data=raw_data)
            cache_key = evaluation_cache_key(raw_data)
            cached_result = cache.get(cache_key)
            if request.GET.get('mode') == 'demo':
                if cached_result is None or cached_result.get('status') != 'success':
                    error = 'Belum ada hasil evaluasi sukses tersimpan yang cocok. Jalankan evaluasi penuh terlebih dahulu.'
                else:
                    evaluation = {**cached_result, 'is_cached': True, 'is_demo': True}
            elif cached_result is not None:
                evaluation = {**cached_result, 'is_cached': True, 'is_demo': True}
        except (FileNotFoundError, ValueError) as exception:
            error = str(exception)
        except Exception:
            logger.exception("Gagal memuat halaman evaluasi.")
            error = 'Gagal memuat validasi dataset. Rincian teknis dicatat di log server.'

    return render(request, 'app/evaluation.html', {
        'dataset_report': dataset_report,
        'evaluation': evaluation,
        'error': error,
        'evaluation_mode': evaluation_mode,
    })


# ─────────────────────────────────────────────────────────────────────────────
# POST /forecast/run/  → jalankan forecast, return JSON
# ─────────────────────────────────────────────────────────────────────────────
@require_http_methods(["POST"])
def run_forecast(request):
    """
    Jalankan forecasting Prophet dan SARIMA.

    POST params:
      periods : int (30 | 60 | 90) — hari ke depan yang di-forecast

    Response JSON:
    {
      "status": "success",
      "periods": 30,
      "history": [ {ds, y}, ... ],
      "prophet": [ {ds, yhat, yhat_lower, yhat_upper}, ... ],
      "sarima":  [ {ds, yhat, yhat_lower, yhat_upper}, ... ],
      "error_prophet": null,
      "error_sarima":  null
    }
    """
    if not request.user.is_authenticated:
        return JsonResponse({
            'status': 'error',
            'message': 'Silakan masuk atau daftar terlebih dahulu untuk menjalankan prediksi.',
        }, status=401)

    # Ambil & validasi parameter periods
    try:
        periods = int(request.POST.get('periods', 30))
        if periods not in (30, 60, 90):
            periods = 30
    except (ValueError, TypeError):
        periods = 30

    # ── Load data history ──────────────────────────────────────────────
    try:
        df = load_sales_data()
        means = get_regressor_means(df)
    except Exception:
        logger.exception("Gagal memuat data untuk forecast.")
        return JsonResponse({
            'status': 'error',
            'message': 'Gagal memuat data untuk forecast. Rincian teknis dicatat di log server.',
        }, status=500)

    # ── Siapkan history untuk grafik (sub-sample 180 hari terakhir)
    history_df = df[['ds', 'y']].tail(180).copy()
    history_data = _df_to_json(history_df)

    # ── Prophet ───────────────────────────────────────────────────────
    prophet_data  = []
    error_prophet = None
    try:
        prophet_model = ProphetModel.load()
        prophet_result = ProphetModel.predict(prophet_model, df, periods=periods, regressor_means=means)
        prophet_data = _df_to_json(prophet_result)
    except Exception:
        logger.exception("Prophet future forecast gagal.")
        error_prophet = 'Prophet gagal. Rincian teknis dicatat di log server.'

    # ── SARIMA ────────────────────────────────────────────────────────
    sarima_data  = []
    error_sarima = None
    try:
        sarima_model = SARIMA.load()
        df_sarima = df[['ds', 'y']].copy()
        sarima_result = SARIMA.predict(sarima_model, df_sarima, periods=periods)
        sarima_data = _df_to_json(sarima_result)
    except Exception:
        logger.exception("SARIMA future forecast gagal.")
        error_sarima = 'SARIMA gagal. Rincian teknis dicatat di log server.'

    status = 'error' if error_prophet and error_sarima else 'partial' if error_prophet or error_sarima else 'success'
    return JsonResponse({
        'status':         status,
        'periods':        periods,
        'history':        history_data,
        'prophet':        prophet_data,
        'sarima':         sarima_data,
        'error_prophet':  error_prophet,
        'error_sarima':   error_sarima,
    }, status=500 if status == 'error' else 200)