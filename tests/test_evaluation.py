from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import pandas as pd
from django.core.cache import cache
from django.test import SimpleTestCase

from app.services import evaluation
from app.services.data_loader import REGRESSOR_COLS
from app.services.sarima import SARIMA_SEARCH_CONFIG


def make_frame(start, observations):
    frame = pd.DataFrame({
        'ds': pd.date_range(start, periods=observations, freq='D'),
        'y': np.arange(observations, dtype=float) + 100,
    })
    for index, column in enumerate(REGRESSOR_COLS):
        frame[column] = np.arange(observations, dtype=float) + index + 1
    return frame


class EvaluationMetricTests(SimpleTestCase):
    def test_metrics_calculate_mae_rmse_and_mape_with_near_zero_exclusion(self):
        metrics = evaluation.calculate_metrics(
            actual=[100, 0, 2, 1],
            predicted=[110, 5, 1, 2],
        )

        self.assertEqual(metrics['mae'], 4.25)
        self.assertAlmostEqual(metrics['rmse'], np.sqrt(31.75))
        self.assertEqual(metrics['mape'], 30.0)
        self.assertEqual(metrics['mape_observations'], 2)
        self.assertEqual(metrics['mape_excluded_near_zero'], 2)

    def test_mape_is_unavailable_when_all_actual_values_are_near_zero(self):
        metrics = evaluation.calculate_metrics([0, 1], [2, 3])

        self.assertIsNone(metrics['mape'])
        self.assertEqual(metrics['mape_observations'], 0)
        self.assertEqual(metrics['mape_excluded_near_zero'], 2)

    def test_metrics_reject_mismatched_or_nonfinite_values(self):
        with self.assertRaises(ValueError):
            evaluation.calculate_metrics([1, 2], [1])
        with self.assertRaises(ValueError):
            evaluation.calculate_metrics([1], [np.inf])

    def test_expanding_window_splits_are_chronological_and_non_overlapping(self):
        splits = evaluation.rolling_origin_splits(make_frame('2025-01-01', 10), folds=2, horizon=2)

        self.assertEqual(len(splits), 2)
        self.assertEqual(len(splits[0]['train']), 6)
        self.assertEqual(len(splits[1]['train']), 8)
        for split in splits:
            self.assertLess(split['train']['ds'].max(), split['test']['ds'].min())
        self.assertLess(
            splits[0]['test']['ds'].max(),
            splits[1]['test']['ds'].min(),
        )

    def test_evaluation_rejects_missing_calendar_dates(self):
        frame = make_frame('2025-01-01', 10).drop(index=3).reset_index(drop=True)

        with self.assertRaisesRegex(ValueError, 'tanggal yang hilang'):
            evaluation.evaluate_rolling_origin(frame, folds=2, horizon=2)

    def test_cache_key_changes_when_data_or_protocol_changes(self):
        frame = make_frame('2025-01-01', 8)
        changed = frame.copy()
        changed.loc[0, 'y'] += 1

        self.assertNotEqual(
            evaluation.evaluation_cache_key(frame, folds=2, horizon=2),
            evaluation.evaluation_cache_key(changed, folds=2, horizon=2),
        )
        self.assertNotEqual(
            evaluation.evaluation_cache_key(frame, folds=2, horizon=2),
            evaluation.evaluation_cache_key(frame, folds=1, horizon=2),
        )

    def test_cache_key_changes_when_model_or_feature_configuration_changes(self):
        frame = make_frame('2025-01-01', 8)
        base_key = evaluation.evaluation_cache_key(frame, folds=2, horizon=2)

        with patch.dict(evaluation.PROPHET_CONFIG, {'weekly_seasonality': False}):
            self.assertNotEqual(
                base_key,
                evaluation.evaluation_cache_key(frame, folds=2, horizon=2),
            )

        with patch.dict(SARIMA_SEARCH_CONFIG, {'m': 14}):
            self.assertNotEqual(
                base_key,
                evaluation.evaluation_cache_key(frame, folds=2, horizon=2),
            )

    @patch('app.services.evaluation.SARIMA.predict')
    @patch('app.services.evaluation.SARIMA.fit')
    def test_selected_sarima_order_is_reused_only_for_identical_training_data(self, fit, predict):
        train = make_frame('2025-01-01', 6)
        test = make_frame('2025-01-07', 2)
        model = SimpleNamespace(
            order=(1, 1, 0),
            seasonal_order=(1, 0, 1, 7),
            with_intercept=True,
            trend=None,
        )
        fit.return_value = model
        predict.return_value = pd.DataFrame({
            'ds': test['ds'],
            'yhat': test['y'],
        })
        order_key = evaluation._sarima_order_cache_key(train[['ds', 'y']])
        cache.delete(order_key)

        evaluation._predict_sarima_fold(train, test)
        evaluation._predict_sarima_fold(train, test)

        self.assertEqual(fit.call_count, 2)
        self.assertIsNone(fit.call_args_list[0].kwargs['order'])
        self.assertEqual(fit.call_args_list[1].kwargs['order'], model.order)
        self.assertEqual(fit.call_args_list[1].kwargs['seasonal_order'], model.seasonal_order)
        cache.delete(order_key)

    @patch('app.services.evaluation.Prophet')
    def test_prophet_fit_receives_training_rows_and_test_regressors_are_prediction_inputs(self, prophet_class):
        train = make_frame('2025-01-01', 4)
        test = make_frame('2025-01-05', 2)
        instance = prophet_class.return_value
        instance.predict.side_effect = lambda frame: pd.DataFrame({
            'ds': frame['ds'],
            'yhat': np.arange(len(frame), dtype=float),
        })

        predictions = evaluation._predict_prophet_fold(train, test)

        fitted = instance.fit.call_args.args[0]
        self.assertEqual(fitted['ds'].max(), train['ds'].max())
        self.assertEqual(len(fitted), len(train))
        prediction_input = instance.predict.call_args.args[0].set_index('ds')
        self.assertEqual(len(prediction_input), len(test))
        self.assertEqual(prediction_input.index.min(), test['ds'].min())
        for column in REGRESSOR_COLS:
            self.assertEqual(
                prediction_input.loc[test.iloc[0]['ds'], column],
                test.iloc[0][column],
            )
        self.assertEqual(len(predictions), len(test))

    @patch('app.services.evaluation.SARIMA.predict')
    @patch('app.services.evaluation.SARIMA.fit')
    def test_sarima_fit_receives_only_training_target(self, fit, predict):
        train = make_frame('2025-01-01', 4)
        test = make_frame('2025-01-05', 2)
        fit.return_value = SimpleNamespace(
            order=(1, 1, 0),
            seasonal_order=(1, 0, 1, 7),
            with_intercept=True,
            trend=None,
        )
        predict.return_value = pd.DataFrame({
            'ds': test['ds'].iloc[::-1].reset_index(drop=True),
            'yhat': [202.0, 201.0],
        })

        predictions, selected_order = evaluation._predict_sarima_fold(train, test)

        fitted = fit.call_args.args[0]
        self.assertEqual(list(fitted.columns), ['ds', 'y'])
        self.assertEqual(fitted['ds'].max(), train['ds'].max())
        self.assertEqual(predict.call_args.kwargs['periods'], len(test))
        self.assertEqual(predictions, [201.0, 202.0])
        self.assertEqual(selected_order['order'], (1, 1, 0))

    @patch('app.services.evaluation._predict_sarima_fold')
    @patch('app.services.evaluation._predict_prophet_fold')
    def test_evaluator_passes_only_prior_rows_to_each_fold_model(self, prophet_predict, sarima_predict):
        frame = make_frame('2025-01-01', 8)

        def predict_from_train(train, test, **kwargs):
            self.assertLess(train['ds'].max(), test['ds'].min())
            return test['y'].astype(float).tolist()

        prophet_predict.side_effect = predict_from_train
        sarima_predict.side_effect = lambda train, test, **kwargs: (
            predict_from_train(train, test, **kwargs),
            {
                'order': (1, 1, 0),
                'seasonal_order': (1, 0, 1, 7),
                'with_intercept': True,
                'trend': None,
            },
        )

        result = evaluation.evaluate_rolling_origin(frame, folds=2, horizon=2)

        self.assertEqual(result['status'], 'success')
        self.assertEqual(result['total_test_observations'], 4)
        self.assertEqual(result['models']['prophet']['metrics']['mae'], 0)
        self.assertEqual(result['models']['sarima']['metrics']['mae'], 0)
        self.assertEqual(result['best_model'], 'prophet')
        self.assertEqual(result['folds'][0]['train_observations'], 4)
        self.assertEqual(result['folds'][0]['models']['prophet']['metrics']['mae'], 0)

    @patch('app.services.evaluation._predict_sarima_fold', side_effect=RuntimeError('private failure detail'))
    @patch('app.services.evaluation._predict_prophet_fold', side_effect=RuntimeError('private failure detail'))
    def test_status_is_failed_when_both_models_fail_and_details_are_sanitized(self, prophet_predict, sarima_predict):
        result = evaluation.evaluate_rolling_origin(make_frame('2025-01-01', 8), folds=2, horizon=2)

        self.assertEqual(result['status'], 'failed')
        self.assertIsNone(result['best_model'])
        self.assertIsNone(result['models']['prophet']['metrics'])
        self.assertNotIn('private failure detail', result['models']['prophet']['error'])
        self.assertNotIn('private failure detail', result['models']['sarima']['error'])


class EvaluationViewHelperTests(SimpleTestCase):
    @patch('app.views.forecast.load_sales_data')
    @patch('app.views.forecast.inspect_sales_dataset')
    @patch('app.views.forecast.read_sales_source')
    def test_evaluation_data_loader_reads_workbook_once(self, read_source, inspect, load):
        from app.views.forecast import _read_evaluation_data

        report = {'model_ready': True, 'evaluation_ready': True}
        read_source.return_value = pd.DataFrame({'Tanggal': ['01-01-2025']})
        inspect.return_value = report
        expected = make_frame('2025-01-01', 2)
        load.return_value = expected

        raw, actual_report, data = _read_evaluation_data()

        read_source.assert_called_once_with()
        inspect.assert_called_once_with(raw_data=raw)
        load.assert_called_once_with(raw_data=raw)
        self.assertIs(actual_report, report)
        self.assertIs(data, expected)
