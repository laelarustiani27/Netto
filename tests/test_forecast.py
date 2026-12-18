import json
from time import sleep
from unittest.mock import patch

from django.core.cache import cache
from django.http import HttpResponse
from django.test import TestCase, Client
from django.urls import reverse
from django.contrib.auth.models import User


class ForecastSystemTests(TestCase):
    """Test suite komprehensif untuk sistem forecasting & autentikasi."""

    def setUp(self):
        self.client = Client()
        self.user = User.objects.create_user(
            username='analyst',
            email='analyst@kraft.studio',
            password='Password123!'
        )

    def test_landing_page(self):
        """Halaman landing dapat diakses (HTTP 200)."""
        response = self.client.get(reverse('landing'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Uji skenario.')
        self.assertContains(response, 'Daftar untuk Mulai Uji')
        self.assertContains(response, reverse('register'))
        self.assertContains(response, 'code-window')
        self.assertContains(response, 'forecast.py')
        self.assertNotContains(response, 'Dibangun dengan')
        self.assertNotContains(response, 'hello@netto.studio')

    def test_prediction_pages_require_login(self):
        """Dashboard and scenario testing redirect anonymous users to login."""
        for name in ('dashboard', 'data', 'analysis', 'test_model', 'evaluation'):
            response = self.client.get(reverse(name))
            self.assertRedirects(
                response,
                f"{reverse('login')}?next={reverse(name)}",
                fetch_redirect_response=False,
            )

        response = self.client.post(reverse('run_forecast'), {'periods': '30'})
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.json()['status'], 'error')

    def test_registration_returns_to_requested_page(self):
        response = self.client.post(reverse('register'), {
            'username': 'scenario_user',
            'email': 'scenario@example.com',
            'password': 'SecurePassword123',
            'confirm_password': 'SecurePassword123',
            'next': reverse('test_model'),
        })
        self.assertRedirects(response, reverse('test_model'), fetch_redirect_response=False)
        self.assertTrue(User.objects.filter(username='scenario_user').exists())
        self.assertEqual(self.client.get(reverse('test_model')).status_code, 200)

    def test_registration_rejects_invalid_email(self):
        response = self.client.post(reverse('register'), {
            'username': 'invalid_email',
            'email': 'not-an-email',
            'password': 'SecurePassword123',
            'confirm_password': 'SecurePassword123',
        })
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Format email tidak valid.')
        self.assertFalse(User.objects.filter(username='invalid_email').exists())

    def test_login_returns_to_requested_page(self):
        response = self.client.post(reverse('login'), {
            'username': self.user.username,
            'password': 'Password123!',
            'next': reverse('test_model'),
        })
        self.assertRedirects(response, reverse('test_model'), fetch_redirect_response=False)
        self.assertEqual(self.client.get(reverse('test_model')).status_code, 200)

    def test_dashboard_page(self):
        """Halaman dashboard forecast dapat diakses dan render template."""
        self.client.force_login(self.user)
        response = self.client.get(reverse('dashboard'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Dashboard Prediksi Penjualan')
        self.assertContains(response, 'Horizon Prediksi')
        self.assertContains(response, 'Total penjualan bersih')
        self.assertEqual(response.context['summary']['row_count'], 559)

    def test_data_page_shows_read_only_sales_history(self):
        self.client.force_login(self.user)
        response = self.client.get(reverse('data'))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Data Transaksi Harian')
        self.assertContains(response, 'Sumber data model ditampilkan baca-saja', html=False)
        self.assertEqual(response.context['row_count'], 559)
        self.assertEqual(len(response.context['page_obj']), 25)

    def test_analysis_page_renders_time_series_diagnostics(self):
        self.client.force_login(self.user)
        response = self.client.get(reverse('analysis'))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Augmented Dickey-Fuller')
        self.assertContains(response, 'acfChart')
        self.assertContains(response, 'feature importance')
        self.assertEqual(response.context['observation_count'], 559)
        self.assertEqual(len(response.context['chart_data']['acf']), 21)

    def test_evaluation_page_shows_dataset_validation_without_claiming_metrics(self):
        self.client.force_login(self.user)
        response = self.client.get(reverse('evaluation'))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Validasi Dataset')
        self.assertContains(response, 'Jalankan Evaluasi Penuh')
        self.assertContains(response, 'Lihat Hasil Demonstrasi Tersimpan')
        self.assertNotContains(response, 'MAE</span><strong>0')
        report = response.context['dataset_report']
        self.assertEqual(report['row_count'], 559)
        self.assertEqual(report['duplicate_dates'], 0)
        self.assertEqual(report['missing_calendar_dates'], 0)
        self.assertEqual(report['net_sales_formula_check']['mismatching_rows'], 69)
        self.assertEqual(report['net_revenue_consistency']['mismatching_rows'], 384)
        self.assertTrue(report['evaluation_ready'])

    @patch('app.views.forecast.cache.set')
    @patch('app.views.forecast.cache.get', return_value=None)
    @patch('app.views.forecast.evaluation_cache_key', return_value='test-render-evaluation-key')
    @patch('app.views.forecast.evaluate_rolling_origin')
    def test_evaluation_page_renders_metrics_and_historical_chart(
        self, evaluate, cache_key, cache_get, cache_set
    ):
        evaluate.return_value = {
            'status': 'success',
            'fold_count': 1,
            'horizon_per_fold': 1,
            'total_test_observations': 1,
            'evaluation_start': '2026-07-13',
            'evaluation_end': '2026-07-13',
            'models': {
                name: {
                    'label': label,
                    'metrics': {
                        'mae': 10.0,
                        'rmse': 12.0,
                        'mape': 5.0,
                        'mape_observations': 1,
                        'mape_excluded_near_zero': 0,
                    },
                    'error': None,
                    'evaluated_observations': 1,
                }
                for name, label in (('prophet', 'Prophet'), ('sarima', 'SARIMA'))
            },
            'points': [{
                'ds': '2026-07-13',
                'actual': 100.0,
                'prophet': 105.0,
                'sarima': 110.0,
            }],
            'folds': [{
                'fold': 1,
                'train_start': '2026-07-12',
                'train_end': '2026-07-12',
                'test_start': '2026-07-13',
                'test_end': '2026-07-13',
                'observations': 1,
            }],
            'method_note': 'Expanding-window rolling-origin.',
        }
        self.client.force_login(self.user)

        response = self.client.post(reverse('evaluation'))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Aktual vs Prediksi — Periode Uji')
        self.assertContains(response, 'MAE</span><strong>10.00')
        self.assertContains(response, 'evaluation-points')
        evaluate.assert_called_once()

    @patch('app.views.forecast.cache.set')
    @patch('app.views.forecast.evaluation_cache_key', return_value='test-stream-evaluation-cache-key')
    @patch('app.views.forecast.evaluate_rolling_origin')
    @patch('app.views.forecast._read_evaluation_data')
    @patch('app.views.forecast.cache.get', return_value=None)
    def test_evaluation_streams_live_progress_and_completion(
        self, cache_get, read_data, evaluate, cache_key, cache_set
    ):
        cache.delete('test-stream-evaluation-cache-key')
        read_data.return_value = (object(), {'model_ready': True}, object())

        def run_with_progress(data, progress_callback):
            progress_callback({'type': 'progress', 'message': 'Fold 1/4: fitting Prophet'})
            return {'status': 'success', 'duration_seconds': 1.0}

        evaluate.side_effect = run_with_progress
        self.client.force_login(self.user)
        response = self.client.post(
            reverse('evaluation'),
            HTTP_ACCEPT='text/event-stream',
        )
        events = ''.join(chunk.decode() for chunk in response.streaming_content)

        self.assertEqual(response.status_code, 200)
        self.assertIn('Fold 1/4: fitting Prophet', events)
        self.assertIn('"type": "complete"', events)
        evaluate.assert_called_once()

    def test_evaluation_reuses_matching_success_cache_and_streams_elapsed_time(self):
        self.client.force_login(self.user)
        cache.set(
            'cached-evaluation-key',
            {'status': 'success', 'duration_seconds': 60.0},
            timeout=60,
        )

        def delayed_read(progress_callback):
            progress_callback({'type': 'progress', 'message': 'Membaca dataset uji'})
            sleep(1.1)
            return object(), {'model_ready': True}, object()

        with (
            patch(
                'app.views.forecast._read_evaluation_data',
                side_effect=delayed_read,
            ),
            patch(
                'app.views.forecast.evaluation_cache_key',
                return_value='cached-evaluation-key',
            ),
            patch('app.views.forecast.evaluate_rolling_origin') as evaluate,
        ):
            response = self.client.post(
                reverse('evaluation'),
                HTTP_ACCEPT='text/event-stream',
            )
            events = ''.join(chunk.decode() for chunk in response.streaming_content)

        self.assertEqual(response.status_code, 200)
        self.assertIn('"type": "heartbeat"', events)
        self.assertIn('"type": "complete"', events)
        self.assertIn('"cached": true', events)
        evaluate.assert_not_called()
        cache.delete('cached-evaluation-key')

    def test_demo_mode_cache_miss_does_not_start_model_fitting(self):
        self.client.force_login(self.user)

        with (
            patch(
                'app.views.forecast._read_evaluation_data',
                return_value=(object(), {'model_ready': True}, object()),
            ),
            patch(
                'app.views.forecast.evaluation_cache_key',
                return_value='missing-demo-cache-key',
            ),
            patch('app.views.forecast.cache.get', return_value=None),
            patch('app.views.forecast.evaluate_rolling_origin') as evaluate,
        ):
            response = self.client.post(
                reverse('evaluation'),
                {'evaluation_mode': 'demo'},
            )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Belum ada hasil evaluasi tersimpan')
        evaluate.assert_not_called()

    @patch('app.views.forecast.render', return_value=HttpResponse('ok'))
    @patch('app.views.forecast.cache.get')
    @patch('app.views.forecast.evaluation_cache_key', return_value='stored-demo-result-key')
    @patch('app.views.forecast.inspect_sales_dataset', return_value={'evaluation_ready': True})
    @patch('app.views.forecast.read_sales_source', return_value=object())
    @patch('app.views.forecast.evaluate_rolling_origin')
    def test_demo_get_renders_saved_metrics_and_predictions_without_fitting(
        self, evaluate, read_source, inspect, cache_key, cache_get, render
    ):
        cached_evaluation = {
            'status': 'success',
            'fold_count': 4,
            'horizon_per_fold': 30,
            'total_test_observations': 120,
            'evaluation_start': '2026-03-16',
            'evaluation_end': '2026-07-13',
            'duration_seconds': 50.0,
            'models': {'prophet': {'metrics': {'mae': 1.0}}},
            'points': [{'ds': '2026-03-16', 'actual': 2, 'prophet': 3, 'sarima': 4}],
            'folds': [{'fold': 1}],
        }
        cache_get.return_value = cached_evaluation
        self.client.force_login(self.user)

        response = self.client.get(reverse('evaluation'), {'mode': 'demo'})

        self.assertEqual(response.status_code, 200)
        context = render.call_args.args[2]
        self.assertTrue(context['evaluation']['is_demo'])
        self.assertEqual(context['evaluation']['points'], cached_evaluation['points'])
        self.assertEqual(context['evaluation']['folds'], cached_evaluation['folds'])
        evaluate.assert_not_called()

    @patch('app.views.forecast.evaluation_cache_key', return_value='cached-evaluation-key')
    @patch('app.views.forecast.evaluate_rolling_origin')
    @patch('app.views.forecast._read_evaluation_data')
    @patch('app.views.forecast.cache.get')
    @patch('app.views.forecast.render', return_value=HttpResponse('ok'))
    def test_standard_post_reuses_matching_success_cache(
        self, render, cache_get, read_data, evaluate, cache_key
    ):
        read_data.return_value = (object(), {'model_ready': True}, object())
        cached_result = {'status': 'success', 'duration_seconds': 60.0}
        cache_get.return_value = cached_result
        self.client.force_login(self.user)

        response = self.client.post(reverse('evaluation'))

        self.assertEqual(response.status_code, 200)
        self.assertTrue(render.call_args.args[2]['evaluation']['is_cached'])
        evaluate.assert_not_called()

    @patch('app.views.forecast.cache.set')
    @patch('app.views.forecast.evaluation_cache_key', return_value='force-full-cache-key')
    @patch('app.views.forecast.evaluate_rolling_origin')
    @patch('app.views.forecast._read_evaluation_data')
    @patch('app.views.forecast.cache.get')
    @patch('app.views.forecast.render', return_value=HttpResponse('ok'))
    def test_forced_full_evaluation_bypasses_matching_cache(
        self, render, cache_get, read_data, evaluate, cache_key, cache_set
    ):
        read_data.return_value = (object(), {'model_ready': True}, object())
        cache_get.return_value = {'status': 'success', 'duration_seconds': 60.0}
        evaluate.return_value = {'status': 'success', 'duration_seconds': 2.0}
        self.client.force_login(self.user)

        response = self.client.post(
            reverse('evaluation'),
            {'evaluation_mode': 'full', 'force': '1'},
        )

        self.assertEqual(response.status_code, 200)
        evaluate.assert_called_once()
        self.assertFalse(render.call_args.args[2]['evaluation']['is_cached'])
        cache_set.assert_called_once()

    def test_run_forecast_30_days(self):
        """Endpoint /forecast/run/ sukses menghasilkan prediksi 30 hari Prophet & SARIMA."""
        self.client.force_login(self.user)
        response = self.client.post(reverse('run_forecast'), {'periods': '30'})
        self.assertEqual(response.status_code, 200)
        
        data = json.loads(response.content.decode('utf-8'))
        self.assertEqual(data['status'], 'success')
        self.assertEqual(data['periods'], 30)
        self.assertEqual(len(data['prophet']), 30)
        self.assertEqual(len(data['sarima']), 30)
        self.assertIsNone(data['error_prophet'])
        self.assertIsNone(data['error_sarima'])

        # Validasi struktur data point
        first_point = data['prophet'][0]
        self.assertIn('ds', first_point)
        self.assertIn('yhat', first_point)
        self.assertIn('yhat_lower', first_point)
        self.assertIn('yhat_upper', first_point)
        self.assertGreater(first_point['yhat'], 0)

    def test_run_forecast_60_days(self):
        """Endpoint /forecast/run/ sukses menghasilkan prediksi 60 hari."""
        self.client.force_login(self.user)
        response = self.client.post(reverse('run_forecast'), {'periods': '60'})
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.content.decode('utf-8'))
        self.assertEqual(len(data['prophet']), 60)
        self.assertEqual(len(data['sarima']), 60)

    def test_auth_registration_and_login(self):
        """Flow registrasi akun baru dan login berfungsi 100%."""
        reg_response = self.client.post(reverse('register'), {
            'username': 'new_user',
            'email': 'new_user@kraft.studio',
            'password': 'SecurePassword123',
            'confirm_password': 'SecurePassword123'
        })
        self.assertEqual(reg_response.status_code, 302)
        self.assertRedirects(reg_response, reverse('dashboard'))
        self.assertTrue(User.objects.filter(username='new_user').exists())
        self.assertEqual(self.client.get(reverse('dashboard')).status_code, 200)

        # Test login dengan username seperti yang diminta form login
        self.client.logout()
        username_login_response = self.client.post(reverse('login'), {
            'username': 'new_user',
            'password': 'SecurePassword123'
        })
        self.assertEqual(username_login_response.status_code, 302)
        self.assertRedirects(username_login_response, reverse('dashboard'))

        # Login melalui email tetap didukung
        self.client.logout()
        email_login_response = self.client.post(reverse('login'), {
            'email': 'new_user@kraft.studio',
            'password': 'SecurePassword123'
        })
        self.assertEqual(email_login_response.status_code, 302)
        self.assertRedirects(email_login_response, reverse('dashboard'))

    def test_test_model_view_get(self):
        """Halaman /test-model/ GET berhasil dimuat dan menampilkan form skenario."""
        self.client.force_login(self.user)
        response = self.client.get(reverse('test_model'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Uji &amp; Simulasi Model Penjualan')
        self.assertContains(response, 'Diskon loyalty / promo')
        self.assertContains(response, 'Preset skenario')
        self.assertContains(response, 'Data historis:')

    def test_test_model_rejects_scenario_values_outside_historical_range(self):
        self.client.force_login(self.user)
        response = self.client.post(reverse('test_model'), {
            'target_date': '2026-07-28',
            'Diskon_Loyalty_Card_Promo': '0',
            'Diskon_Online': '6000',
            'Refund': '15000',
            'Jumlah_Transaksi': '420',
        })

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'rentang data historis')
        self.assertIsNone(response.context['result'])

    def test_test_model_view_post_scenario(self):
        """Halaman /test-model/ POST sukses mengeksekusi inferensi Prophet & SARIMA."""
        self.client.force_login(self.user)
        post_data = {
            'target_date': '2026-07-28',
            'Diskon_Loyalty_Card_Promo': '550000',
            'Diskon_Online': '6000',
            'Refund': '15000',
            'Jumlah_Transaksi': '420',
        }
        response = self.client.post(reverse('test_model'), post_data)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Hasil inferensi untuk 2026-07-28')
        self.assertContains(response, 'PROPHET')
        self.assertContains(response, 'SARIMA')
        self.assertContains(response, 'bukan bukti bahwa diskon menyebabkan perubahan penjualan')
