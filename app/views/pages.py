"""Public and authenticated pages for account and scenario workflows."""

import logging
from datetime import datetime, timedelta

from django.contrib import messages
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import User
from django.contrib.auth.password_validation import validate_password
from django.core.exceptions import ValidationError
from django.core.validators import validate_email
from django.shortcuts import redirect, render
from django.urls import reverse
from django.utils.http import url_has_allowed_host_and_scheme

from app.services.data_loader import (
    get_regressor_means,
    get_regressor_ranges,
    load_sales_data,
)
from app.services.prophet_model import ProphetModel
from app.services.sarima import SARIMA

logger = logging.getLogger(__name__)


def _safe_next_url(request):
    next_url = request.POST.get('next') or request.GET.get('next')
    if next_url and url_has_allowed_host_and_scheme(
        next_url,
        allowed_hosts={request.get_host()},
        require_https=request.is_secure(),
    ):
        return next_url
    return None


def login_view(request):
    if request.user.is_authenticated:
        return redirect(_safe_next_url(request) or 'dashboard')

    if request.method == 'POST':
        identifier = (request.POST.get('username') or request.POST.get('email') or '').strip()
        password = request.POST.get('password', '')
        username = identifier
        if '@' in identifier:
            user = User.objects.filter(email__iexact=identifier).first()
            username = user.username if user else ''

        user = authenticate(request, username=username, password=password)
        if user is not None:
            login(request, user)
            return redirect(_safe_next_url(request) or 'dashboard')
        messages.error(request, 'Username/email atau password tidak valid.')

    return render(request, 'app/login.html')


def register_view(request):
    if request.user.is_authenticated:
        return redirect(_safe_next_url(request) or 'dashboard')

    if request.method == 'POST':
        username = request.POST.get('username', '').strip()
        email = request.POST.get('email', '').strip()
        password = request.POST.get('password', '')
        confirm_password = request.POST.get('confirm_password', '')
        error = None

        if len(username) < 3:
            error = 'Username harus terdiri dari minimal 3 karakter.'
        elif User.objects.filter(username__iexact=username).exists():
            error = 'Username sudah digunakan.'
        else:
            try:
                validate_email(email)
            except ValidationError:
                error = 'Format email tidak valid.'

        if error is None and User.objects.filter(email__iexact=email).exists():
            error = 'Email sudah terdaftar.'
        if error is None and len(password) < 8:
            error = 'Password harus terdiri dari minimal 8 karakter.'
        if error is None and password != confirm_password:
            error = 'Konfirmasi password tidak sama.'
        if error is None:
            try:
                validate_password(password)
            except ValidationError as exception:
                error = ' '.join(exception.messages)

        if error:
            messages.error(request, error)
        else:
            user = User.objects.create_user(
                username=username,
                email=email,
                password=password,
            )
            login(request, user)
            return redirect(_safe_next_url(request) or 'dashboard')

    return render(request, 'app/register.html')


@login_required(login_url='login')
def logout_view(request):
    logout(request)
    return redirect('landing')


@login_required(login_url='login')
def test_model_view(request):
    context = {'result': None, 'error': None}
    try:
        data = load_sales_data()
    except (FileNotFoundError, ValueError) as exception:
        context.update({'error': str(exception), 'inputs': request.POST})
        return render(request, 'app/test_model.html', context)

    means = get_regressor_means(data)
    ranges = get_regressor_ranges(data)
    last_date = data['ds'].max()
    default_target_date = (last_date + timedelta(days=1)).strftime('%Y-%m-%d')
    defaults = {key: str(round(value)) for key, value in means.items()}
    defaults['target_date'] = default_target_date
    context.update({
        'inputs': defaults,
        'regressor_means': means,
        'last_date_str': last_date.strftime('%Y-%m-%d'),
        'min_target_date': default_target_date,
        'regressor_ranges': ranges,
    })

    if request.method == 'POST':
        inputs = {
            'target_date': request.POST.get('target_date', ''),
            **{column: request.POST.get(column, '') for column in ranges},
        }
        context['inputs'] = inputs
        try:
            target_date = datetime.strptime(inputs['target_date'], '%Y-%m-%d').date()
            if target_date <= last_date.date():
                raise ValueError('Tanggal target harus setelah tanggal terakhir data historis.')

            scenario = {}
            for column, bounds in ranges.items():
                try:
                    value = float(inputs[column])
                except (TypeError, ValueError):
                    raise ValueError(f'Nilai {column} harus berupa angka yang valid.') from None
                if not value.is_integer():
                    raise ValueError(f'Nilai {column} harus berupa bilangan bulat sesuai satuan data.')
                if not (bounds['min'] <= value <= bounds['max']):
                    raise ValueError(
                        f'Nilai {column} harus berada dalam rentang data historis '
                        f'{bounds["min"]:g}–{bounds["max"]:g}.'
                    )
                scenario[column] = value

            model = ProphetModel.load()
            prophet_result = ProphetModel.predict_single_scenario(
                model,
                data,
                target_date,
                scenario,
            )
            sarima_model = SARIMA.load()
            sarima_result = SARIMA.predict_single_date(
                sarima_model,
                data[['ds', 'y']].copy(),
                target_date,
            )
            difference = prophet_result['yhat'] - sarima_result['yhat']
            context['result'] = {
                'success': True,
                'target_date': target_date.strftime('%Y-%m-%d'),
                'prophet': prophet_result,
                'sarima': sarima_result,
                'diff': difference,
                'diff_pct': (
                    difference / abs(sarima_result['yhat']) * 100
                    if sarima_result['yhat']
                    else None
                ),
            }
        except ValueError as exception:
            context['error'] = str(exception)
        except Exception as exception:
            logger.exception('Scenario prediction failed for user %s', request.user.pk)
            context['error'] = f'Gagal menjalankan simulasi model: {exception}'

    return render(request, 'app/test_model.html', context)