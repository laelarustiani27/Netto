from django.urls import path
from app.views import forecast, pages

urlpatterns = [
    # Public
    path('', forecast.index, name='landing'),
    path('login/', pages.login_view, name='login'),
    path('register/', pages.register_view, name='register'),
    path('logout/', pages.logout_view, name='logout'),

    # Authenticated pages
    path('dashboard/', forecast.forecast_page, name='dashboard'),
    path('data/', forecast.data_page, name='data'),
    path('analysis/', forecast.analysis_page, name='analysis'),
    path('evaluation/', forecast.evaluation_page, name='evaluation'),
    path('test-model/', pages.test_model_view, name='test_model'),

    # Forecast API endpoint
    path('forecast/run/', forecast.run_forecast, name='run_forecast'),
]