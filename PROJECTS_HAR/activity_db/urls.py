from django.urls import path
from . import views
from .api_views   import predict_activity
from .adbms_views import adbms_panel
from ml_engine.upload_views import (
    upload_and_predict, 
    processing_status, 
    check_status, 
    view_result
)

urlpatterns = [
    # ── Core pages ─────────
    path('',          views.dashboard,           name='home'),
    path('dashboard/', views.dashboard,           name='dashboard'),
    path('analytics/', views.analytics_dashboard, name='analytics'),
    path('profile/',   views.profile_view,        name='profile'),

    # ── CSV Upload & Prediction ─────────────
    path('upload/',    upload_and_predict,         name='upload'),
    path('upload/status/<int:log_id>/', processing_status, name='processing_status'),
    path('upload/result/<int:log_id>/', view_result,       name='view_result'),
    path('api/upload/status/<int:log_id>/', check_status, name='check_status'),
    path('feedback/',  views.submit_user_feedback, name='submit_user_feedback'),

    # ── ADBMS Panel (Researcher + Admin only) ────────────────
    path('adbms/',     adbms_panel,                name='adbms_panel'),

    # ── REST API ───────────
    path('api/predict/', predict_activity,         name='predict_activity'),
]
