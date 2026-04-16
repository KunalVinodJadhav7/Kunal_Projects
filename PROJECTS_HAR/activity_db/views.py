import os
import time

from django.shortcuts import render
from django.contrib.auth.decorators import login_required
from django.db.models import Count, Avg

from .models import ActivityLog, ModelVersion, ModelPerformance, Experiment
from .rbac import role_required


# ─── DASHBOARD ────
@login_required
def dashboard(request):
    """
    Main landing page — shows recent activity logs + model status.
    All roles can see this.
    """
    logs = ActivityLog.objects.filter(
        user=request.user
    ).select_related('model_version').order_by('-timestamp')[:10]

    active_model = ModelVersion.objects.filter(is_active=True).first()

    # Quick stats
    total_logs  = ActivityLog.objects.filter(user=request.user).count()

    return render(request, 'dashboard.html', {
        'logs':         logs,
        'active_model': active_model,
        'total_logs':   total_logs,
    })


# ─── ANALYTICS ────
@login_required
def analytics_dashboard(request):
    """
    Detailed analytics combining ActivityLog counts and WindowLog metrics.
    """
    # 1. Activity Distribution (Labels + Counts)
    activity_counts = (
        ActivityLog.objects
        .values('activity')
        .annotate(total=Count('activity'))
        .order_by('-total')
    )
    
    # Package into a single list of dicts for reliable template iteration
    chart_data = []
    max_count = 0
    for item in activity_counts:
        label = item['activity'] if item['activity'].strip() else "Unknown"
        count = item['total']
        if count > max_count: max_count = count
        chart_data.append({
            'label': label,
            'count': count
        })

    # 2. Average Confidence (Systems Intelligence Metric)
    from .models import WindowLog
    avg_conf_data = WindowLog.objects.aggregate(avg_conf=Avg('confidence'))

    return render(request, 'analytics.html', {
        'chart_data':     chart_data,
        'max_count':      max_count,
        'avg_confidence': avg_conf_data,
    })


# ─── PROFILE ──────
@login_required
def profile_view(request):
    logs = ActivityLog.objects.filter(user=request.user).order_by('-timestamp')[:5]
    return render(request, 'profile.html', {'logs': logs})

from django.shortcuts import redirect
import django.contrib.messages as messages

@login_required
@role_required('admin', 'researcher')
def submit_feedback(request):
    if request.method == "POST":
        log_id = request.POST.get('log_id')
        is_correct = request.POST.get('is_correct') == "true"
        corrected_activity = request.POST.get('corrected_activity', '').strip()

        try:
            from .models import WindowLog
            log = WindowLog.objects.get(id=log_id)
            if log.is_correct is not None:
                messages.warning(request, "Feedback already submitted for this window.")
                return redirect('upload')

            if is_correct:
                log.is_correct = True
                log.corrected_activity = log.predicted_activity
            elif corrected_activity:
                log.is_correct = False
                log.corrected_activity = corrected_activity
            else:
                messages.error(request, "Select a correction.")
                return redirect('upload')
                
            log.save()
            messages.success(request, f"Feedback saved for Window {log.window_index} ({log.predicted_activity})")
        except Exception as e:
            messages.error(request, f"Log not found or error occurred: {e}")
    return redirect('upload')

@login_required
def submit_user_feedback(request):
    """
    General users submitting top-level feedback on their own ActivityLog override.
    """
    if request.method == "POST":
        log_id = request.POST.get('log_id')
        is_correct = request.POST.get('is_correct') == "true"
        corrected_activity = request.POST.get('corrected_activity', '').strip()

        try:
            from .models import ActivityLog
            log = ActivityLog.objects.get(id=log_id, user=request.user)
            if log.is_correct is not None:
                messages.warning(request, "Feedback already submitted for this prediction.")
                return redirect('dashboard')

            if is_correct:
                log.is_correct = True
                log.corrected_activity = log.activity
            elif corrected_activity:
                log.is_correct = False
                log.corrected_activity = corrected_activity
            else:
                messages.error(request, "Select a correction.")
                return redirect('dashboard')

            log.save()
            messages.success(request, f"Feedback saved! You marked {log.activity} prediction as {'Correct' if is_correct else 'Incorrect'}.")
        except Exception as e:
            messages.error(request, f"Log not found or error occurred: {e}")
    return redirect('dashboard')