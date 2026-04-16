"""
ml_engine/upload_views.py
──────
View that accepts two CSV uploads (Accelerometer + Gyroscope),
spawns a background thread for processing, and polls for status.
"""

import io
import time
import pandas as pd
import threading
import os
import json

from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth.decorators import login_required
from django.utils.timezone import now
from django.http import JsonResponse
from django.conf import settings
from django.urls import reverse

from .feature_engineer import predict_from_csvs
from activity_db.models  import ActivityLog, WindowLog, WindowLogFeature, ModelVersion


def run_inference_task(log_id, accel_path, gyro_path):
    """
    Background thread that runs the heavy ML pipeline and updates the ActivityLog.
    """
    try:
        # Load the saved CSVs
        accel_df = pd.read_csv(accel_path)
        gyro_df  = pd.read_csv(gyro_path)
        
        # Start timer
        t_start = time.perf_counter()
        
        # Run prediction pipeline (now with dynamic resampling + gravity rotation)
        result = predict_from_csvs(accel_df, gyro_df)
        
        t_total = float(f"{(time.perf_counter() - t_start) * 1000:.2f}") / 1000.0
        
        # Update ActivityLog with results
        log_entry = ActivityLog.objects.get(id=log_id)
        active_model = ModelVersion.objects.filter(is_active=True).first()
        
        log_entry.activity = result['final_activity'][:100]
        log_entry.activity_timeline = result.get('activity_timeline', result['final_activity'])[:500]
        log_entry.activity_segments = result.get('activity_segments', [])
        log_entry.inference_time = t_total
        log_entry.total_windows  = result.get('total_windows', 0)
        log_entry.skipped_windows= result.get('skipped_windows', 0)
        log_entry.sudden_events  = result.get('sudden_events', 0)
        log_entry.model_version  = active_model
        log_entry.ensemble_predictions = result.get('ensemble', {})
        log_entry.row_count = max(len(accel_df), len(gyro_df))
        
        # Update status if field exists (safe check if migration wasn't run)
        if hasattr(log_entry, 'status'):
            log_entry.status = 'COMPLETED'
            
        log_entry.save()
        
        # Save per-window data
        for win in result.get('per_window', []):
            wl = WindowLog.objects.create(
                activity_log=log_entry,
                window_index=win['window'],
                predicted_activity=win['activity'],
                is_sudden_event=win.get('is_sudden_event', False),
                model_votes=win.get('model_votes'),
                window_std=win.get('window_std', 0.0),
                confidence=win.get('confidence', 0.0),
                profile_dist=win.get('profile_dist', 0.0)
            )
            
            feats = win.get('feature_values')
            if feats:
                WindowLogFeature.objects.create(
                    window_log=wl,
                    feature_values=feats
                )
                
    except Exception as e:
        print(f"Background Inference Error (Log {log_id}): {e}")
        try:
            log_entry = ActivityLog.objects.get(id=log_id)
            if hasattr(log_entry, 'status'):
                log_entry.status = 'ERROR'
                log_entry.error_message = str(e)
                log_entry.save()
        except:
            pass


@login_required
def upload_and_predict(request):
    """
    POST: accepts CSVs → saves then spawns background Thread.
    Returns: redirect to processing page.
    """
    if request.method == 'GET':
        return render(request, 'upload.html')

    accel_file = request.FILES.get('accel_file')
    gyro_file  = request.FILES.get('gyro_file')

    if not accel_file or not gyro_file:
        return render(request, 'upload.html', {'errors': ["Both CSVs required."]})

    # 1. Save files to disk to be accessible by thread
    timestamp_str = str(int(time.time()))
    u_dir = os.path.join(settings.MEDIA_ROOT, 'uploads')
    os.makedirs(u_dir, exist_ok=True)
    
    acc_path = os.path.join(u_dir, f"acc_{timestamp_str}_{accel_file.name}")
    gyro_path = os.path.join(u_dir, f"gyro_{timestamp_str}_{gyro_file.name}")
    
    with open(acc_path, 'wb+') as f:
        for chunk in accel_file.chunks(): f.write(chunk)
    with open(gyro_path, 'wb+') as f:
        for chunk in gyro_file.chunks(): f.write(chunk)

    # 2. Create Log Entry in Pending state
    log_entry = ActivityLog.objects.create(
        user=request.user,
        activity="Pending...",
        inference_time=0,
        upload_file_name=accel_file.name
    )
    if hasattr(log_entry, 'status'):
        log_entry.status = 'PROCESSING'
        log_entry.save()

    # 3. Spawn background thread
    thread = threading.Thread(target=run_inference_task, args=(log_entry.id, acc_path, gyro_path))
    thread.daemon = True
    thread.start()

    return redirect('processing_status', log_id=log_entry.id)


@login_required
def processing_status(request, log_id):
    """Shows the 'Calculating...' page."""
    return render(request, 'processing_status.html', {'log_id': log_id})


@login_required
def check_status(request, log_id):
    """API endpoint polled by the frontend."""
    log = get_object_or_404(ActivityLog, id=log_id, user=request.user)
    
    # Check status if field exists, otherwise check if activity is still 'Pending...'
    status = getattr(log, 'status', 'PROCESSING')
    if status == 'COMPLETED' or (status == 'PROCESSING' and log.activity != 'Pending...'):
        return JsonResponse({
            'status': 'COMPLETED',
            'redirect_url': reverse('view_result', args=[log_id])
        })
    elif status == 'ERROR':
        return JsonResponse({
            'status': 'ERROR',
            'error_message': getattr(log, 'error_message', 'Inference failed.')
        })
    else:
        return JsonResponse({'status': 'PROCESSING'})


@login_required
def view_result(request, log_id):
    """
    Renders result.html by reconstructing the 'result' dict from 
    the ActivityLog and WindowLogs in the database.
    """
    log = get_object_or_404(ActivityLog, id=log_id, user=request.user)
    
    # Reconstruct 'result' dict for the template
    per_window = []
    window_logs = (
        log.window_logs.all()
        .prefetch_related('features')
        .order_by('window_index')
    )
    
    chart_labels = []
    chart_bg = []
    
    for wl in window_logs:
        # Check for is_sudden_event (might not exist in DB yet)
        is_sudden = getattr(wl, 'is_sudden_event', False)
        status = 'processed' if wl.predicted_activity != 'Skipped (Redundant)' else 'skipped'
        
        per_window.append({
            'id': wl.id,
            'window': wl.window_index,
            'status': status,
            'activity': wl.predicted_activity,
            'is_sudden_event': is_sudden,
            'model_votes': wl.model_votes,
            'feature_values': wl.features.feature_values if hasattr(wl, 'features') else {}
        })
        
        chart_labels.append(f"Win {wl.window_index}")
        if is_sudden:
            chart_bg.append('rgba(255, 99, 132, 0.9)')
        elif status == 'skipped':
            chart_bg.append('rgba(201, 203, 207, 0.4)')
        else:
            chart_bg.append('rgba(75, 192, 192, 0.9)')

    result = {
        'final_activity': log.activity,
        'activity_timeline': log.activity_timeline,
        'activity_segments': log.activity_segments,
        'is_multi_activity': log.activity_segments and len(log.activity_segments) > 1,
        'total_windows': log.total_windows,
        'skipped_windows': log.skipped_windows,
        'sudden_events': log.sudden_events,
        'per_window': per_window,
        'ensemble': log.ensemble_predictions,
    }

    context = {
        'result': result,
        'total_time_ms': log.inference_time * 1000.0,
        'accel_name': log.upload_file_name,
        'gyro_name': log.upload_file_name.replace('acc', 'gyro'), 
        'row_count': log.row_count, 
        'chart_labels': chart_labels,
        'chart_bg': chart_bg,
        'log_id': log.id,
        'ensemble': result['ensemble'],
    }
    return render(request, 'upload_result.html', context)
